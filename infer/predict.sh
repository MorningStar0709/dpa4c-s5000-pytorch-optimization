#!/usr/bin/env bash
# dpa-submission/v1 single-point inference streaming entrypoint (`dpa4-predict-stream/1.0`, RC5.3)
# Invocation:
#   bash infer/predict.sh --serve --model <MODEL_PT>
set -euo pipefail

SERVE=0
MODEL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --serve) SERVE=1; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$SERVE" -ne 1 || -z "$MODEL" ]]; then
  echo "Usage: predict.sh --serve --model <MODEL_PT>" >&2
  exit 2
fi

export DP_BACKEND=pt-expt
export DP_CUDA_INFER=0
export DP_AMP_INFER=0
export DP_TF32_INFER=0
export TORCH_ALLOW_TF32_MUBLAS_OVERRIDE=0
export TORCH_USE_MUSA_DOUBLE_CAST=0
export NVIDIA_TF32_OVERRIDE=0
export MUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"
export PYTHONPATH="/opt/app-runtime:/opt/deepmd-kit:${PYTHONPATH:-}"
if [[ -d "/opt/lammps-musa/lib" ]]; then
  export LD_LIBRARY_PATH="/opt/lammps-musa/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="/opt/lammps-musa:${PYTHONPATH}"
fi

# SPEED-PREDICT: explicit opt-in Triton CSR force-assembly switch, default OFF (0).
# deepmd reads DP_TRITON_INFER at model-construction time; 0 keeps the official
# eager reference path. Levels 1-3 are opt-in candidates (see docs/runbooks/predict-opt.md).
export DP_TRITON_INFER="${DP_TRITON_INFER:-0}"

# Repo root for the optional telemetry module (default path stays self-contained
# via an inline fallback if the module is not shipped in the image).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DPA_INFER_REPO_ROOT="${DPA_INFER_REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

PYTHON_BIN="${DPA_PYTHON_BIN:-python3}"

TMP_PY="$(mktemp /tmp/dpa_predict_XXXXXX)"
trap 'rm -f "$TMP_PY"' EXIT
cat > "$TMP_PY" <<'PYEOF'
import hashlib, json, os, sys, time
from pathlib import Path

# Protect protocol stdout (fd 1) from any Python/C++/MUSA/LAMMPS stdout noise
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
_PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)


def _emit_proto(obj):
    _PROTO_OUT.write(json.dumps(obj) + "\n")
    _PROTO_OUT.flush()


# Immediately unlink temp runner script to prevent /tmp leaks even under SIGKILL
try:
    os.unlink(__file__)
except OSError:
    pass

import numpy as np
import torch
from ase.io import read as ase_read
from deepmd.infer import DeepPot

device = "cpu"
device_name = "cpu"
mudnn_allow_tf32 = False
try:
    import torch_musa
    from torch_musa.core import mudnn
    mudnn.allow_tf32 = False
    mudnn_allow_tf32 = bool(mudnn.allow_tf32)
    if torch.musa.is_available():
        device = "musa"
        device_name = torch.musa.get_device_name(0)
except Exception:
    if torch.cuda.is_available():
        device = "cuda"
        device_name = torch.cuda.get_device_name(0)

torch.backends.cuda.matmul.allow_tf32 = False
if hasattr(torch.backends, "cudnn"):
    torch.backends.cudnn.allow_tf32 = False


def sync_dev():
    if device == "musa":
        torch.musa.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


model_path = Path(sys.argv[1])
if not model_path.is_file():
    sys.stderr.write(f"ERROR: model not found: {model_path}\n")
    sys.exit(2)

model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
dp = DeepPot(str(model_path), neighbor_graph_method="ase", device=device)
tmap = dp.get_type_map()

_emit_proto({
    "protocol": "dpa4-predict-stream/1.0",
    "event": "ready",
    "model_sha256": model_sha,
    "device": device_name,
    "backend_device": device,
    "mudnn_allow_tf32": mudnn_allow_tf32,
    "musa_double_cast": os.environ.get("TORCH_USE_MUSA_DOUBLE_CAST"),
})

# SPEED-PREDICT: record effective backend/env to stderr (side-channel log). The
# stdout protocol keys above are unchanged. The image speedup_backend.pth may
# auto-load v19; recording the actual env is required for speed attribution.
try:
    _root = os.environ.get("DPA_INFER_REPO_ROOT")
    if (
        _root
        and os.path.isdir(os.path.join(_root, "tools", "dpa", "infer_opt"))
        and _root not in sys.path
    ):
        sys.path.append(_root)
    from tools.dpa.infer_opt import collect_predict_telemetry
    _telemetry = collect_predict_telemetry(device_name, device)
except Exception:
    _telemetry = {
        "device": device_name,
        "backend_device": device,
        "DP_BACKEND": os.environ.get("DP_BACKEND"),
        "DP_TRITON_INFER": os.environ.get("DP_TRITON_INFER"),
        "DP_CUDA_INFER": os.environ.get("DP_CUDA_INFER"),
        "DPA4_SPEEDUP_BACKEND": os.environ.get("DPA4_SPEEDUP_BACKEND"),
        "DPA_FAST": os.environ.get("DPA_FAST"),
    }
sys.stderr.write("PREDICT_TELEMETRY " + json.dumps(_telemetry, sort_keys=True) + "\n")
sys.stderr.flush()

EV_A3_TO_GPA = 160.2176634

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req_id = ""
    t0 = time.perf_counter()
    try:
        req = json.loads(line)
        if not isinstance(req, dict):
            raise ValueError("request must be a JSON object")
        if req.get("cmd") == "quit":
            _emit_proto({"event": "bye", "ok": True})
            break
        req_id = req.get("id", "")
        if "extxyz" in req:
            atoms = ase_read(str(req["extxyz"]))
            coords = atoms.get_positions().astype(np.float64)
            cell = atoms.get_cell().array.astype(np.float64)
            symbols = atoms.get_chemical_symbols()
        else:
            coords = np.asarray(req["coords"], dtype=np.float64)
            cell = np.asarray(req["cell"], dtype=np.float64).reshape(3, 3)
            symbols = list(req["symbols"])
        n_atoms = coords.shape[0]
        atype = np.array([tmap.index(s) for s in symbols], dtype=np.int64)

        e, f, v = dp.eval(coords.reshape(1, -1), cell.reshape(1, 9), atype)
        sync_dev()
        e_scalar = float(np.asarray(e).reshape(-1)[0])
        f_arr = np.asarray(f, dtype=np.float64).reshape(n_atoms, 3)
        vol = abs(float(np.linalg.det(cell)))
        v_arr = np.asarray(v, dtype=np.float64).reshape(3, 3)
        stress_gpa = (v_arr / vol * EV_A3_TO_GPA) if vol > 1e-12 else np.zeros((3, 3), dtype=np.float64)

        out_npz = Path(req["output_npz"])
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = out_npz.with_suffix(".tmp.npz")
        np.savez(
            str(tmp_npz),
            energy_eV=np.array(e_scalar, dtype=np.float64),
            forces_eV_per_angstrom=f_arr,
            virial_eV=v_arr,
            stress_GPa=stress_gpa,
        )
        os.replace(tmp_npz, out_npz)
        _emit_proto({
            "protocol": "dpa4-predict-stream/1.0",
            "id": req_id,
            "ok": True,
            "atoms": n_atoms,
            "energy_eV": e_scalar,
            "output_npz": str(out_npz),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        })
    except Exception as exc:
        _emit_proto({
            "protocol": "dpa4-predict-stream/1.0",
            "id": req_id,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        })

_PROTO_OUT.flush()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
PYEOF
"$PYTHON_BIN" -u "$TMP_PY" "$MODEL"
