#!/usr/bin/env bash
# v9 F6 bundle-opt wrapper (task/v9-candidate; F6-adapt line, runs/speed/f6-adapt).
#
# Entry handoff: submission/train/run_train.sh (v9 prelude) exports
# DPA_OPT_DELEGATED=1 and execs this wrapper from the Wenyon bundle
# (train/opt/). The wrapper derives a TEMPORARY copy of the pristine official
# base (train/opt/run_train_base.sh, sha-pinned r3 starter 0ac0cefb) with the
# F6 production graph-training injection, then execs it. /opt and the base
# file are never modified.
#
# F6 = official F6 graph-training whole-machine adaptation (v9a main lever):
#   overlay modules byte-exact from the image /opt/dpa4-delivery/f6/overlay.tar.gz
#   (official delivery, nine-manifest SHA attested by the F6 line) + bucket
#   plans regenerated for the HOF recipes (A01 K6/G06 K4/A08 K9, coverage 1.0)
#   + b4 representative/preload adaptations + f6_inject install order
#   (child_combo variant-A + child_g2 G-arm; science-bundle independent).
#   Verified: three-task vs T4 train geomean ~1.70x, 100% replay zero fallback,
#   A01/G06 keep-true ratio 1.0000 vs v7ref, A08 F6==pristine same-node parity
#   (runs/speed/f6-adapt/report.md, commit 0c3c100).
#
# Opt-in switch (environment only):
#   DPA_TRAIN_F6=1   F6 production graph training (default set by the v9 entry
#                    for all three tasks when truly unset; explicit values incl.
#                    empty string pass through, illegal values exit 2).
#   DPA_TRAIN_SYNC_ELIM / DPA_TRAIN_FIXED_BUILD: must be unset or 0. =1 is
#                    REFUSED exit 3 (composition with F6 capture unverified;
#                    the verified F6 chain is pristine-base + F6 only).
#
# Precision redlines: TF32 / MUSA double cast / DP_ACT_INFER enablement refused
# exit 3 (same contract as v7/v8). training.enable_compile never touched.
#
# Exit codes: 2 = usage/validation/payload error; 3 = precision/composition
# refusal; otherwise the official script's own exit code (exec propagation).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_OPT_TRAIN_DIR="${DPA_OPT_TRAIN_DIR:-/opt/dpa-opt/train}"
if [[ "${DPA_OPT_DELEGATED:-0}" == "1" && -f "${_OPT_TRAIN_DIR}/run_train_base.sh" ]]; then
  BASE_SCRIPT="${_OPT_TRAIN_DIR}/run_train_base.sh"
else
  # L1 (reviewer ses_d8a53d799): fallback resolves the pristine base copy in
  # bundle layout (train/opt/ sibling), never the submission entry.
  BASE_SCRIPT="${DPA_TRAIN_BASE_SCRIPT:-}"
  if [[ -z "$BASE_SCRIPT" ]]; then
    for _cand in "$SCRIPT_DIR/run_train_base.sh" "$SCRIPT_DIR/../run_train_base.sh"; do
      if [[ -f "$_cand" ]]; then BASE_SCRIPT="$_cand"; break; fi
    done
  fi
fi
if [[ ! -f "$BASE_SCRIPT" ]]; then
  echo "[run_train_opt] ERROR: official base script not found: $BASE_SCRIPT" >&2
  exit 2
fi
# M2 (reviewer ses_d8a53d799, lead partial-fix adjudicated): runtime SHA pin on
# the pristine base (same contract as make_f6_derived.py), before derivation.
BASE_SHA_EXPECT="0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c"
_base_sha="$(sha256sum "$BASE_SCRIPT" | awk '{print $1}')"
if [[ "$_base_sha" != "$BASE_SHA_EXPECT" ]]; then
  echo "[run_train_opt] ERROR: base script SHA drift (expected $BASE_SHA_EXPECT, got $_base_sha); refusing" >&2
  exit 2
fi

# --- Precision redline guard ------------------------------------------------
for var in TORCH_ALLOW_TF32_MUBLAS_OVERRIDE TF32_OVERRIDE_ENABLE NVIDIA_TF32_OVERRIDE TORCH_USE_MUSA_DOUBLE_CAST; do
  value="${!var:-}"
  if [[ -n "$value" && "$value" != "0" ]]; then
    echo "[run_train_opt] refused: $var=$value enables TF32/precision-lock override (S5000 redline; keep 0)" >&2
    exit 3
  fi
done
if [[ -n "${DP_ACT_INFER:-}" && "${DP_ACT_INFER}" != "0" ]]; then
  echo "[run_train_opt] refused: DP_ACT_INFER=${DP_ACT_INFER} (torch_musa #150 stale RNG -> silent wrong gradients)" >&2
  exit 3
fi

# --- Switch validation ------------------------------------------------------
case "${DPA_TRAIN_F6:-}" in
  ""|0|1) ;;
  *) echo "[run_train_opt] ERROR: DPA_TRAIN_F6 must be 0 or 1, got '${DPA_TRAIN_F6}'" >&2; exit 2 ;;
esac
for sw in DPA_TRAIN_SYNC_ELIM DPA_TRAIN_FIXED_BUILD; do
  val="${!sw:-}"
  if [[ -n "$val" && "$val" != "0" ]]; then
    echo "[run_train_opt] refused: $sw=$val composition with F6 capture is unverified (verified chain = pristine base + F6 only)" >&2
    exit 3
  fi
done

_F6="${DPA_TRAIN_F6:-0}"
if [[ "$_F6" != "1" ]]; then
  # Explicit OFF: pristine official base, byte-transparent.
  export DPA_OPT_DELEGATED=1
  export PYTHONDONTWRITEBYTECODE=1
  exec bash "$BASE_SCRIPT" "$@"
fi

# --- v9r fast-guard env gate (default ON; fail-closed 0|1) -----------------
_hw_fast_guard="${H1B_FAST_GUARD:-1}"
case "$_hw_fast_guard" in
  0|1) ;;
  *) echo "[run_train_opt] ERROR: H1B_FAST_GUARD must be 0 or 1, got '${H1B_FAST_GUARD}'" >&2; exit 2 ;;
esac
export H1B_FAST_GUARD="$_hw_fast_guard"

# --- X7 split-K factor validation (default 32; integer required) -----------
_x7_split_s="${X7_SPLIT_S:-32}"
case "$_x7_split_s" in
  *[!0-9]*)
    echo "[run_train_opt] ERROR: X7_SPLIT_S must be a non-negative integer, got '${X7_SPLIT_S}'" >&2
    exit 2
    ;;
esac

# --- F6 payload setup (bundle -> /dev/shm; /opt untouched) ------------------
F6_BUNDLE="$SCRIPT_DIR/../f6"
if [[ ! -f "$F6_BUNDLE/f6_inject.py" ]]; then
  echo "[run_train_opt] ERROR: F6 bundle payload missing: $F6_BUNDLE/f6_inject.py" >&2
  exit 2
fi
OVERLAY_TAR="/opt/dpa4-delivery/f6/overlay.tar.gz"
if [[ ! -f "$OVERLAY_TAR" ]]; then
  echo "[run_train_opt] ERROR: official F6 overlay not in image: $OVERLAY_TAR (F6 requires the official delivery)" >&2
  exit 2
fi
F6_DIR="/dev/shm/f6"
PLANS_DIR="/dev/shm/f6-plans"
# L2 (reviewer ses_d8a53d799): clear stale state before extraction so a prior
# run's leftovers can never shadow the official overlay or bundle adaptations.
rm -rf "$F6_DIR" "$PLANS_DIR"
mkdir -p "$F6_DIR" "$PLANS_DIR"
# Official overlay first (byte-exact core), then bundle adaptations shadow the
# two adapted modules (population_samples b4 representative, preload_graphs b4
# consecutive-window) and add plans/injector. Same install order as the verified
# F6 line (runs/speed/f6-adapt).
tar -xzf "$OVERLAY_TAR" -C "$F6_DIR"
if [[ ! -f "$F6_DIR/production_runtime.py" ]]; then
  # Overlay tar may carry a single top-level directory; flatten it.
  _sub="$(find "$F6_DIR" -maxdepth 2 -name production_runtime.py -printf '%h\n' | head -n 1)"
  if [[ -n "$_sub" && "$_sub" != "$F6_DIR" ]]; then
    cp -r "$_sub/." "$F6_DIR/"
  else
    echo "[run_train_opt] ERROR: overlay extraction missing production_runtime.py" >&2
    exit 2
  fi
fi
cp "$F6_BUNDLE/f6_inject.py" "$F6_BUNDLE/f6_plan_gen.py" \
   "$F6_BUNDLE/population_samples.py" "$F6_BUNDLE/preload_graphs.py" \
   "$F6_BUNDLE/h1b_inject.py" "$F6_BUNDLE/h1b_frameid.py" "$F6_BUNDLE/capacity_patch.py" \
   "$F6_BUNDLE/h1b_frameid_a08.py" "$F6_BUNDLE/b1_inject.py" "$F6_BUNDLE/h1b_a01_ops.py" \
   "$F6_BUNDLE/x7_splitk.py" "$F6_BUNDLE/x1_at.py" "$F6_BUNDLE/h1b_fast_guard.py" \
   "$F6_BUNDLE/loss_fusion.py" "$F6_BUNDLE/inductor_tiling.py" \
   "$F6_BUNDLE/autotune_seed_install.py" \
   "$F6_BUNDLE/A01-bucket-plan.json" "$F6_BUNDLE/A08-bucket-plan.json" \
   "$F6_BUNDLE/G06-bucket-plan.json" "$F6_DIR/"
cp -r "$F6_BUNDLE/f6-plans/." "$PLANS_DIR/"
cp -r "$F6_BUNDLE/autotune_seed" "$F6_DIR/"
for _m in production_runtime production_builder g1_bucket capture_lease cold_admission \
          preload_overlay t1_overlay joint_compaction edge_certificate \
          f6_inject population_samples preload_graphs formal_telemetry h1b_inject h1b_frameid capacity_patch \
          h1b_frameid_a08 b1_inject h1b_a01_ops x7_splitk x1_at h1b_fast_guard inductor_tiling autotune_seed_install \
          tail_padding input_pool sampler_state map_plan checked_plan; do
  if [[ ! -f "$F6_DIR/$_m.py" ]]; then
    echo "[run_train_opt] ERROR: F6 module missing after setup: $_m.py" >&2
    exit 2
  fi
done

# --- Structural pins on the base (anchor drift refuses) ---------------------
ANCHOR='from deepmd.main import main'
anchor_count=$(grep -cFx "$ANCHOR" "$BASE_SCRIPT" || true)
if [[ "$anchor_count" != "2" ]]; then
  echo "[run_train_opt] ERROR: base anchor drift (expected 2 '$ANCHOR', got ${anchor_count:-0})" >&2
  exit 2
fi
ENV_MARK='export PYTHONPATH="/opt/dpa-training/bin:'
env_count=$(grep -cF "$ENV_MARK" "$BASE_SCRIPT" || true)
if [[ "$env_count" != "1" ]]; then
  echo "[run_train_opt] ERROR: base PYTHONPATH mark drift (expected 1, got ${env_count:-0})" >&2
  exit 2
fi
DROP_OLD=':/opt/app-runtime:/opt/deepmd-kit:${PYTHONPATH:-}'
drop_count=$(grep -cF "$DROP_OLD" "$BASE_SCRIPT" || true)
if [[ "$drop_count" != "1" ]]; then
  echo "[run_train_opt] ERROR: base PYTHONPATH drop anchor drift (expected 1, got ${drop_count:-0})" >&2
  exit 2
fi

# BusyBox mktemp: template must end in XXXXXX (no suffix).
DERIVED="$(mktemp "${TMPDIR:-/tmp}/dpa-f6-train-XXXXXX")"
python3 - "$BASE_SCRIPT" "$DERIVED" <<'INJECT'
import sys
from pathlib import Path

base_p, out_p = sys.argv[1:3]
text = Path(base_p).read_text(encoding="utf-8")

env_block = '''
# --- v9 F6 production env (official candidate_config FIXED + G-arm switches) ---
export DPA_FAST=1
export TORCH_LOGS=recompiles
export G2_CASE="$TASK"
# loss fusion (energy+force MSE): per-task default; explicit env value wins
# Approved composition (2026-12-19): loss fusion ON for A01/A08/G06.
_loss_fusion_default=1
case "$TASK" in
  A01) _loss_fusion_default=1 ;;
  A08) _loss_fusion_default=1 ;;
  G06) _loss_fusion_default=1 ;;
esac
export DPA_LOSS_FUSION="${DPA_LOSS_FUSION:-$_loss_fusion_default}"
case "$DPA_LOSS_FUSION" in
  0|1) ;;
  *) echo "[run_train_opt] ERROR: DPA_LOSS_FUSION must be 0 or 1, got '${DPA_LOSS_FUSION}'" >&2; exit 2 ;;
esac
echo "[run_train_opt] loss fusion=$DPA_LOSS_FUSION (TASK=$TASK)" >&2
export G2_PRODUCTION=1 G2_NATIVE_ONLY=0 G2_FORMAL=1 G2_MATH=0
export COMBO_VARIANT=A W1_VARIANT=preload-graph-grid T1_VARIANT=all
export OPT7_G6_GEMM=1 OPT7_G6_DIAGNOSTIC=0 W8_VALIDATE=0 W8_PROFILE=0 W8_NEGATIVE=
export OPT7_G9_SAFE_TAIL=0 OPT7_G9_PAD_TAIL=1 OPT7_G9_NATIVE_OUT=1
export TORCHINDUCTOR_COMPILE_THREADS=4 TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1 TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE=0
export OMP_NUM_THREADS=6 DP_INTRA_OP_PARALLELISM_THREADS=6 DP_INTER_OP_PARALLELISM_THREADS=1
export W8_GUARD="${F6_W8_GUARD:-0}"
export H1B_FAST_GUARD="${H1B_FAST_GUARD:-1}"
export G2_RESULT="$OUT_DIR/graph-state"
export X7_SPLIT_S="${X7_SPLIT_S:-32}"
# v9l X1 Inductor coordinate-descent tuning: A01 ON by default; A08 and G06 OFF
# by default (A08 cold tuning 2105.69 s exceeds the official Run2/3/4 1800 s
# hard timeout; G06 time threshold 1583.79 s risks cold tuning cost). DPA_X1_AT=0|1
# is an explicit runtime override for shadow measurement.
_x1_steps="$(python3 - "$RECIPE" <<'PYX1'
import json, sys
try:
    with open(sys.argv[1], encoding="utf-8") as f:
        cfg = json.load(f)
    v = cfg.get("training", {}).get("numb_steps")
except Exception as exc:
    print(f"RECIPE_READ_ERROR {exc}", file=sys.stderr)
    raise SystemExit(2)
if isinstance(v, bool) or not isinstance(v, int) or v < 1:
    print(f"INVALID_NUMB_STEPS {v!r}", file=sys.stderr)
    raise SystemExit(2)
print(v)
PYX1
)" || { echo "[run_train_opt] ERROR: cannot read effective training.numb_steps from $RECIPE" >&2; exit 2; }
_x1_at_default=0
case "$TASK" in A01|G06) _x1_at_default=1 ;; esac
export DPA_X1_AT="${DPA_X1_AT:-$_x1_at_default}"
case "$DPA_X1_AT" in
  0|1) ;;
  *) echo "[run_train_opt] ERROR: DPA_X1_AT must be 0 or 1, got '${DPA_X1_AT}'" >&2; exit 2 ;;
esac
# Principle: X1 is enabled only on legal formal recipes (official numb_steps >= 2000).
# Sub-2000 recipes are smoke/short runs (official selftest writes numb_steps=40 into
# the effective recipe JSON passed via --recipe); cold tuning there is pure waste
# and exceeds the official 600 s smoke timeout, so X1 is forced OFF for them.
if [[ "$_x1_steps" -lt 2000 ]]; then
  _x1_at_effective=0
  _x1_reason="numb_steps=${_x1_steps}<2000 smoke"
else
  _x1_at_effective="$DPA_X1_AT"
  _x1_reason="numb_steps=${_x1_steps}>=2000 formal"
fi
export DPA_X1_AT="$_x1_at_effective"
if [[ "$DPA_X1_AT" == "1" ]]; then
  export TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=1
  echo "[run_train_opt] X1 coordinate-descent ON ($_x1_reason; TASK=$TASK)" >&2
else
  unset TORCHINDUCTOR_COORDINATE_DESCENT_TUNING || true
  echo "[run_train_opt] X1 coordinate-descent OFF ($_x1_reason; TASK=$TASK)" >&2
fi
# Inductor tiling compiler config (per-task switch; process-local).
# Approved composition (2026-12-19): tiling ON only for A01,G06 (A08 OFF).
# Specify via env default; keep the upstream patch's placeholder line below unchanged.
# Explicit DPA_INDUCTOR_TILING_TASKS / DPA_INDUCTOR_TILING values always win.
export DPA_INDUCTOR_TILING_TASKS="${DPA_INDUCTOR_TILING_TASKS:-A01,G06}"
# Enable only listed tasks by default; DPA_INDUCTOR_TILING=0|1 is a global override.
# DPA_INDUCTOR_TILING_TASKS accepts a comma list (empty disables all tasks).
_tiling_tasks="${DPA_INDUCTOR_TILING_TASKS-A01,A08,G06}"
case "${DPA_INDUCTOR_TILING:-auto}" in
  auto)
    case ",${_tiling_tasks}," in
      *",${TASK},"*) export DPA_INDUCTOR_TILING=1 ;;
      *) export DPA_INDUCTOR_TILING=0 ;;
    esac ;;
  0|1) export DPA_INDUCTOR_TILING ;;
  *) echo "[run_train_opt] ERROR: DPA_INDUCTOR_TILING must be auto|0|1, got '${DPA_INDUCTOR_TILING}'" >&2; exit 2 ;;
esac
echo "[run_train_opt] Inductor tiling ${DPA_INDUCTOR_TILING} (TASK=$TASK tasks=${_tiling_tasks})" >&2
export TORCHINDUCTOR_CACHE_DIR="/tmp/dpa-fast-cache-0/inductor/f6h1bC-${TASK}"
export TRITON_CACHE_DIR="/tmp/dpa-fast-cache-0/triton-f6h1bC-${TASK}"
'''

inject = (
    "# >>> v9 F6 (DPA_TRAIN_F6=1; derived copy, /opt untouched)\n"
    'if os.environ.get("DPA_TRAIN_F6", "0") == "1":\n'
    "    sys.dont_write_bytecode = True\n"
    '    sys.path.insert(0, "/dev/shm/f6")\n'
    "    import json as _json, hashlib as _hashlib\n"
    '    with open("diagnostic.json", "w") as _f:\n'
    '        _json.dump({"model_sha256": _hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()}, _f)\n'
    "    import f6_inject\n"
    '    print("[f6] installed: " + _json.dumps({"overlay": "/dev/shm/f6", "case": os.environ.get("G2_CASE")}), flush=True)\n'
    "# >>> h1b e2e (A08 only; frame-ID sampler + captured gather)\n"
    '    if os.environ.get("G2_CASE") == "A08":\n'
    '        os.environ.setdefault("H1B_ADAM", "foreach")\n'
    '        os.environ.setdefault("H1B_POOL", "1")\n'
    '        os.environ.setdefault("H1B_CAP_PLAN", "1")\n'
    '        if os.environ.get("H1B_CAP_PLAN") == "0":\n'
    '            print("[h1b] ERROR: A08 requires H1B_CAP_PLAN=1 (A08 plan caps are 128-granularity; capacity patch must be enabled); refusing inherited H1B_CAP_PLAN=0", file=sys.stderr, flush=True)\n'
    "            raise SystemExit(2)\n"
    '        os.environ.setdefault("H1B_P0", "1")\n'
    '        os.environ.setdefault("H1B_P1", "1")\n'
    "        import h1b_frameid_a08 as _h1b_frameid_a08\n"
    '        sys.modules["h1b_frameid"] = _h1b_frameid_a08\n'
    "        import h1b_inject\n"
    '        print("[h1b] installed: A08 frame-ID sampler + captured gather + S5b cap plan", flush=True)\n'
    "# <<< h1b e2e\n"
    "# >>> b1 full-frame pool (A01/G06 only; DPA_B1_POOL=0|1 default 1)\n"
    '    if os.environ.get("G2_CASE") in ("A01", "G06"):\n'
    '        _b1_raw = os.environ.get("DPA_B1_POOL", "1")\n'
    '        if _b1_raw not in ("0", "1"):\n'
    '            print(f"[b1] ERROR: DPA_B1_POOL must be 0|1, got {_b1_raw!r}", file=sys.stderr, flush=True)\n'
    "            raise SystemExit(2)\n"
    '        if _b1_raw == "1":\n'
    "            import b1_inject\n"
    '            print(f"[b1] installed: {os.environ.get(\'G2_CASE\')} aligned frame-ID + full-frame pool + H1b in-graph gather/compose", flush=True)\n'
    "# <<< b1 full-frame pool\n"
    "# >>> x7 split-K injection (v9j runtime patch; default X7_SPLIT_S=32 ON)\n"
    "    import x7_splitk\n"
    '    print("[x7] imported: X7_SPLIT_S=" + os.environ.get("X7_SPLIT_S", "0"), flush=True)\n'
    "# <<< x7 split-K injection\n"
    "# >>> x1 coordinate-descent tuning (v9l compiler-level; A01 ON, A08/G06 OFF by default)\n"
    '    if os.environ.get("DPA_X1_AT", "0") == "1":\n'
    "        import x1_at\n"
    "    else:\n"
    '        print("[x1_at] disabled: DPA_X1_AT=0", flush=True)\n'
    "# <<< x1 coordinate-descent tuning\n"
    "# >>> inductor tiling compiler config (compiler-level; per-task switch)\n"
    '    if os.environ.get("DPA_INDUCTOR_TILING", "0") == "1":\n'
    "        import inductor_tiling\n"
    "    else:\n"
    '        print("[inductor_tiling] disabled: DPA_INDUCTOR_TILING=0", flush=True)\n'
    "# <<< inductor tiling compiler config\n"
    "# >>> autotune seed install (G06 X1 candidate; data-only tuning metadata)\n"
    '    if os.environ.get("G2_CASE") == "G06" and os.environ.get("DPA_AUTOTUNE_SEED", "1") == "1":\n'
    "        import autotune_seed_install\n"
    "# <<< autotune seed install\n"
    "# <<< v9 F6\n"
)

anchor = "from deepmd.main import main\n"
prefix, suffix = text.split(anchor, 1)
text = prefix + inject + anchor + suffix
env_mark = 'export PYTHONPATH="/opt/dpa-training/bin:'
assert text.count(env_mark) == 1
text = text.replace(env_mark, env_block + env_mark, 1)
# array_api_compat reviewed-source alignment (F6 line fix): drop the
# /opt/deepmd-kit shadow so the dist-packages source bound by w1_manifest wins.
drop_old = ':/opt/app-runtime:/opt/deepmd-kit:${PYTHONPATH:-}'
assert text.count(drop_old) == 1
text = text.replace(drop_old, ':/opt/app-runtime:${PYTHONPATH:-}', 1)

ckpt_norm_block = '''# >>> v9j checkpoint normalization (official 02:19 caliber: model.ckpt.pt must be a regular file)
_ckpt_alias="$OUT_DIR/model.ckpt.pt"
if [[ -L "$_ckpt_alias" ]]; then
  _ckpt_src="$(readlink -f "$_ckpt_alias" || true)"
  if [[ -z "$_ckpt_src" || ! -f "$_ckpt_src" || -L "$_ckpt_src" ]]; then
    echo "ERROR: model.ckpt.pt symlink target is not a regular file: $_ckpt_alias -> ${_ckpt_src:-?}" >&2
    exit 1
  fi
  _ckpt_src_sha="$(sha256sum "$_ckpt_src" | awk '{print $1}')"
  _ckpt_tmp="$OUT_DIR/.model.ckpt.pt.regular.$$"
  rm -f "$_ckpt_tmp"
  if ! cp -p "$_ckpt_src" "$_ckpt_tmp"; then
    rm -f "$_ckpt_tmp"
    echo "ERROR: failed to copy checkpoint target to regular file: $_ckpt_src" >&2
    exit 1
  fi
  _ckpt_tmp_sha="$(sha256sum "$_ckpt_tmp" | awk '{print $1}')"
  if [[ "$_ckpt_tmp_sha" != "$_ckpt_src_sha" ]]; then
    rm -f "$_ckpt_tmp"
    echo "ERROR: checkpoint copy sha256 mismatch: $_ckpt_tmp_sha != $_ckpt_src_sha" >&2
    exit 1
  fi
  mv -f "$_ckpt_tmp" "$_ckpt_alias"
  if [[ ! -f "$_ckpt_alias" || -L "$_ckpt_alias" ]]; then
    echo "ERROR: model.ckpt.pt is not a regular file after normalization" >&2
    exit 1
  fi
  _ckpt_final_sha="$(sha256sum "$_ckpt_alias" | awk '{print $1}')"
  if [[ "$_ckpt_final_sha" != "$_ckpt_src_sha" ]]; then
    echo "ERROR: normalized model.ckpt.pt sha256 mismatch: $_ckpt_final_sha != $_ckpt_src_sha" >&2
    exit 1
  fi
  echo "[run_train_opt] ckpt normalized: model.ckpt.pt regular copy of $(basename "$_ckpt_src") sha256=$_ckpt_final_sha bytes=$(stat -c %s "$_ckpt_alias")"
elif [[ -f "$_ckpt_alias" ]]; then
  echo "[run_train_opt] ckpt already regular: model.ckpt.pt sha256=$(sha256sum "$_ckpt_alias" | awk '{print $1}') bytes=$(stat -c %s "$_ckpt_alias")"
else
  echo "ERROR: model.ckpt.pt is missing or not a regular file in $OUT_DIR" >&2
  exit 1
fi
# <<< v9j checkpoint normalization
'''
ckpt_marker = '# Export frozen model (dp --pt-expt freeze -o frozen.pth writes frozen.pt2).\n'
assert text.count(ckpt_marker) == 1
text = text.replace(ckpt_marker, ckpt_norm_block + ckpt_marker, 1)
Path(out_p).write_text(text, encoding="utf-8")
print(f"[run_train_opt] F6 derived {out_p}", flush=True)
INJECT

# M2: base must be byte-untouched by derivation (derived copy is a separate file).
_base_sha_after="$(sha256sum "$BASE_SCRIPT" | awk '{print $1}')"
if [[ "$_base_sha_after" != "$BASE_SHA_EXPECT" ]]; then
  echo "[run_train_opt] ERROR: base script mutated during derivation (got $_base_sha_after); refusing" >&2
  exit 2
fi

export DPA_OPT_DELEGATED=1
export PYTHONDONTWRITEBYTECODE=1
exec bash "$DERIVED" "$@"