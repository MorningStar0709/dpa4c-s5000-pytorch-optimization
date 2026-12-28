"""v9j X7 split-K injection contract and checkpoint normalization hardening.

No GPU/torch required: wrapper injection and the capture-time extern GEMM
rewrite are exercised against stub torch modules. Wrapper defaults X7_SPLIT_S
to 32; X7_SPLIT_S=0 leaves every kernel/path untouched (v9i baseline) and
X7_SPLIT_S=32 may only replace the two radial-embedding weight-gradient shapes
inside graph capture. The derived script also normalizes model.ckpt.pt to a
regular file before freeze (official 02:19 checkpoint caliber).
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', category=ResourceWarning)

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "train" / "opt" / "run_train_opt.sh"
X7 = REPO / "train" / "f6" / "x7_splitk.py"

MOCK_BASE = '''#!/usr/bin/env bash
export PYTHONPATH="/opt/dpa-training/bin:/opt/app-runtime:/opt/deepmd-kit:${PYTHONPATH:-}"
python3 -u - <<'DPPY'
import os, sys
from deepmd.main import main
main()
DPPY

# Export frozen model (dp --pt-expt freeze -o frozen.pth writes frozen.pt2).
python3 -u - <<'FZPY'
from deepmd.main import main
main()
FZPY
'''

X7_STUB_RUNNER = r'''
import importlib.util, os, sys, types

module_path, split_s = sys.argv[1], sys.argv[2]
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
orig_calls = []
script_calls = []

class Tensor:
    dtype = "float32"
    def __init__(self, shape):
        self.shape = tuple(shape)
    def dim(self):
        return len(self.shape)
    def copy_(self, other):
        script_calls.append(("copy_", self.shape, other))
        return self

class Graph:
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False

def orig_mm(*a, **kw):
    orig_calls.append(("mm", a, kw))
    return "orig_mm"

def orig_addmm(*a, **kw):
    orig_calls.append(("addmm", a, kw))
    return "orig_addmm"

ns = types.SimpleNamespace(mm=orig_mm, addmm=orig_addmm)
sel = types.ModuleType("torch._inductor.select_algorithm")
sel.extern_kernels = ns
ind = types.ModuleType("torch._inductor")
ind.select_algorithm = sel
torch_mod = types.ModuleType("torch")
torch_mod.Tensor = Tensor
torch_mod.float32 = "float32"
class NoGrad:
    def __enter__(self):
        return None
    def __exit__(self, *a):
        return False
torch_mod.no_grad = lambda: NoGrad()
torch_mod.musa = types.SimpleNamespace(graph=Graph)
sys.modules["torch"] = torch_mod
sys.modules["torch._inductor"] = ind
sys.modules["torch._inductor.select_algorithm"] = sel
os.environ["X7_SPLIT_S"] = split_s
os.environ.pop("X7_NO_AUTO_INSTALL", None)
spec = importlib.util.spec_from_file_location("x7_splitk_under_test", module_path)
X7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X7)

if split_s == "0":
    assert not getattr(ns.mm, "_x7_wrapped", False)
    assert not getattr(ns.addmm, "_x7_wrapped", False)
    assert not getattr(Graph, "_x7_graph_wrapped", False)
    a, b = Tensor((16, 2048)), Tensor((2048, 48))
    with torch_mod.musa.graph():
        out = ns.mm(a, b)
    assert out == "orig_mm", out
    assert orig_calls == [("mm", (a, b), {})], orig_calls
    assert X7.CALLS == []
    print("OK_OFF")
else:
    assert getattr(ns.mm, "_x7_wrapped", False)
    assert getattr(ns.addmm, "_x7_wrapped", False)
    assert getattr(Graph, "_x7_graph_wrapped", False)
    X7.split_k_matmul = lambda mat1, mat2, s: ("split", mat1.shape, mat2.shape, s)
    a, b = Tensor((16, 2048)), Tensor((2048, 48))
    assert ns.mm(a, b) == "orig_mm"
    assert len(X7.CALLS) == 0
    small_a, small_b = Tensor((8, 2048)), Tensor((2048, 8))
    with torch_mod.musa.graph():
        res = ns.mm(a, b)
        assert ns.mm(small_a, small_b) == "orig_mm"
        out_buf = Tensor((24, 8))
        a2, b2 = Tensor((24, 2048)), Tensor((2048, 8))
        res2 = ns.addmm(None, a2, b2, out=out_buf)
        assert res2 is out_buf
    assert res == ("split", (16, 2048), (2048, 48), 32), res
    assert len(X7.CALLS) == 2, X7.CALLS
    assert X7.CALLS[0]["attr"] == "mm"
    assert (X7.CALLS[0]["M"], X7.CALLS[0]["K"], X7.CALLS[0]["N"]) == (16, 2048, 48)
    assert X7.CALLS[0]["S"] == 32 and X7.CALLS[0]["out"] is False
    assert X7.CALLS[1]["attr"] == "addmm" and X7.CALLS[1]["out"] is True
    assert len(orig_calls) == 2, orig_calls
    assert script_calls == [("copy_", (24, 8), ("split", (24, 2048), (2048, 8), 32))], script_calls
    # outside capture after exit is baseline again
    assert ns.mm(a, b) == "orig_mm"
    assert len(X7.CALLS) == 2
    print("OK_ON")
'''


def derive(base_text: str) -> str:
    src = WRAPPER.read_text()
    m = re.search(r"<<'INJECT'\n(.*?)\nINJECT", src, re.S)
    assert m, "INJECT heredoc not found in wrapper"
    inject_py = m.group(1)
    with tempfile.TemporaryDirectory() as td:
        b = Path(td) / "base.sh"
        o = Path(td) / "derived.sh"
        b.write_text(base_text)
        subprocess.run([sys.executable, "-c", inject_py, str(b), str(o)],
                       check=True, cwd=td)
        return o.read_text()


def run_inject_capture(derived: str, case: str, env_extra: dict | None = None):
    m = re.search(r"# >>> v9 F6.*?# <<< v9 F6\n", derived, re.S)
    assert m, "inject block markers not found"
    block = m.group(0)
    recorded = []
    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *a, **kw):
        recorded.append(name)
        if name in ("f6_inject", "h1b_inject", "b1_inject", "h1b_frameid_a08", "x7_splitk"):
            return types.ModuleType(name)
        return real_import(name, *a, **kw)

    import builtins as real_builtins
    fake_builtins = types.ModuleType("builtins")
    for attr in dir(real_builtins):
        if not hasattr(fake_builtins, attr):
            setattr(fake_builtins, attr, getattr(real_builtins, attr))
    fake_builtins.__import__ = fake_import
    env = {"os": os, "sys": sys, "__builtins__": fake_builtins}
    old_env = dict(os.environ)
    old_argv = sys.argv
    exit_code = None
    stdout = stderr = ""
    with tempfile.TemporaryDirectory() as td:
        os.environ["DPA_TRAIN_F6"] = "1"
        os.environ["G2_CASE"] = case
        for k in [k for k in os.environ if k.startswith(("H1B_", "STAGE1_", "X7_"))]:
            os.environ.pop(k, None)
        os.environ.pop("DPA_B1_POOL", None)
        os.environ.update(env_extra or {})
        sys.argv = ["dp", str(Path(td) / "input.json"), str(Path(td) / "model.pt")]
        (Path(td) / "model.pt").write_bytes(b"x")
        cwd = os.getcwd()
        os.chdir(td)
        out_buf, err_buf = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                exec(compile(block, "<inject>", "exec"), env)
        except SystemExit as exc:
            exit_code = exc.code
        finally:
            stdout, stderr = out_buf.getvalue(), err_buf.getvalue()
            os.chdir(cwd)
            os.environ.clear()
            os.environ.update(old_env)
            sys.argv = old_argv
    return recorded, exit_code, stderr, stdout


class X7PayloadContractTest(unittest.TestCase):
    def test_payload_file_and_wrapper_wiring(self):
        self.assertTrue(X7.is_file(), str(X7))
        src = X7.read_text()
        self.assertNotIn("b10_probe", src)
        self.assertNotIn("x5_probe", src)
        wrapper = WRAPPER.read_text()
        self.assertIn("x7_splitk.py", wrapper)
        self.assertIn('export X7_SPLIT_S="${X7_SPLIT_S:-32}"', wrapper)
        m = re.search(r"for _m in (.*?); do", wrapper, re.S)
        self.assertIsNotNone(m)
        self.assertIn("x7_splitk", m.group(1))

    def test_derived_wrapper_imports_x7_after_runtime_and_before_capture(self):
        derived = derive(MOCK_BASE)
        self.assertIn('export X7_SPLIT_S="${X7_SPLIT_S:-32}"', derived)
        self.assertLess(derived.index('export X7_SPLIT_S="${X7_SPLIT_S:-32}"'),
                        derived.index("from deepmd.main import main"))
        rec_a01, rc, err, out = run_inject_capture(derived, "A01")
        self.assertIsNone(rc, err)
        self.assertIn("f6_inject", rec_a01)
        self.assertIn("b1_inject", rec_a01)
        self.assertIn("x7_splitk", rec_a01)
        self.assertLess(rec_a01.index("f6_inject"), rec_a01.index("b1_inject"))
        self.assertLess(rec_a01.index("b1_inject"), rec_a01.index("x7_splitk"))
        self.assertIn("[x7] imported", out)
        rec_a08, rc8, err8, _ = run_inject_capture(derived, "A08")
        self.assertIsNone(rc8, err8)
        self.assertIn("h1b_inject", rec_a08)
        self.assertLess(rec_a08.index("h1b_inject"), rec_a08.index("x7_splitk"))


class X7WrapperHardeningTest(unittest.TestCase):
    def test_derived_script_normalizes_checkpoint_before_freeze(self):
        derived = derive(MOCK_BASE)
        norm = derived.index("# >>> v9j checkpoint normalization")
        marker = derived.index("# Export frozen model (dp --pt-expt freeze -o frozen.pth writes frozen.pt2).")
        self.assertLess(norm, marker)
        self.assertIn('readlink -f "$_ckpt_alias"', derived)
        self.assertIn('mv -f "$_ckpt_tmp" "$_ckpt_alias"', derived)
        self.assertIn('[[ ! -f "$_ckpt_alias" || -L "$_ckpt_alias" ]]', derived)

    def test_invalid_x7_split_s_refused_with_exit2(self):
        # In the public repository official run_train_base.sh is intentionally absent,
        # and run_train_opt.sh checks base-script existence/SHA before switch validation.
        # Exercise the real switch-validation shell block extracted from the wrapper.
        src = WRAPPER.read_text(encoding="utf-8")
        start = src.index("# --- Precision redline guard")
        end = src.index("# --- F6 payload setup")
        block = src[start:end]
        for bad in ("abc", "-1", "1.5"):
            env = {k: v for k, v in os.environ.items() if k not in (
                "DPA_TRAIN_SYNC_ELIM", "DPA_TRAIN_FIXED_BUILD", "TORCH_ALLOW_TF32_MUBLAS_OVERRIDE",
                "TF32_OVERRIDE_ENABLE", "NVIDIA_TF32_OVERRIDE", "TORCH_USE_MUSA_DOUBLE_CAST",
                "DP_ACT_INFER", "H1B_FAST_GUARD")}
            env["DPA_TRAIN_F6"] = "1"
            env["X7_SPLIT_S"] = bad
            proc = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", block],
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertIn("X7_SPLIT_S must be a non-negative integer", proc.stderr)
        for good in ("0", "8", "16", "32"):
            env = {k: v for k, v in os.environ.items() if k not in (
                "DPA_TRAIN_SYNC_ELIM", "DPA_TRAIN_FIXED_BUILD", "TORCH_ALLOW_TF32_MUBLAS_OVERRIDE",
                "TF32_OVERRIDE_ENABLE", "NVIDIA_TF32_OVERRIDE", "TORCH_USE_MUSA_DOUBLE_CAST",
                "DP_ACT_INFER", "H1B_FAST_GUARD")}
            env["DPA_TRAIN_F6"] = "1"
            env["X7_SPLIT_S"] = good
            proc = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", block],
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def _run_norm_block(self, td: Path, setup):
        derived = derive(MOCK_BASE)
        start = derived.index("# >>> v9j checkpoint normalization")
        end = derived.index("# <<< v9j checkpoint normalization")
        end = derived.index("\n", end) + 1
        script = Path(td) / "norm.sh"
        script.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nOUT_DIR=\"$1\"\n"
            + derived[start:end],
            encoding="utf-8",
        )
        setup(Path(td))
        return subprocess.run(
            ["bash", str(script), str(td)],
            capture_output=True, text=True, timeout=30,
        )

    def test_normalization_converts_symlink_to_regular_copy(self):
        def setup(td: Path):
            src = td / "model.ckpt-48000.pt"
            src.write_bytes(b"checkpoint-bytes")
            (td / "model.ckpt.pt").symlink_to(src.name)

        with tempfile.TemporaryDirectory() as td:
            proc = self._run_norm_block(Path(td), setup)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            ckpt = Path(td) / "model.ckpt.pt"
            src = Path(td) / "model.ckpt-48000.pt"
            self.assertTrue(ckpt.is_file())
            self.assertFalse(ckpt.is_symlink())
            self.assertEqual(ckpt.read_bytes(), src.read_bytes())
            self.assertIn("ckpt normalized", proc.stdout)

    def test_normalization_fails_closed_on_broken_symlink(self):
        def setup(td: Path):
            (td / "model.ckpt.pt").symlink_to("missing-model.pt")

        with tempfile.TemporaryDirectory() as td:
            proc = self._run_norm_block(Path(td), setup)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("symlink target is not a regular file", proc.stderr)


class X7InjectionBehaviorTest(unittest.TestCase):
    def run_stub(self, split_s: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-c", X7_STUB_RUNNER, str(X7), split_s],
            capture_output=True, text=True, timeout=60,
        )

    def test_zero_is_baseline_no_patch(self):
        proc = self.run_stub("0")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK_OFF", proc.stdout)

    def test_split32_replaces_only_target_shape_inside_graph_capture(self):
        proc = self.run_stub("32")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK_ON", proc.stdout)


if __name__ == "__main__":
    unittest.main()
