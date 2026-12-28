"""v9l X1 coordinate-descent tuning contract.

Covers wrapper payload copy/check/import, TASK-conditioned enablement
(A01/G06 on; A08 off by default because A08 cold tuning exceeds the official
Run2/3/4 1800 s hard timeout), formal-recipe numb_steps>=2000 gate, and
in-process Inductor config re-application at compile_fx and Scheduler.__init__
using stub torch modules (no GPU/torch).
"""
from __future__ import annotations

import contextlib
import io
import json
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
X1 = REPO / "train" / "f6" / "x1_at.py"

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


def extract_env_block(derived: str) -> str:
    start = derived.index("# --- v9 F6 production env")
    end = derived.index('export PYTHONPATH="/opt/dpa-training/bin:', start)
    return derived[start:end]


def run_env_block(block: str, task: str, extra_env: dict | None = None,
                  recipe_payload: dict | None = None,
                  recipe_text: str | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items()
           if k not in ("DPA_X1_AT", "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING",
                        "DPA_INDUCTOR_TILING", "DPA_INDUCTOR_TILING_TASKS", "DPA_LOSS_FUSION")}
    env.update(extra_env or {})
    with tempfile.TemporaryDirectory() as td:
        rec = Path(td) / "recipe.json"
        if recipe_text is not None:
            rec.write_text(recipe_text, encoding="utf-8")
        else:
            cfg = recipe_payload if recipe_payload is not None else {"training": {"numb_steps": 48000}}
            rec.write_text(json.dumps(cfg), encoding="utf-8")
        script = (
            f"TASK={task}\n"
            "OUT_DIR=/tmp\n"
            f"RECIPE={json.dumps(str(rec))}\n"
            + block
            + '\necho "VAL:$DPA_X1_AT:${TORCHINDUCTOR_COORDINATE_DESCENT_TUNING:-UNSET}"\n'
        )
        return subprocess.run(["bash", "-euo", "pipefail", "-c", script],
                              env=env, capture_output=True, text=True, timeout=30)


X1_STUB_RUNNER = r'''
import importlib.util, os, sys, types

path, enabled = sys.argv[1], sys.argv[2]
os.environ["DPA_X1_AT"] = enabled
os.environ.pop("X1_AT_NO_AUTO_INSTALL", None)
sys.dont_write_bytecode = True

cfg = types.ModuleType("torch._inductor.config")
cfg.coordinate_descent_tuning = False
calls = []

def orig_compile_fx(*a, **kw):
    calls.append(("compile_fx", cfg.coordinate_descent_tuning))
    return "cfx"

cfx = types.ModuleType("torch._inductor.compile_fx")
cfx.compile_fx = orig_compile_fx
sched = types.ModuleType("torch._inductor.scheduler")

class Scheduler:
    def __init__(self, *a, **kw):
        calls.append(("Scheduler", cfg.coordinate_descent_tuning))

sched.Scheduler = Scheduler
ind = types.ModuleType("torch._inductor")
ind.config = cfg
ind.compile_fx = cfx
ind.scheduler = sched
torch_mod = types.ModuleType("torch")
torch_mod._inductor = ind
sys.modules["torch"] = torch_mod
sys.modules["torch._inductor"] = ind
sys.modules["torch._inductor.config"] = cfg
sys.modules["torch._inductor.compile_fx"] = cfx
sys.modules["torch._inductor.scheduler"] = sched

spec = importlib.util.spec_from_file_location("x1_at_under_test", path)
X1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X1)

def _check(cond, msg):
    if not cond:
        raise SystemExit("X1_STUB_CHECK_FAILED: " + msg)

if enabled == "0":
    _check(cfx.compile_fx is orig_compile_fx, "compile_fx should not be wrapped when disabled")
    _check(not getattr(Scheduler.__init__, "_x1_at_wrapped", False), "Scheduler should not be wrapped when disabled")
    _check(cfg.coordinate_descent_tuning is False, "config must remain False when disabled")
    _check(calls == [], f"no target calls expected when disabled, got {calls}")
    print("OK_OFF")
else:
    _check(cfg.coordinate_descent_tuning is True, "config must be True after import")
    _check(bool(getattr(cfx.compile_fx, "_x1_at_wrapped", False)), "compile_fx wrapper missing")
    _check(bool(getattr(Scheduler.__init__, "_x1_at_wrapped", False)), "Scheduler wrapper missing")
    cfg.coordinate_descent_tuning = False
    _check(cfx.compile_fx() == "cfx", "wrapped compile_fx must delegate to original")
    _check(cfg.coordinate_descent_tuning is True, "compile_fx must re-apply config")
    cfg.coordinate_descent_tuning = False
    Scheduler()
    _check(cfg.coordinate_descent_tuning is True, "Scheduler must re-apply config")
    _check(calls == [("compile_fx", True), ("Scheduler", True)], f"unexpected recorded target calls: {calls}")
    _check(X1.STATE["installed"] is True and X1.STATE["applied"] >= 2, "STATE must show installed and applied >= 2")
    print("OK_ON")
'''


class X1PayloadAndEnvTest(unittest.TestCase):
    def test_wrapper_copies_checks_and_imports_x1_at(self):
        wrapper = WRAPPER.read_text()
        self.assertTrue(X1.is_file(), str(X1))
        self.assertIn('"$F6_BUNDLE/x1_at.py"', wrapper)
        self.assertIn("h1b_a01_ops x7_splitk x1_at", wrapper)
        self.assertIn("TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=1", wrapper)
        self.assertIn("import x1_at", wrapper)
        derived = derive(MOCK_BASE)
        self.assertIn('export TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=1', derived)
        self.assertLess(derived.index("import x7_splitk"), derived.index('os.environ.get("DPA_X1_AT"'))
        self.assertLess(derived.index('os.environ.get("DPA_X1_AT"'), derived.index("import x1_at"))

    def test_task_conditioned_enablement_and_override(self):
        block = extract_env_block(derive(MOCK_BASE))
        proc = run_env_block(block, "A01")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:1:1", proc.stdout)
        for task in ("A08",):
            proc = run_env_block(block, task)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("VAL:0:UNSET", proc.stdout)
        # v9af: G06 formal default ON (D-line X1 + AutotuneCache seed candidate)
        proc = run_env_block(block, "G06")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:1:1", proc.stdout)
        proc = run_env_block(block, "A08", {"DPA_X1_AT": "1"})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:1:1", proc.stdout)
        proc = run_env_block(block, "G06", {"DPA_X1_AT": "1"})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:1:1", proc.stdout)
        proc = run_env_block(block, "A01", {"DPA_X1_AT": "0"})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:0:UNSET", proc.stdout)
        # Empty string falls back to the TASK default (shell :- semantics); whitespace is invalid.
        proc = run_env_block(block, "A01", {"DPA_X1_AT": ""})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:1:1", proc.stdout)
        proc = run_env_block(block, "A08", {"DPA_X1_AT": ""})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:0:UNSET", proc.stdout)
        proc = run_env_block(block, "G06", {"DPA_X1_AT": ""})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:1:1", proc.stdout)
        proc = run_env_block(block, "G06", {"DPA_X1_AT": "0"})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:0:UNSET", proc.stdout)
        proc = run_env_block(block, "A01", {"DPA_X1_AT": " "})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("DPA_X1_AT must be 0 or 1", proc.stderr)
        proc = run_env_block(block, "A01", {"DPA_X1_AT": "abc"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("DPA_X1_AT must be 0 or 1", proc.stderr)

    def test_recipe_steps_gate_40_off_2000_on_invalid_exit2(self):
        block = extract_env_block(derive(MOCK_BASE))
        for steps, expected in ((40, "VAL:0:UNSET"), (1999, "VAL:0:UNSET"),
                                (2000, "VAL:1:1"), (48000, "VAL:1:1")):
            with self.subTest(steps=steps):
                proc = run_env_block(
                    block, "A01",
                    recipe_payload={"training": {"numb_steps": steps}},
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn(expected, proc.stdout)
        # short recipe stays off even with explicit DPA_X1_AT=1
        proc = run_env_block(
            block, "A01", {"DPA_X1_AT": "1"},
            recipe_payload={"training": {"numb_steps": 40}},
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:0:UNSET", proc.stdout)
        # A08 formal recipe default off; explicit override can enable it.
        # v9af: G06 formal default ON (checked separately below).
        for task in ("A08",):
            proc = run_env_block(
                block, task,
                recipe_payload={"training": {"numb_steps": 48000}},
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("VAL:0:UNSET", proc.stdout)
            proc = run_env_block(
                block, task, {"DPA_X1_AT": "1"},
                recipe_payload={"training": {"numb_steps": 48000}},
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("VAL:1:1", proc.stdout)
        proc = run_env_block(
            block, "G06",
            recipe_payload={"training": {"numb_steps": 12000}},
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("VAL:1:1", proc.stdout)
        # invalid/missing/typed numb_steps fail closed with exit 2
        bad_payloads = [
            {}, {"training": {}}, {"training": {"numb_steps": "2000"}},
            {"training": {"numb_steps": -1}}, {"training": {"numb_steps": True}},
            {"training": {"numb_steps": None}}, {"training": {"numb_steps": 2000.0}},
        ]
        for bad in bad_payloads:
            with self.subTest(bad=bad):
                proc = run_env_block(block, "A01", recipe_payload=bad)
                self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
                self.assertIn("numb_steps", proc.stderr)
        proc = run_env_block(block, "A01", recipe_text="{not-json")
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("numb_steps", proc.stderr)

    def test_import_branch_only_imports_x1_at_when_enabled(self):
        derived = derive(MOCK_BASE)
        m = re.search(r"# >>> v9 F6.*?# <<< v9 F6\n", derived, re.S)
        self.assertIsNotNone(m)
        block = m.group(0)

        def run_case(extra_env):
            recorded = []
            real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__
            import builtins as real_builtins
            fake_builtins = types.ModuleType("builtins")
            for attr in dir(real_builtins):
                if not hasattr(fake_builtins, attr):
                    setattr(fake_builtins, attr, getattr(real_builtins, attr))

            def fake_import(name, *a, **kw):
                recorded.append(name)
                if name in ("f6_inject", "h1b_inject", "b1_inject", "h1b_frameid_a08", "x7_splitk", "x1_at"):
                    return types.ModuleType(name)
                return real_import(name, *a, **kw)

            fake_builtins.__import__ = fake_import
            env = {"os": os, "sys": sys, "__builtins__": fake_builtins}
            old_env = dict(os.environ)
            old_argv = sys.argv
            old_cwd = os.getcwd()
            out_buf = io.StringIO()
            try:
                with tempfile.TemporaryDirectory() as td:
                    model = Path(td) / "model.pt"
                    model.write_bytes(b"stub")
                    for k in [k for k in os.environ if k.startswith(("H1B_", "STAGE1_", "X7_", "DPA_X1_AT"))]:
                        os.environ.pop(k, None)
                    os.environ["DPA_TRAIN_F6"] = "1"
                    os.environ["G2_CASE"] = "A01"
                    os.environ.update(extra_env)
                    sys.argv = ["dp", str(Path(td) / "input.json"), str(model)]
                    os.chdir(td)
                    with contextlib.redirect_stdout(out_buf):
                        exec(compile(block, "<inject>", "exec"), env)
            finally:
                os.chdir(old_cwd)
                os.environ.clear()
                os.environ.update(old_env)
                sys.argv = old_argv
            return recorded, out_buf.getvalue()

        recorded, out = run_case({"DPA_X1_AT": "1"})
        self.assertIn("x1_at", recorded)
        self.assertLess(recorded.index("x7_splitk"), recorded.index("x1_at"))
        # v9af: wrapper also prints inductor_tiling armed/disabled lines (v9aa+);
        # only the x1-specific disabled line must be absent when X1 is ON.
        self.assertNotIn("[x1_at] disabled", out)
        recorded, out = run_case({"DPA_X1_AT": "0"})
        self.assertNotIn("x1_at", recorded)
        self.assertIn("[x1_at] disabled: DPA_X1_AT=0", out)


class X1ModuleBehaviorTest(unittest.TestCase):
    def run_stub(self, enabled: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-c", X1_STUB_RUNNER, str(X1), enabled],
            capture_output=True, text=True, timeout=60,
            env={**os.environ, "PYTHONOPTIMIZE": "0", "PYTHONDONTWRITEBYTECODE": "1"},
        )

    def test_disabled_does_not_patch_or_touch_config(self):
        proc = self.run_stub("0")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK_OFF", proc.stdout)

    def test_enabled_applies_config_and_wraps_both_inductor_sites(self):
        proc = self.run_stub("1")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK_ON", proc.stdout)
        self.assertIn("[x1_at] armed", proc.stdout)


if __name__ == "__main__":
    unittest.main()
