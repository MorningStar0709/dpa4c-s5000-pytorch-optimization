"""CPU tests for H1b/B1 injection env contracts and plan-driven capacity patch.

Adapted from project test sources (v9af test_v9c_h1b_inject.py) to use only Python's
standard library and self-contained stub modules/types. No tests/vendor/ files,
no official overlay source files, and no torch/deepmd/numpy packages are imported.
"""
import ast
import contextlib
import hashlib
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
from unittest import mock


warnings.filterwarnings('ignore', category=ResourceWarning)

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "train" / "opt" / "run_train_opt.sh"
F6 = REPO / "train" / "f6"
H1B = F6 / "h1b_inject.py"
CAP_PATCH = F6 / "capacity_patch.py"
PLAN = F6 / "A08-bucket-plan.json"

_H1B_STUB_RUNNER = r'''
import sys, types
def _stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m
class _Adam:
    def __init__(self, *a, **k): pass
_stub("numpy")
_stub("torch", optim=types.SimpleNamespace(Adam=_Adam),
      autograd=types.SimpleNamespace(graph=types.SimpleNamespace()))
_stub("production_runtime", Controller=type("Controller", (), {}),
      Prepared=type("Prepared", (Exception,), {}), Rejected=type("Rejected", (Exception,), {}))
_stub("g1_bucket")
_stub("tail_padding", hold=lambda x: x, zeros_like=lambda x: x)
_stub("production_builder", padded=lambda *a, **k: None)
_stub("f6_inject", PHASE_ROWS=[])
_stub("input_pool", InputPool=object, checked_frame=lambda *a, **k: None)
_stub("population_samples", representative=lambda *a, **k: None)
_stub("sampler_state", rng_state=lambda: None, restore_rng=lambda *a: None,
      rng_digest=lambda *a: None, reader_state=lambda *a: None)
_stub("map_plan", stamp=lambda *a: None)
_stub("checked_plan", StepPlan=object)
_stub("preload_graphs", unwrap=lambda x: x)
_stub("deepmd")
_stub("deepmd.pt_expt")
_tr = _stub("deepmd.pt_expt.train")
_tr.training = _stub("deepmd.pt_expt.train.training", Trainer=type("Trainer", (), {}))
_stub("h1b_frameid", FrameIdSampler=type("FrameIdSampler", (), {}))
_stub("h1b_fast_guard", install=lambda: False)
path = sys.argv[1]
try:
    exec(compile(open(path).read(), path, "exec"), {"__name__": "__main__", "__file__": path})
except SystemExit as e:
    print("SYSTEM_EXIT", e.code)
    raise SystemExit(0)
print("NO_EXIT")
'''


def run_h1b_env(env_over):
    env = dict(os.environ)
    env["G2_CASE"] = "A08"
    for k in ("H1B_ADAM", "H1B_POOL", "H1B_CAP_PLAN", "H1B_P0", "H1B_P1",
              "STAGE1_ADAM", "STAGE1_POOL", "H1B_FAST_GUARD"):
        env.pop(k, None)
    env.update(env_over)
    return subprocess.run([sys.executable, "-c", _H1B_STUB_RUNNER, str(H1B)],
                          capture_output=True, text=True, env=env, timeout=60)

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


def derive(base_text):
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


def run_inject(derived, case):
    """Exec the generated F6/h1b inject block with a mocked import recorder."""
    m = re.search(r"# >>> v9 F6.*?# <<< v9 F6\n", derived, re.S)
    assert m, "inject block markers not found"
    block = m.group(0)
    recorded = []
    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *a, **kw):
        recorded.append(name)
        if name in ("f6_inject", "h1b_inject", "b1_inject", "h1b_frameid_a08", "x7_splitk", "autotune_seed_install"):
            return types.ModuleType(name)
        return real_import(name, *a, **kw)

    fake_builtins = types.ModuleType("builtins")
    import builtins as real_builtins
    for attr in dir(real_builtins):
        if not hasattr(fake_builtins, attr):
            setattr(fake_builtins, attr, getattr(real_builtins, attr))
    fake_builtins.__import__ = fake_import
    env = {"os": os, "sys": sys, "__builtins__": fake_builtins}
    old_env = dict(os.environ)
    old_argv = sys.argv
    with tempfile.TemporaryDirectory() as td:
        os.environ["DPA_TRAIN_F6"] = "1"
        os.environ["G2_CASE"] = case
        for k in [k for k in os.environ if k.startswith(("H1B_", "STAGE1_"))]:
            os.environ.pop(k, None)
        os.environ["H1B_FAST_GUARD"] = "0"
        os.environ.pop("DPA_B1_POOL", None)
        sys.argv = ["dp", str(Path(td) / "input.json"), str(Path(td) / "model.pt")]
        (Path(td) / "model.pt").write_bytes(b"x")
        cwd = os.getcwd()
        os.chdir(td)
        saved_frameid = sys.modules.get("h1b_frameid")
        try:
            exec(compile(block, "<inject>", "exec"), env)
        finally:
            if saved_frameid is None:
                sys.modules.pop("h1b_frameid", None)
            else:
                sys.modules["h1b_frameid"] = saved_frameid
            os.chdir(cwd)
            os.environ.clear()
            os.environ.update(old_env)
            sys.argv = old_argv
    return recorded


def run_inject_capture(derived, case, env_extra=None):
    """Exec generated F6/h1b inject block, returning (recorded, exit_code, stderr)."""
    m = re.search(r"# >>> v9 F6.*?# <<< v9 F6\n", derived, re.S)
    assert m, "inject block markers not found"
    block = m.group(0)
    recorded = []
    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *a, **kw):
        recorded.append(name)
        if name in ("f6_inject", "h1b_inject", "b1_inject", "h1b_frameid_a08", "x7_splitk", "autotune_seed_install"):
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
    stderr = ""
    stdout = ""
    with tempfile.TemporaryDirectory() as td:
        os.environ["DPA_TRAIN_F6"] = "1"
        os.environ["G2_CASE"] = case
        for k in [k for k in os.environ if k.startswith(("H1B_", "STAGE1_"))]:
            os.environ.pop(k, None)
        os.environ["H1B_FAST_GUARD"] = "0"
        os.environ.pop("DPA_B1_POOL", None)
        os.environ.update(env_extra or {})
        sys.argv = ["dp", str(Path(td) / "input.json"), str(Path(td) / "model.pt")]
        (Path(td) / "model.pt").write_bytes(b"x")
        cwd = os.getcwd()
        os.chdir(td)
        saved_frameid = sys.modules.get("h1b_frameid")
        out_buf, err_buf = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                exec(compile(block, "<inject>", "exec"), env)
        except SystemExit as exc:
            exit_code = exc.code
        finally:
            stdout, stderr = out_buf.getvalue(), err_buf.getvalue()
            if saved_frameid is None:
                sys.modules.pop("h1b_frameid", None)
            else:
                sys.modules["h1b_frameid"] = saved_frameid
            os.chdir(cwd)
            os.environ.clear()
            os.environ.update(old_env)
            sys.argv = old_argv
    return recorded, exit_code, stderr, stdout


def load_capacity_patch_module():
    mod = types.ModuleType("capacity_patch_under_test")
    mod.__file__ = str(CAP_PATCH)
    exec(compile(CAP_PATCH.read_text(), str(CAP_PATCH), "exec"), mod.__dict__)
    return mod

class TestV9cH1bInjection(unittest.TestCase):
    def test_a08_imports_h1b(self):
        derived = derive(MOCK_BASE)
        rec = run_inject(derived, "A08")
        self.assertIn("f6_inject", rec)
        self.assertIn("h1b_frameid_a08", rec)
        self.assertIn("h1b_inject", rec)
        self.assertNotIn("b1_inject", rec)
        self.assertNotIn("stage1_inject", rec)

    def test_a01_no_h1b_uses_b1(self):
        derived = derive(MOCK_BASE)
        rec = run_inject(derived, "A01")
        self.assertIn("f6_inject", rec)
        self.assertIn("b1_inject", rec)
        self.assertNotIn("h1b_inject", rec)

    def test_g06_no_h1b_uses_b1(self):
        derived = derive(MOCK_BASE)
        rec = run_inject(derived, "G06")
        self.assertIn("f6_inject", rec)
        self.assertIn("b1_inject", rec)
        self.assertNotIn("h1b_inject", rec)

    def test_wrapper_copies_h1b_payload(self):
        src = WRAPPER.read_text()
        self.assertIn("h1b_inject.py", src)
        self.assertIn("h1b_frameid.py", src)
        self.assertIn("h1b_frameid_a08.py", src)
        self.assertIn("capacity_patch.py", src)
        self.assertIn("b1_inject.py", src)
        self.assertIn("h1b_a01_ops.py", src)
        self.assertNotIn("stage1_inject", src)

    def test_wrapper_module_check_includes_h1b(self):
        src = WRAPPER.read_text()
        m = re.search(r"for _m in (.*?); do", src, re.S)
        self.assertIsNotNone(m)
        checked = m.group(1)
        self.assertIn("h1b_inject", checked)
        self.assertIn("h1b_frameid", checked)
        self.assertIn("capacity_patch", checked)
        for overlay_mod in ("tail_padding", "input_pool", "sampler_state",
                            "map_plan", "checked_plan"):
            self.assertIn(overlay_mod, checked)
        self.assertNotIn("stage1_inject", checked)

    def test_wrapper_a08_rejects_inherited_cap_plan_0(self):
        derived = derive(MOCK_BASE)
        rec, code, stderr, stdout = run_inject_capture(derived, "A08",
                                                       {"H1B_CAP_PLAN": "0"})
        self.assertEqual(code, 2)
        self.assertIn("H1B_CAP_PLAN=1", stderr)
        self.assertIn("128-granularity", stderr)
        self.assertIn("f6_inject", rec)
        self.assertNotIn("h1b_inject", rec)

    def test_run_inject_is_hermetic_to_ambient_h1b_env(self):
        derived = derive(MOCK_BASE)
        old = dict(os.environ)
        try:
            os.environ["H1B_CAP_PLAN"] = "0"
            os.environ["H1B_POOL"] = "bogus"
            os.environ["STAGE1_ADAM"] = "bogus"
            rec = run_inject(derived, "A08")
            self.assertIn("h1b_inject", rec)
        finally:
            os.environ.clear()
            os.environ.update(old)


class TestV9cH1bEnvValidation(unittest.TestCase):
    """H1B_ADAM / H1B_POOL unknown values must fail-closed with SystemExit(2)."""

    def test_bad_adam_mode_exits_2(self):
        r = run_h1b_env({"H1B_ADAM": "bogus"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("SYSTEM_EXIT 2", r.stdout)
        self.assertIn("H1B_ADAM must be", r.stderr)

    def test_bad_pool_exits_2(self):
        r = run_h1b_env({"H1B_POOL": "2"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("SYSTEM_EXIT 2", r.stdout)
        self.assertIn("H1B_POOL must be", r.stderr)

    def test_default_env_loads(self):
        r = run_h1b_env({})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("H1B_INJECT_LOADED", r.stdout)
        self.assertNotIn("SYSTEM_EXIT", r.stdout)

    def test_native_pool0_loads(self):
        r = run_h1b_env({"H1B_ADAM": "native", "H1B_POOL": "0"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("H1B_INJECT_LOADED", r.stdout)
        self.assertNotIn("SYSTEM_EXIT", r.stdout)

    def test_bad_cap_plan_exits_2(self):
        r = run_h1b_env({"H1B_CAP_PLAN": "2"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("SYSTEM_EXIT 2", r.stdout)
        self.assertIn("H1B_CAP_PLAN must be", r.stderr)

    def test_cap_plan_non_a08_exits_2(self):
        r = run_h1b_env({"G2_CASE": "A01", "H1B_CAP_PLAN": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("SYSTEM_EXIT 2", r.stdout)
        self.assertIn("H1B_CAP_PLAN=1 is A08-only", r.stderr)

    def test_bad_p0_p1_exits_2(self):
        for env in ({"H1B_P0": "2"}, {"H1B_P1": "x"}):
            with self.subTest(env=env):
                r = run_h1b_env(env)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("SYSTEM_EXIT 2", r.stdout)
                self.assertIn("H1B_P0/H1B_P1 must be 0|1", r.stderr)

    def test_stage1_env_fallbacks_removed(self):
        r = run_h1b_env({"STAGE1_ADAM": "bogus", "STAGE1_POOL": "2"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("H1B_INJECT_LOADED", r.stdout)
        self.assertNotIn("SYSTEM_EXIT", r.stdout)


class TestV9cCapacityPatch(unittest.TestCase):
    def test_plan_driven_caps_and_boundaries(self):
        mod = load_capacity_patch_module()
        old_case = os.environ.get("G2_CASE")
        old_caps = mod._CAP_BY_N
        try:
            os.environ["G2_CASE"] = "A08"
            plan, caps, plan_sha = mod._load_plan()
            expected = {1: 128, 2: 128, 3: 256, 4: 256, 5: 384,
                        6: 384, 7: 512, 8: 512, 12: 768}
            self.assertEqual(caps, expected)
            self.assertEqual(plan["case"], "A08")
            import hashlib
            self.assertEqual(plan_sha, hashlib.sha256(PLAN.read_bytes()).hexdigest())
            # capacity_for: e <= cap passes with plan cap; e > cap / e < 1 -> None
            mod._CAP_BY_N = caps
            for n, cap in expected.items():
                self.assertEqual(mod.capacity_for(n, cap), cap)
                self.assertEqual(mod.capacity_for(n, 1), cap)
                self.assertIsNone(mod.capacity_for(n, cap + 1))
                self.assertIsNone(mod.capacity_for(n, 0))
            self.assertIsNone(mod.capacity_for(99, 1))
            # patch is A08-only.
            os.environ["G2_CASE"] = "A01"
            with self.assertRaisesRegex(RuntimeError, "A08-only"):
                mod._load_plan()
        finally:
            if old_case is None:
                os.environ.pop("G2_CASE", None)
            else:
                os.environ["G2_CASE"] = old_case
            mod._CAP_BY_N = old_caps
        src = H1B.read_text()
        self.assertIn("if cap is None or int(e) > cap:", src)
        self.assertIn("h1b cap plan violation", src)

    def _with_temp_plan(self, plan_obj):
        td = tempfile.TemporaryDirectory()
        root = Path(td.name)
        (root / "A08-bucket-plan.json").write_text(json.dumps(plan_obj), encoding="utf-8")
        mod = load_capacity_patch_module()
        old_r = mod.R
        mod.R = root
        return td, mod, old_r

    def test_capacity_patch_invalid_plan_caps_fail_closed(self):
        cases = [
            ({"buckets": [{"selected": True, "n": 4, "e_capacity": 130}]},
             "invalid cap"),
            ({"buckets": [{"selected": True, "n": 4, "e_capacity": 256},
                          {"selected": True, "n": 4, "e_capacity": 384}]},
             "ambiguous caps"),
            ({"buckets": [{"selected": False, "n": 4, "e_capacity": 256}]},
             "empty capacity map"),
        ]
        old_case = os.environ.get("G2_CASE")
        try:
            os.environ["G2_CASE"] = "A08"
            for plan_obj, err in cases:
                with self.subTest(err=err):
                    td, mod, old_r = self._with_temp_plan(plan_obj)
                    try:
                        with self.assertRaisesRegex(RuntimeError, err):
                            mod._load_plan()
                    finally:
                        mod.R = old_r
                        td.cleanup()
        finally:
            if old_case is None:
                os.environ.pop("G2_CASE", None)
            else:
                os.environ["G2_CASE"] = old_case

    def _fake_official_sources(self, root):
        pb_src = ("def _build(item, n, e):\n"
                  "    assert (n,(e+1023)//1024*1024)==(item['n'],item['e_capacity'])\n"
                  "    return (n, e)\n")
        pr_src = ("class Controller:\n"
                  "    def step(self, args):\n"
                  "        shape=(args[0].numel(),(args[3].shape[1]+1023)//1024*1024)\n"
                  "        return shape\n")
        pb_path = root / "production_builder.py"
        pr_path = root / "production_runtime.py"
        pb_path.write_text(pb_src, encoding="utf-8")
        pr_path.write_text(pr_src, encoding="utf-8")
        pb_mod = types.ModuleType("production_builder")
        pb_mod.__file__ = str(pb_path)
        pr_mod = types.ModuleType("production_runtime")
        pr_mod.__file__ = str(pr_path)
        pr_mod.__dict__["Controller"] = type("Controller", (), {})
        return pb_path, pr_path, pb_mod, pr_mod, pb_src, pr_src

    def test_capacity_patch_init_sha_mismatch_and_anchor_drift_fail_closed(self):
        plan_obj = {"buckets": [{"selected": True, "n": 4, "e_capacity": 256}]}
        old_case = os.environ.get("G2_CASE")
        os.environ["G2_CASE"] = "A08"
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "A08-bucket-plan.json").write_text(json.dumps(plan_obj), encoding="utf-8")
                pb_path, pr_path, pb_mod, pr_mod, pb_src, pr_src = self._fake_official_sources(root)
                mod = load_capacity_patch_module()
                real_sha = {k: v for k, v in mod.OFFICIAL_SHA.items()}
                mod._CAP_BY_N = None
                mod._PATCH_RECEIPT = {}
                mod.R = root
                mod.OFFICIAL_SHA.clear()
                mod.OFFICIAL_SHA.update({"production_builder.py": "0" * 64,
                                         "production_runtime.py": "0" * 64})
                saved_pb = sys.modules.get("production_builder")
                saved_pr = sys.modules.get("production_runtime")
                sys.modules["production_builder"] = pb_mod
                sys.modules["production_runtime"] = pr_mod
                try:
                    with self.assertRaisesRegex(RuntimeError, "official SHA mismatch"):
                        mod.init()
                    # anchor drift: SHA pins match fakes but anchors are absent/present wrong
                    mod._CAP_BY_N = None
                    mod._PATCH_RECEIPT = {}
                    mod.OFFICIAL_SHA.update({
                        "production_builder.py": hashlib.sha256(pb_src.encode()).hexdigest(),
                        "production_runtime.py": hashlib.sha256(pr_src.encode()).hexdigest(),
                    })
                    # corrupt production_builder anchor in the fake module source file
                    pb_path.write_text(pb_src.replace("assert (n,(e+1023)", "assert (n, (e+1023)"), encoding="utf-8")
                    mod.OFFICIAL_SHA["production_builder.py"] = hashlib.sha256(pb_path.read_bytes()).hexdigest()
                    with self.assertRaisesRegex(RuntimeError, "production_builder anchor drift"):
                        mod.init()
                finally:
                    mod.OFFICIAL_SHA.clear()
                    mod.OFFICIAL_SHA.update(real_sha)
                    mod.R = CAP_PATCH.parent
                    mod._CAP_BY_N = None
                    mod._PATCH_RECEIPT = {}
                    if saved_pb is None:
                        sys.modules.pop("production_builder", None)
                    else:
                        sys.modules["production_builder"] = saved_pb
                    if saved_pr is None:
                        sys.modules.pop("production_runtime", None)
                    else:
                        sys.modules["production_runtime"] = saved_pr
        finally:
            if old_case is None:
                os.environ.pop("G2_CASE", None)
            else:
                os.environ["G2_CASE"] = old_case

    def test_capacity_patch_init_runtime_anchor_drift_fail_closed(self):
        plan_obj = {"buckets": [{"selected": True, "n": 4, "e_capacity": 256}]}
        old_case = os.environ.get("G2_CASE")
        os.environ["G2_CASE"] = "A08"
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "A08-bucket-plan.json").write_text(json.dumps(plan_obj), encoding="utf-8")
                pb_path, pr_path, pb_mod, pr_mod, pb_src, pr_src = self._fake_official_sources(root)
                pr_src_bad = pr_src.replace("(args[3].shape[1]+1023)", "(args[3].shape[1] + 1023)")
                pr_path.write_text(pr_src_bad, encoding="utf-8")
                mod = load_capacity_patch_module()
                real_sha = dict(mod.OFFICIAL_SHA)
                mod._CAP_BY_N = None
                mod._PATCH_RECEIPT = {}
                mod.R = root
                mod.OFFICIAL_SHA.clear()
                mod.OFFICIAL_SHA.update({
                    "production_builder.py": hashlib.sha256(pb_src.encode()).hexdigest(),
                    "production_runtime.py": hashlib.sha256(pr_src_bad.encode()).hexdigest(),
                })
                saved_pb = sys.modules.get("production_builder")
                saved_pr = sys.modules.get("production_runtime")
                sys.modules["production_builder"] = pb_mod
                sys.modules["production_runtime"] = pr_mod
                try:
                    with self.assertRaisesRegex(RuntimeError, "production_runtime anchor drift"):
                        mod.init()
                finally:
                    mod.OFFICIAL_SHA.clear()
                    mod.OFFICIAL_SHA.update(real_sha)
                    mod.R = CAP_PATCH.parent
                    mod._CAP_BY_N = None
                    mod._PATCH_RECEIPT = {}
                    if saved_pb is None:
                        sys.modules.pop("production_builder", None)
                    else:
                        sys.modules["production_builder"] = saved_pb
                    if saved_pr is None:
                        sys.modules.pop("production_runtime", None)
                    else:
                        sys.modules["production_runtime"] = saved_pr
        finally:
            if old_case is None:
                os.environ.pop("G2_CASE", None)
            else:
                os.environ["G2_CASE"] = old_case

    def test_capacity_patch_init_before_after_mutation_fail_closed(self):
        plan_obj = {"buckets": [{"selected": True, "n": 4, "e_capacity": 256}]}
        old_case = os.environ.get("G2_CASE")
        os.environ["G2_CASE"] = "A08"
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "A08-bucket-plan.json").write_text(json.dumps(plan_obj), encoding="utf-8")
                pb_path, pr_path, pb_mod, pr_mod, pb_src, pr_src = self._fake_official_sources(root)
                mod = load_capacity_patch_module()
                real_sha = dict(mod.OFFICIAL_SHA)
                mod._CAP_BY_N = None
                mod._PATCH_RECEIPT = {}
                mod.R = root
                mod.OFFICIAL_SHA.clear()
                mod.OFFICIAL_SHA.update({
                    "production_builder.py": hashlib.sha256(pb_src.encode()).hexdigest(),
                    "production_runtime.py": hashlib.sha256(pr_src.encode()).hexdigest(),
                })
                saved_pb = sys.modules.get("production_builder")
                saved_pr = sys.modules.get("production_runtime")
                sys.modules["production_builder"] = pb_mod
                sys.modules["production_runtime"] = pr_mod
                orig_read = Path.read_bytes
                pb_reads = {"n": 0}

                def read_bytes(path):
                    data = orig_read(path)
                    if path == pb_path.resolve():
                        pb_reads["n"] += 1
                        if pb_reads["n"] >= 2:
                            return data + b"# mutated\n"
                    return data

                try:
                    with mock.patch.object(Path, "read_bytes", read_bytes):
                        with self.assertRaisesRegex(RuntimeError, "official file mutated"):
                            mod.init()
                finally:
                    mod.OFFICIAL_SHA.clear()
                    mod.OFFICIAL_SHA.update(real_sha)
                    mod.R = CAP_PATCH.parent
                    mod._CAP_BY_N = None
                    mod._PATCH_RECEIPT = {}
                    if saved_pb is None:
                        sys.modules.pop("production_builder", None)
                    else:
                        sys.modules["production_builder"] = saved_pb
                    if saved_pr is None:
                        sys.modules.pop("production_runtime", None)
                    else:
                        sys.modules["production_runtime"] = saved_pr
        finally:
            if old_case is None:
                os.environ.pop("G2_CASE", None)
            else:
                os.environ["G2_CASE"] = old_case


    def test_capacity_patch_exec_build_and_controller_step(self):
        plan_obj = {"buckets": [{"selected": True, "n": 4, "e_capacity": 256}]}
        old_case = os.environ.get("G2_CASE")
        os.environ["G2_CASE"] = "A08"
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "A08-bucket-plan.json").write_text(json.dumps(plan_obj), encoding="utf-8")
                pb_path, pr_path, pb_mod, pr_mod, pb_src, pr_src = self._fake_official_sources(root)
                mod = load_capacity_patch_module()
                real_sha = dict(mod.OFFICIAL_SHA)
                mod._CAP_BY_N = None
                mod._PATCH_RECEIPT = {}
                mod.R = root
                mod.OFFICIAL_SHA.clear()
                mod.OFFICIAL_SHA.update({
                    "production_builder.py": hashlib.sha256(pb_src.encode()).hexdigest(),
                    "production_runtime.py": hashlib.sha256(pr_src.encode()).hexdigest(),
                })
                saved_pb = sys.modules.get("production_builder")
                saved_pr = sys.modules.get("production_runtime")
                sys.modules["production_builder"] = pb_mod
                sys.modules["production_runtime"] = pr_mod
                try:
                    receipt = mod.init()
                    self.assertEqual(receipt["caps"]["4"], 256)
                    self.assertEqual(pb_mod._build({"n": 4, "e_capacity": 256}, 4, 256),
                                     (4, 256))
                    with self.assertRaisesRegex(RuntimeError, "capacity plan"):
                        pb_mod._build({"n": 4, "e_capacity": 256}, 4, 257)

                    class _Numel:
                        def numel(self):
                            return 4

                    class _Edge:
                        def __init__(self, e):
                            self.shape = (2, e)

                    class _Args:
                        def __init__(self, e):
                            self._vals = (_Numel(), None, None, _Edge(e))

                        def __getitem__(self, i):
                            return self._vals[i]

                    controller = pr_mod.Controller()
                    self.assertEqual(controller.step(_Args(256)), (4, 256))
                    with self.assertRaisesRegex(RuntimeError, "capacity plan violation"):
                        controller.step(_Args(257))
                finally:
                    mod.OFFICIAL_SHA.clear()
                    mod.OFFICIAL_SHA.update(real_sha)
                    mod.R = CAP_PATCH.parent
                    mod._CAP_BY_N = None
                    mod._PATCH_RECEIPT = {}
                    if saved_pb is None:
                        sys.modules.pop("production_builder", None)
                    else:
                        sys.modules["production_builder"] = saved_pb
                    if saved_pr is None:
                        sys.modules.pop("production_runtime", None)
                    else:
                        sys.modules["production_runtime"] = saved_pr
        finally:
            if old_case is None:
                os.environ.pop("G2_CASE", None)
            else:
                os.environ["G2_CASE"] = old_case


class TestAdditionalH1bAndB1EnvValidation(unittest.TestCase):
    def test_disp_rng_keep_invalid_exits_2(self):
        for bad in ("2", "yes"):
            r = run_h1b_env({"DPA_DISP_RNG_KEEP": bad})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("SYSTEM_EXIT 2", r.stdout)
            self.assertIn("DPA_DISP_RNG_KEEP must be 0 or 1", r.stderr)

    def test_fast_guard_invalid_exits_2_in_h1b_header(self):
        # Stub runner pins h1b_fast_guard module stub but env header validates H1B_FAST_GUARD first.
        r = run_h1b_env({"H1B_FAST_GUARD": "2"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("SYSTEM_EXIT 2", r.stdout)
        self.assertIn("H1B_FAST_GUARD must be 0 or 1", r.stderr)

    def _run_b1_env(self, env_over):
        code = r"""
import sys, types
def _stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m
_stub("numpy")
_stub("torch")
for name in ("production_runtime", "g1_bucket", "tail_padding", "production_builder",
             "f6_inject", "input_pool", "population_samples", "sampler_state",
             "map_plan", "preload_graphs", "h1b_frameid", "h1b_a01_ops"):
    _stub(name)
m = _stub("production_builder", padded=lambda *a, **k: None)
_stub("input_pool", InputPool=object, checked_frame=lambda *a, **k: None)
_stub("population_samples", representative=lambda *a, **k: None)
_stub("sampler_state", rng_state=lambda: None, restore_rng=lambda *a: None,
      rng_digest=lambda *a: None, reader_state=lambda *a: None)
_stub("map_plan", stamp=lambda *a: None)
_stub("preload_graphs", unwrap=lambda x: x)
_stub("h1b_frameid", FrameIdSampler=object)
_tr_pkg = _stub("deepmd")
_stub("deepmd.pt_expt")
_tr = _stub("deepmd.pt_expt.train")
_tr.training = _stub("deepmd.pt_expt.train.training")
path = sys.argv[1]
try:
    exec(compile(open(path).read(), path, "exec"), {"__name__": "b1_env_test", "__file__": path})
except SystemExit as e:
    print("SYSTEM_EXIT", e.code)
    raise SystemExit(0)
print("B1_NO_EXIT")
"""
        env = dict(os.environ)
        env["G2_CASE"] = "A01"
        for k in ("B1_ADAM", "H1B_POOL", "STAGE1_POOL", "DPA_DISP_RNG_KEEP", "H1B_CTRL_ASYNC", "H1B_CAP_PLAN"):
            env.pop(k, None)
        env.update(env_over)
        return subprocess.run([sys.executable, "-B", "-c", code, str(F6 / "b1_inject.py")],
                              capture_output=True, text=True, env=env, timeout=60)

    def test_b1_non_a01_g06_case_refused(self):
        r = self._run_b1_env({"G2_CASE": "A08"})
        self.assertIn("SYSTEM_EXIT 2", r.stdout, r.stderr)
        self.assertIn("A01/G06-only", r.stderr)

    def test_b1_adam_pool_disp_cap_invalid_refused(self):
        cases = [
            ({"B1_ADAM": "bogus"}, "B1_ADAM must be"),
            ({"H1B_POOL": "2"}, "H1B_POOL must be"),
            ({"DPA_DISP_RNG_KEEP": "2"}, "DPA_DISP_RNG_KEEP must be"),
            ({"H1B_CTRL_ASYNC": "2"}, "H1B_CTRL_ASYNC must be"),
            ({"H1B_CAP_PLAN": "1"}, "H1B_CAP_PLAN is A08-only"),
            ({"H1B_CAP_PLAN": "x"}, "H1B_CAP_PLAN must be"),
        ]
        for env_over, msg in cases:
            with self.subTest(env=env_over):
                r = self._run_b1_env(env_over)
                self.assertIn("SYSTEM_EXIT 2", r.stdout, r.stderr)
                self.assertIn(msg, r.stderr)


if __name__ == "__main__":
    unittest.main()
