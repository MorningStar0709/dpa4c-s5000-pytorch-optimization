"""Shell-level CPU tests for train/run_train.sh and train/opt/run_train_opt.sh.

Tests only real code shipped in this repository:
  - precision redline guards and switch validation extracted verbatim from the
    scripts and run under bash with controlled environment variables;
  - full wrapper execution for missing / wrong-SHA official base script refusals;
  - run_train.sh argument/usage checks and precision redlines before delegation;
  - run_train.sh delegation routing against an isolated temporary bundle layout
    whose opt wrapper is a minimal routing-echo script written by this test.

No GPU, torch, deepmd, or official base script is required, and no official base
script bytes are ever fabricated (SHA pin tests use random wrong-SHA fixtures).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPT_SH = ROOT / "train" / "opt" / "run_train_opt.sh"
RUN_TRAIN_SH = ROOT / "train" / "run_train.sh"


def run_bash(args, env_extra=None, timeout=30):
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(("DPA_", "H1B_", "TF32_", "TORCH_ALLOW_TF32", "NVIDIA_TF32", "DP_ACT_INFER")):
            env.pop(k, None)
    env.update(env_extra or {})
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    return subprocess.run(args, env=env, capture_output=True, text=True, timeout=timeout)


def validation_block() -> str:
    src = OPT_SH.read_text(encoding="utf-8")
    return src[src.index("# --- Precision redline guard"):src.index("# --- F6 payload setup")]


def derived_env_block() -> str:
    src = OPT_SH.read_text(encoding="utf-8")
    start = src.index("# --- v9 F6 production env")
    end = src.index("\n'''\n", start)
    return src[start:end]


def run_validation(extra_env):
    return run_bash(
        ["bash", "-euo", "pipefail", "-c", validation_block()],
        env_extra={"DPA_TRAIN_F6": "1", **extra_env},
    )


def run_env_block(task: str, extra_env: dict | None = None, numb_steps: int = 12000):
    with tempfile.TemporaryDirectory() as td:
        rec = Path(td) / "recipe.json"
        rec.write_text(json.dumps({"training": {"numb_steps": numb_steps}}), encoding="utf-8")
        script = (
            f"TASK={task}\nOUT_DIR={json.dumps(td)}\nRECIPE={json.dumps(str(rec))}\n"
            + derived_env_block()
        )
        return run_bash(["bash", "-euo", "pipefail", "-c", script], env_extra=extra_env)


class OptWrapperBasePinTests(unittest.TestCase):
    def test_official_base_script_absent_in_repo_and_gitignored(self):
        self.assertFalse((ROOT / "train" / "opt" / "run_train_base.sh").exists())
        gi = ROOT / ".gitignore"
        if gi.is_file():
            self.assertIn("/train/opt/run_train_base.sh", gi.read_text(encoding="utf-8").splitlines())

    def test_missing_base_script_exits_2(self):
        proc = run_bash(
            ["bash", str(OPT_SH), "--task", "A01"],
            env_extra={"DPA_TRAIN_BASE_SCRIPT": "/nonexistent/official-base.sh"},
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("official base script not found", proc.stderr)

    def test_wrong_sha_base_script_exits_2(self):
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "run_train_base.sh"
            fake.write_text("#!/usr/bin/env bash\necho fake\n", encoding="utf-8")
            proc = run_bash(
                ["bash", str(OPT_SH), "--task", "A01"],
                env_extra={"DPA_TRAIN_BASE_SCRIPT": str(fake)},
            )
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertIn("base script SHA drift", proc.stderr)
            self.assertIn("0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c", proc.stderr)


class SwitchValidationBlockTests(unittest.TestCase):
    def test_tf32_and_double_cast_overrides_exit_3(self):
        for var in ("TORCH_ALLOW_TF32_MUBLAS_OVERRIDE", "TF32_OVERRIDE_ENABLE", "NVIDIA_TF32_OVERRIDE", "TORCH_USE_MUSA_DOUBLE_CAST"):
            with self.subTest(var=var):
                r = run_validation({var: "1"})
                self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
                self.assertIn("precision-lock override", r.stderr)
                r0 = run_validation({var: "0"})
                self.assertEqual(r0.returncode, 0, r0.stdout + r0.stderr)

    def test_activation_checkpoint_redline_exit_3(self):
        r = run_validation({"DP_ACT_INFER": "1"})
        self.assertEqual(r.returncode, 3)
        self.assertIn("DP_ACT_INFER", r.stderr)
        self.assertEqual(run_validation({"DP_ACT_INFER": "0"}).returncode, 0)

    def test_dpa_train_f6_validation(self):
        for bad in ("2", "abc", " "):
            r = run_validation({"DPA_TRAIN_F6": bad})
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("DPA_TRAIN_F6 must be 0 or 1", r.stderr)
        with tempfile.TemporaryDirectory() as td:
            stub_base = Path(td) / "base.sh"
            stub_base.write_text(
                '#!/usr/bin/env bash\necho "BASE_EXECUTED F6=$DPA_TRAIN_F6 DELEGATED=$DPA_OPT_DELEGATED"\n',
                encoding="utf-8",
            )
            stub_base.chmod(0o755)
            r0 = run_validation({"DPA_TRAIN_F6": "0", "BASE_SCRIPT": str(stub_base)})
            self.assertEqual(r0.returncode, 0, r0.stdout + r0.stderr)
            self.assertIn("BASE_EXECUTED F6=0 DELEGATED=1", r0.stdout)

    def test_unverified_composition_switches_refused_exit_3(self):
        for sw in ("DPA_TRAIN_SYNC_ELIM", "DPA_TRAIN_FIXED_BUILD"):
            r = run_validation({sw: "1"})
            self.assertEqual(r.returncode, 3)
            self.assertIn("unverified", r.stderr)
            self.assertEqual(run_validation({sw: "0"}).returncode, 0)
            # BL1: checked BEFORE the DPA_TRAIN_F6 branch, so even DPA_TRAIN_F6=0 refuses with exit 3.
            r_off = run_validation({"DPA_TRAIN_F6": "0", sw: "1", "BASE_SCRIPT": "/bin/true"})
            self.assertEqual(r_off.returncode, 3, r_off.stdout + r_off.stderr)
            self.assertIn("unverified", r_off.stderr)

    def test_fast_guard_gate_defaults_and_invalid(self):
        r = run_validation({})
        self.assertEqual(r.returncode, 0, r.stderr)
        proc = run_bash(
            ["bash", "-euo", "pipefail", "-c", validation_block() + '\necho "FG=$H1B_FAST_GUARD"\n'],
            env_extra={"DPA_TRAIN_F6": "1"},
        )
        self.assertIn("FG=1", proc.stdout)
        for bad in ("2", "yes", " "):
            r2 = run_validation({"H1B_FAST_GUARD": bad})
            self.assertEqual(r2.returncode, 2, r2.stderr)
            self.assertIn("H1B_FAST_GUARD must be 0 or 1", r2.stderr)
        self.assertEqual(run_validation({"H1B_FAST_GUARD": "0"}).returncode, 0)


class DerivedEnvBlockTests(unittest.TestCase):
    def test_loss_fusion_defaults_and_validation(self):
        for task in ("A01", "A08", "G06"):
            r = run_env_block(task)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn(f"loss fusion=1 (TASK={task})", r.stderr)
        r0 = run_env_block("A01", {"DPA_LOSS_FUSION": "0"})
        self.assertEqual(r0.returncode, 0)
        self.assertIn("loss fusion=0 (TASK=A01)", r0.stderr)
        rbad = run_env_block("A01", {"DPA_LOSS_FUSION": "yes"})
        self.assertEqual(rbad.returncode, 2)
        self.assertIn("DPA_LOSS_FUSION must be 0 or 1", rbad.stderr)

    def test_inductor_tiling_task_defaults_and_overrides(self):
        for task, expected in (("A01", "1"), ("G06", "1"), ("A08", "0")):
            r = run_env_block(task)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn(f"Inductor tiling {expected} (TASK={task}", r.stderr)
        r_tasks = run_env_block("A08", {"DPA_INDUCTOR_TILING_TASKS": "A08"})
        self.assertIn("Inductor tiling 1 (TASK=A08", r_tasks.stderr)
        # BM1/DL1 truth: ${DPA_INDUCTOR_TILING_TASKS:-A01,G06} turns empty string back into A01,G06,
        # so empty string does NOT disable tasks in auto mode; DPA_INDUCTOR_TILING=0 is the real off switch.
        r_empty = run_env_block("A01", {"DPA_INDUCTOR_TILING_TASKS": ""})
        self.assertEqual(r_empty.returncode, 0, r_empty.stderr)
        self.assertIn("Inductor tiling 1 (TASK=A01 tasks=A01,G06", r_empty.stderr)
        r_empty_a08 = run_env_block("A08", {"DPA_INDUCTOR_TILING_TASKS": ""})
        self.assertIn("Inductor tiling 0 (TASK=A08 tasks=A01,G06", r_empty_a08.stderr)
        r_override = run_env_block("A01", {"DPA_INDUCTOR_TILING": "0"})
        self.assertIn("Inductor tiling 0 (TASK=A01", r_override.stderr)
        r_bad = run_env_block("A01", {"DPA_INDUCTOR_TILING": "sometimes"})
        self.assertEqual(r_bad.returncode, 2)
        self.assertIn("DPA_INDUCTOR_TILING must be auto|0|1", r_bad.stderr)


class RunTrainEntryTests(unittest.TestCase):
    def test_official_files_gitignored_and_absent(self):
        self.assertFalse((ROOT / "infer" / "md.sh").exists())
        gi = ROOT / ".gitignore"
        if gi.is_file():
            self.assertIn("/infer/md.sh", gi.read_text(encoding="utf-8").splitlines())

    def test_usage_and_unknown_argument_exit_2(self):
        r = run_bash(["bash", str(RUN_TRAIN_SH)])
        self.assertEqual(r.returncode, 2)
        self.assertIn("Usage:", r.stderr)
        r2 = run_bash(["bash", str(RUN_TRAIN_SH), "--bogus"])
        self.assertEqual(r2.returncode, 2)
        self.assertIn("Unknown argument", r2.stderr)

    def test_precision_redline_runs_before_delegation_and_cannot_be_bypassed(self):
        recipe = str(ROOT / "train" / "recipes" / "A01.json")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "must-not-exist-out"
            for extra in ({"TORCH_ALLOW_TF32_MUBLAS_OVERRIDE": "1"}, {"DP_ACT_INFER": "1"}):
                env = {**extra, "DPA_OPT_DELEGATED": "1"}
                r = run_bash(
                    ["bash", str(RUN_TRAIN_SH), "--task", "A01", "--recipe", recipe, "--data", td, "--output", str(out)],
                    env_extra=env,
                )
                self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
                self.assertIn("refused", r.stderr)
                self.assertFalse(out.exists(), "refusal must happen before mkdir/output writes")

    def test_bundle_delegation_routing_and_explicit_env_wins(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "train"
            (tdir / "opt").mkdir(parents=True)
            shutil.copy2(RUN_TRAIN_SH, tdir / "run_train.sh")
            shutil.copy2(ROOT / "train" / "opt" / "run_train_opt.sh", tdir / "opt" / "run_train_opt.sh")
            # Replace wrapper ONLY in the temporary bundle with a routing marker script.
            (tdir / "opt" / "run_train_opt.sh").write_text(
                '#!/usr/bin/env bash\necho "ROUTED F6=${DPA_TRAIN_F6-UNSET} DEL=${DPA_OPT_DELEGATED-UNSET} DIR=$DPA_OPT_TRAIN_DIR"\nexit 0\n',
                encoding="utf-8",
            )
            other = root / "other-opt"
            other.mkdir()
            (other / "run_train_opt.sh").write_text(
                '#!/usr/bin/env bash\necho "OTHER_ROUTED DIR=$DPA_OPT_TRAIN_DIR"\nexit 0\n',
                encoding="utf-8",
            )
            base_args = ["bash", str(tdir / "run_train.sh"), "--task", "A01", "--recipe", "r.json", "--data", td, "--output", str(root / "out")]

            r_def = run_bash(base_args)
            self.assertEqual(r_def.returncode, 0, r_def.stderr)
            self.assertIn("ROUTED F6=1 DEL=1", r_def.stdout)
            self.assertIn(f"DIR={tdir / 'opt'}", r_def.stdout)

            r_zero = run_bash(base_args, env_extra={"DPA_TRAIN_F6": "0"})
            self.assertIn("ROUTED F6=0 DEL=1", r_zero.stdout)

            r_dir = run_bash(base_args, env_extra={"DPA_OPT_TRAIN_DIR": str(other)})
            self.assertIn("OTHER_ROUTED", r_dir.stdout)
            self.assertIn(f"DIR={other}", r_dir.stdout)

            # Pre-set DPA_OPT_DELEGATED=1 skips wrapper and reaches base logic,
            # which then fails closed on missing pretrained-dev.pt (exit 2).
            r_deleg = run_bash(base_args, env_extra={"DPA_OPT_DELEGATED": "1"})
            self.assertEqual(r_deleg.returncode, 2, r_deleg.stdout + r_deleg.stderr)
            self.assertIn("skipping opt wrapper delegation", r_deleg.stderr)
            self.assertIn("pretrained model not found", r_deleg.stderr)


class PredictScriptContractTests(unittest.TestCase):
    PREDICT = ROOT / "infer" / "predict.sh"

    def test_predict_sh_usage_and_unknown_args_exit_2_before_python(self):
        r = run_bash(["bash", str(self.PREDICT)])
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("Usage: predict.sh --serve --model", r.stderr)

        r2 = run_bash(["bash", str(self.PREDICT), "--serve"])
        self.assertEqual(r2.returncode, 2)
        self.assertIn("Usage: predict.sh --serve --model", r2.stderr)

        r3 = run_bash(["bash", str(self.PREDICT), "--bogus"])
        self.assertEqual(r3.returncode, 2)
        self.assertIn("Unknown argument", r3.stderr)

    def test_predict_sh_default_switch_and_inline_telemetry_fallback(self):
        src = self.PREDICT.read_text(encoding="utf-8")
        self.assertIn('export DP_TRITON_INFER="${DP_TRITON_INFER:-0}"', src)
        self.assertIn("from tools.dpa.infer_opt import collect_predict_telemetry", src)
        self.assertIn("except Exception:", src)
        self.assertIn('"DP_TRITON_INFER": os.environ.get("DP_TRITON_INFER")', src)
        self.assertIn('os.dup2(2, 1)', src)  # protocol stdout isolated from noise


if __name__ == "__main__":
    unittest.main()
