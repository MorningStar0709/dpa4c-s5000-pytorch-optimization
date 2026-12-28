"""Unit tests for scripts/check_image_redlines.py (positive and negative fixtures)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_image_redlines.py"
DOCKERFILE = ROOT / "image" / "Dockerfile"

spec = importlib.util.spec_from_file_location("check_image_redlines_under_test", SCRIPT)
cir = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cir)

BASE = cir.BASELINE_IMAGE


def run_cli(dockerfile: Path, context: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), str(dockerfile), "--context", str(context)],
        capture_output=True,
        text=True,
        timeout=30,
    )


class ImageRedlineTests(unittest.TestCase):
    def test_repo_dockerfile_passes_cli_and_library(self):
        proc = run_cli(DOCKERFILE, ROOT)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("IMAGE REDLINE PASS", proc.stdout)
        self.assertEqual(cir.check_dockerfile(DOCKERFILE, ROOT), [])

        # Acceptance argv form without --context also passes from repo root.
        proc2 = subprocess.run(
            [sys.executable, "-B", "scripts/check_image_redlines.py", "image/Dockerfile"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stdout + proc2.stderr)

    def _make_context(self, tmp: Path, body: str, extra_files: dict[str, str] | None = None) -> tuple[Path, Path]:
        ctx = tmp / "ctx"
        (ctx / "train" / "opt").mkdir(parents=True, exist_ok=True)
        (ctx / "train" / "run_train.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        (ctx / "train" / "opt" / "run_train_opt.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        for rel, content in (extra_files or {}).items():
            p = ctx / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        df = tmp / "Dockerfile"
        df.write_text(body, encoding="utf-8")
        return df, ctx

    def test_clean_minimal_fixture_passes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            df, ctx = self._make_context(
                tmp, f"FROM {BASE}\nCOPY train/run_train.sh /opt/dpa-opt/train/run_train.sh\n"
            )
            proc = run_cli(df, ctx)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_negative_redline_cases_all_blocked(self):
        cases = [
            (
                "dangling_copy",
                f"FROM {BASE}\nCOPY train/missing.py /opt/dpa-opt/train/missing.py\n",
                "dangling-copy-source",
            ),
            (
                "run_instruction",
                f"FROM {BASE}\nRUN echo hello\n",
                "forbidden-instruction:RUN",
            ),
            (
                "run_pip_install",
                f"FROM {BASE}\nRUN pip install foo\n",
                "forbidden-instruction:RUN",
            ),
            (
                "env_ld_preload",
                f"FROM {BASE}\nENV LD_PRELOAD=/tmp/evil.so\n",
                "forbidden-instruction:ENV",
            ),
            (
                "env_opt_switch",
                f"FROM {BASE}\nENV DPA_TRAIN_F6=1\n",
                "forbidden-instruction:ENV",
            ),
            (
                "dest_system_path",
                f"FROM {BASE}\nCOPY train/run_train.sh /usr/local/bin/run_train.sh\n",
                "dest-outside-opt-dpa-opt",
            ),
            (
                "dest_dotdot_escape",
                f"FROM {BASE}\nCOPY train/run_train.sh /opt/dpa-opt/../etc/passwd\n",
                "dest-outside-opt-dpa-opt",
            ),
            (
                "source_traversal",
                f"FROM {BASE}\nCOPY ../outside.txt /opt/dpa-opt/train/x\n",
                "invalid-copy-source",
            ),
            (
                "source_absolute",
                f"FROM {BASE}\nCOPY /etc/hosts /opt/dpa-opt/train/hosts\n",
                "invalid-copy-source",
            ),
            (
                "wrong_base_image",
                "FROM ubuntu:24.04\nCOPY train/run_train.sh /opt/dpa-opt/train/run_train.sh\n",
                "baseline-image-mismatch",
            ),
            (
                "entrypoint_override",
                f"FROM {BASE}\nENTRYPOINT [\"/bin/bash\"]\n",
                "forbidden-instruction:ENTRYPOINT",
            ),
            (
                "cmd_override",
                f"FROM {BASE}\nCMD [\"bash\"]\n",
                "forbidden-instruction:CMD",
            ),
            (
                "multi_stage_from_flag",
                f"FROM {BASE}\nCOPY --from=0 train/run_train.sh /opt/dpa-opt/train/run_train.sh\n",
                "copy-flag-forbidden",
            ),
            (
                "add_instruction",
                f"FROM {BASE}\nADD train/run_train.sh /opt/dpa-opt/train/run_train.sh\n",
                "forbidden-instruction:ADD",
            ),
            (
                "workdir_instruction",
                f"FROM {BASE}\nWORKDIR /opt/dpa-opt\n",
                "forbidden-instruction:WORKDIR",
            ),
        ]
        for name, content, expected_code in cases:
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as td:
                    tmp = Path(td)
                    df, ctx = self._make_context(tmp, content)
                    proc = run_cli(df, ctx)
                    self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                    self.assertIn("IMAGE REDLINE FAIL", proc.stdout)
                    self.assertIn(expected_code, proc.stdout)

    def test_official_scripts_cannot_be_copied_even_indirectly(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "c1"
            # Official filename inside a directory COPY source is caught by directory walk.
            df, ctx = self._make_context(
                tmp,
                f"FROM {BASE}\nCOPY train/ /opt/dpa-opt/train/\n",
                extra_files={"train/opt/run_train_base.sh": "#!/usr/bin/env bash\n"},
            )
            proc = run_cli(df, ctx)
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("forbidden-copy-source", proc.stdout)

            df2, ctx2 = self._make_context(
                Path(td) / "c2",
                f"FROM {BASE}\nCOPY infer/md.sh /opt/dpa-opt/infer/md.sh\n",
                extra_files={"infer/md.sh": "#!/usr/bin/env bash\n"},
            )
            proc2 = run_cli(df2, ctx2)
            self.assertEqual(proc2.returncode, 1)
            self.assertIn("forbidden-copy-source", proc2.stdout)


if __name__ == "__main__":
    unittest.main()
