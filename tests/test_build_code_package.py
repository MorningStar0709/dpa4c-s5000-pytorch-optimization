"""Tests for scripts/build_code_package.py: determinism, manifest, boundaries, usability."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_code_package.py"
TOP_DIR = "DPA4C_S5000_v9af_Code"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class CodePackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_ctx = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmp_ctx.name)
        cls.z1 = cls.tmp / "a" / "code1.zip"
        cls.z2 = cls.tmp / "b" / "code2.zip"
        for z in (cls.z1, cls.z2):
            r = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), "--out", str(z)],
                capture_output=True, text=True, timeout=120,
            )
            assert r.returncode == 0, r.stdout + r.stderr

    @classmethod
    def tearDownClass(cls):
        cls.tmp_ctx.cleanup()

    def test_two_builds_are_byte_identical(self):
        self.assertTrue(self.z1.is_file())
        self.assertTrue(self.z2.is_file())
        self.assertEqual(sha256_file(self.z1), sha256_file(self.z2))

    def test_manifest_self_consistent_and_sha256sum_cli_verifies(self):
        with zipfile.ZipFile(self.z1, "r") as zf:
            self.assertIsNone(zf.testzip())
            names = zf.namelist()
            self.assertEqual(len(names), len(set(names)))
            prefix = TOP_DIR + "/"
            manifest_member = prefix + "SHA256SUMS"
            self.assertIn(manifest_member, names)
            self.assertTrue(all(n.startswith(prefix) for n in names))

            recorded = {}
            for line in zf.read(manifest_member).decode("utf-8").splitlines():
                h, p = line.split("  ", 1)
                self.assertRegex(h, r"^[0-9a-f]{64}$")
                recorded[p] = h
            expected_members = set(names) - {manifest_member}
            self.assertEqual(set(recorded), expected_members)
            for p, h in recorded.items():
                self.assertEqual(hashlib.sha256(zf.read(p)).hexdigest(), h, p)

            extract_dir = self.tmp / "extracted"
            if extract_dir.exists():
                shutil.rmtree(extract_dir)
            zf.extractall(extract_dir)

        if shutil.which("sha256sum"):
            r = subprocess.run(
                ["sha256sum", "-c", f"{TOP_DIR}/SHA256SUMS"],
                cwd=str(extract_dir), capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr)

    def test_required_and_forbidden_members_and_permissions(self):
        with zipfile.ZipFile(self.z1, "r") as zf:
            names = set(zf.namelist())
            infos = {info.filename: info for info in zf.infolist()}
            prefix = TOP_DIR + "/"
            rels = {n[len(prefix):] for n in names}

            required = [
                "train/run_train.sh",
                "train/opt/run_train_opt.sh",
                "infer/predict.sh",
                "image/Dockerfile",
                "image/README.md",
                "tests/test_audit_numbers.py",
                "scripts/audit_numbers.py",
                "scripts/check_public_safety.py",
                "scripts/check_image_redlines.py",
                "scripts/build_code_package.py",
                "provenance/PROVENANCE.md",
                "provenance/submission-173827.manifest.sha256",
                "README.md",
                "README.zh.md",
                "LICENSE",
                "LICENSE-MIT",
                "LICENSE-CC-BY-4.0",
                "NOTICE.md",
                "Makefile",
            ]
            for r in required:
                self.assertIn(r, rels, r)

            f6_py = [r for r in rels if r.startswith("train/f6/") and r.endswith(".py")]
            self.assertEqual(len(f6_py), 16)
            best_cfg = [r for r in rels if r.endswith(".best_config")]
            self.assertEqual(len(best_cfg), 615)

            for r in rels:
                self.assertNotIn(r, ("train/opt/run_train_base.sh", "infer/md.sh"))
                self.assertFalse(r.startswith("data/"), r)
                self.assertFalse(r.startswith("report/"), r)
                self.assertNotIn("number_audit.md", r)
                self.assertFalse(any(part.startswith(".git") for part in r.split("/")), r)
                self.assertNotIn("__pycache__", r)
                self.assertFalse(r.endswith((".pyc", ".pyo", ".pt", ".pt2", ".so", ".mubin")), r)
                parts = r.split("/")[:-1]
                self.assertFalse(any(p in ("tools", "application", "runs", "train_opt", "train_opt_exp", "vendor") for p in parts), r)
                if r.endswith(".npz"):
                    self.assertTrue(r.startswith("train/f6/f6-plans/"), r)
                    self.assertLess(infos[prefix + r].file_size, 5 * 1024 * 1024)

            for sh in ("train/run_train.sh", "train/opt/run_train_opt.sh", "infer/predict.sh"):
                mode = infos[prefix + sh].external_attr >> 16
                self.assertTrue(mode & 0o111, f"{sh} must be executable in zip, mode={oct(mode)}")

    def test_safety_scan_and_code_unit_tests_pass_inside_extracted_zip(self):
        extract_dir = self.tmp / "extracted"
        top = extract_dir / TOP_DIR
        self.assertTrue(top.is_dir())

        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C", "LANG": "C"}
        r_safety = subprocess.run(
            [sys.executable, "-B", "scripts/check_public_safety.py"],
            cwd=str(top), env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(r_safety.returncode, 0, r_safety.stdout + r_safety.stderr)
        self.assertIn("0 issues", r_safety.stdout)

        modules = [
            "tests.test_h1b_fast_guard",
            "tests.test_wrapper_and_switches",
            "tests.test_v9j_x7_splitk",
            "tests.test_v9l_x1_at",
            "tests.test_h1b_frameid_a08",
            "tests.test_h1b_inject_and_capacity",
            "tests.test_compiler_and_loss_fusion",
        ]
        r_tests = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", *modules],
            cwd=str(top), env=env, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(r_tests.returncode, 0, r_tests.stdout + r_tests.stderr)
        self.assertIn("OK", r_tests.stderr)

        # Running tests inside extracted zip must not create .pyc / __pycache__.
        self.assertEqual(list(top.rglob("*.pyc")), [])


if __name__ == "__main__":
    unittest.main()
