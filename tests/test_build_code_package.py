"""Tests for scripts/build_code_package.py: determinism, manifest, boundaries, self-test."""

from __future__ import annotations

import hashlib
import os
import re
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
INNER_ENV_FLAG = "DPA_CODE_ZIP_SELFTEST_INNER"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def extract_zip_preserving_modes(zip_path: Path, dest: Path) -> Path:
    """Pure-stdlib unpack that restores Unix permission bits from ZipInfo.external_attr.

    (zipfile.extractall on CPython does not restore x-bits from external_attr, so
    shell scripts would look non-executable after unpack.)
    """
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = (dest / info.filename).resolve()
            if not target.is_relative_to(dest):
                raise AssertionError(f"unsafe member path outside destination: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info.filename))
            mode = (info.external_attr >> 16) & 0o777
            if mode:
                target.chmod(mode)
    return dest / TOP_DIR


class CodePackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_ctx = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmp_ctx.name)
        # When this test module itself runs inside an unpacked code ZIP, ROOT lacks
        # tests/test_audit_numbers.py (intentionally excluded from code ZIPs). Assemble
        # a temporary packaging source root with that required input path present;
        # build_code_package.py excludes it from the ZIP output regardless.
        if (ROOT / "tests" / "test_audit_numbers.py").is_file():
            cls.src_root = ROOT
        else:
            cls.src_root = cls.tmp / "synthetic-src-root"
            shutil.copytree(ROOT, cls.src_root, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            (cls.src_root / "tests" / "test_audit_numbers.py").write_text(
                '"""Packaging-input placeholder for inner code-ZIP builder tests (excluded from ZIP output)."""\n',
                encoding="utf-8",
            )
        cls.z1 = cls.tmp / "a" / "code1.zip"
        cls.z2 = cls.tmp / "b" / "code2.zip"
        for z in (cls.z1, cls.z2):
            r = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), "--root", str(cls.src_root), "--out", str(z)],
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
                h, rel = line.split("  ", 1)
                self.assertRegex(h, r"^[0-9a-f]{64}$")
                self.assertFalse(rel.startswith("/") or ".." in rel.split("/"), rel)
                self.assertNotEqual(rel, "SHA256SUMS", "SHA256SUMS must never list itself")
                recorded[rel] = h
            expected_rel = {n[len(prefix):] for n in names if n != manifest_member}
            self.assertEqual(set(recorded), expected_rel)
            for rel, h in recorded.items():
                self.assertEqual(hashlib.sha256(zf.read(prefix + rel)).hexdigest(), h, rel)

        extract_root = self.tmp / "extracted-manifest"
        if extract_root.exists():
            shutil.rmtree(extract_root)
        top = extract_zip_preserving_modes(self.z1, extract_root)
        self.assertEqual(top, extract_root.resolve() / TOP_DIR)

        if shutil.which("sha256sum"):
            r = subprocess.run(
                ["sha256sum", "-c", "SHA256SUMS"],
                cwd=str(top), capture_output=True, text=True, timeout=60,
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
                "metadata/zenodo-metadata.json",
                "metadata/software-zenodo-metadata.json",
                "metadata/README.md",
                "scripts/audit_numbers.py",
                "scripts/check_public_safety.py",
                "scripts/check_image_redlines.py",
                "scripts/build_code_package.py",
                "provenance/PROVENANCE.md",
                "provenance/submission-173827.manifest.sha256",
                "examples/loss_fusion_minimal.py",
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

            # Source repo still keeps test_audit_numbers.py (tested by this method below
            # and by report source archive), while code ZIP excludes that data-bound test.
            self.assertTrue((ROOT / "tests" / "test_audit_numbers.py").is_file() or ROOT.name == TOP_DIR)
            self.assertNotIn("tests/test_audit_numbers.py", rels)

            f6_py = [r for r in rels if r.startswith("train/f6/") and r.endswith(".py")]
            self.assertEqual(len(f6_py), 16)
            best_cfg = [r for r in rels if r.endswith(".best_config")]
            self.assertEqual(len(best_cfg), 615)

            for r in rels:
                self.assertNotIn(r, ("train/opt/run_train_base.sh", "infer/md.sh"))
                self.assertFalse(r.startswith("data/"), r)
                self.assertFalse(r.startswith("report/"), r)
                self.assertFalse(r.startswith(".github/"), r)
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

    @unittest.skipIf(
        os.environ.get("DPA_CODE_ZIP_SELFTEST_INNER") == "1",
        "self-referential outer code-zip packaging test skipped once inside inner zip self-test",
    )
    def test_extracted_code_zip_self_test_discovery_passes(self):
        extract_root = self.tmp / "selftest-tree"
        if extract_root.exists():
            shutil.rmtree(extract_root)
        top = extract_zip_preserving_modes(self.z1, extract_root)
        self.assertTrue(top.is_dir())

        # Permission bits preserved on disk after unpack.
        for sh in ("train/run_train.sh", "train/opt/run_train_opt.sh", "infer/predict.sh"):
            self.assertTrue((top / sh).stat().st_mode & 0o111, f"unpacked {sh} lost executable bit")

        env = {
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "LC_ALL": "C",
            "LANG": "C",
        }
        # Full SHA256SUMS verification against unpacked files on disk.
        r_sums = subprocess.run(
            ["sha256sum", "-c", "SHA256SUMS"],
            cwd=str(top), env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(r_sums.returncode, 0, r_sums.stdout[-2000:] + r_sums.stderr)

        r_safety = subprocess.run(
            [sys.executable, "-B", "scripts/check_public_safety.py"],
            cwd=str(top), env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(r_safety.returncode, 0, r_safety.stdout + r_safety.stderr)
        self.assertIn("0 issues", r_safety.stdout)

        # Real full unittest discovery inside unpacked code ZIP, with only this
        # self-referential wrapper marked skipped once in the inner run.
        inner_env = {**env, INNER_ENV_FLAG: "1"}
        r_tests = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-t", "."],
            cwd=str(top), env=inner_env, capture_output=True, text=True, timeout=240,
        )
        combined = r_tests.stdout + r_tests.stderr
        self.assertEqual(r_tests.returncode, 0, combined[-4000:])
        probe = subprocess.run(
            [sys.executable, "-c", "import torch, triton; print(bool(torch.cuda.is_available()))"],
            capture_output=True, text=True, timeout=120,
        )
        gpu_available = probe.returncode == 0 and probe.stdout.strip() == "True"
        expected_skips = 1 if gpu_available else 2
        self.assertIn(f"OK (skipped={expected_skips})", r_tests.stderr, combined[-2000:])
        m = re.search(r"Ran (\d+) tests", r_tests.stderr)
        self.assertIsNotNone(m, r_tests.stderr[-1000:])
        self.assertGreater(int(m.group(1)), 50, r_tests.stderr[-1000:])

        # Inner tests must not create any bytecode caches in the extracted tree.
        self.assertEqual(list(top.rglob("*.pyc")), [])


if __name__ == "__main__":
    unittest.main()
