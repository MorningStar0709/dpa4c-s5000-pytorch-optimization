"""Unit tests for extended public-safety and anti-redistribution rules.

All forbidden strings in this file are assembled by concatenation/character codes
so this test source itself passes the repository scanner.
"""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCANNER = ROOT / "scripts" / "check_public_safety.py"

spec = importlib.util.spec_from_file_location("cps_extended_under_test", SCANNER)
cps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cps)

HOME_PREFIX = "/" + "home" + "/"
ROOT_HOME = "/" + "root" + "/"
WORKTREE_PREFIX = "." + "worktrees" + "/"
SES_PREFIX = "ses" + "_"
BUNDLE_WORD = "wen" + "yon"
CJK_CHAR = chr(0x4E2D)


def run_cli(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", str(SCANNER), str(root)],
        capture_output=True, text=True, timeout=60,
        env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


class PublicSafetyExtendedTests(unittest.TestCase):
    def test_repo_clean_and_cli_exit_0(self):
        issues, n = cps.scan_tree(ROOT)
        self.assertEqual(issues, [], issues[:10])
        # scan_tree's reported text-file count must equal its own text-file walk on
        # whatever tree this is (full git checkout or unpacked code ZIP), and be a
        # non-trivial tree size (no hardcoded full-repo-only threshold).
        self.assertEqual(n, len(cps.iter_text_files(ROOT)))
        self.assertGreater(n, 100)
        proc = run_cli(ROOT)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PUBLIC SAFETY PASS: 0 issues", proc.stdout)

    def test_internal_home_root_and_worktree_paths_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for needle in (HOME_PREFIX + "example_user/project", HOME_PREFIX + "sky" + "ler/project", ROOT_HOME + "secret", WORKTREE_PREFIX + "task"):
                (root / "note.txt").write_text(f"path: {needle}\n", encoding="utf-8")
                issues, _ = cps.scan_tree(root)
                self.assertTrue(issues, needle)
            # CJK allowed only in README.zh.md
            (root / "note.txt").unlink()
            (root / "README.zh.md").write_text(f"title {CJK_CHAR}\n", encoding="utf-8")
            self.assertEqual(cps.scan_tree(root)[0], [])
            (root / "other.txt").write_text(f"{CJK_CHAR}\n", encoding="utf-8")
            self.assertTrue(cps.scan_tree(root)[0])

    def test_plaintext_secret_assignment_blocked_but_normal_code_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad = root / "conf.py"
            val = "AbCdEf1234567890XYZ"
            for key in ("api_key", "secret_key", "access_token", "password"):
                bad.write_text(f'{key} = "{val}"\n', encoding="utf-8")
                issues, _ = cps.scan_tree(root)
                self.assertTrue(any("plaintext secret assignment" in i for i in issues), key)

            # Normal non-literal assignments and short values do not false-positive.
            bad.write_text(
                'api_key = os.environ.get("API_KEY")\n'
                'password = get_password()\n'
                'api_key = "short"\n',
                encoding="utf-8",
            )
            self.assertEqual(cps.scan_tree(root)[0], [])

    def test_official_script_sha256_blacklists(self):
        self.assertEqual(cps.OFFICIAL_RUN_TRAIN_BASE_SHA256,
                         "0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c")
        self.assertEqual(cps.OFFICIAL_STARTER_MD_SHA256,
                         "caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219")

        dummy = b"#!/usr/bin/env bash\necho dummy official stand-in\n"
        sha = hashlib.sha256(dummy).hexdigest()

        with mock.patch.object(cps, "OFFICIAL_RUN_TRAIN_BASE_SHA256", sha):
            issues = cps.find_issues_for_bytes(dummy, "some/renamed_script.sh")
            self.assertTrue(any("official pristine run_train_base.sh" in i for i in issues), issues)
            # Unpatched scanner allows clean content with that different hash.
        self.assertEqual(cps.find_issues_for_bytes(b"plain clean text\n", "some/clean.sh"), [])

        with mock.patch.object(cps, "OFFICIAL_STARTER_MD_SHA256", sha):
            issues2 = cps.find_issues_for_bytes(dummy, "infer/md_copy.sh")
            self.assertTrue(any("official starter md.sh" in i for i in issues2), issues2)

        # Official filenames blocked even before hash check.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "run_train_base.sh").write_text("anything\n", encoding="utf-8")
            self.assertTrue(cps.scan_tree(root)[0])

    def test_forbidden_directories_and_file_names_blocked(self):
        bad_rel_paths = [
            "tools/dpa/helper.py",
            "application/A01/manifest.json",
            "runs/exp1/summary.json",
            "train_opt/fused_adam.py",
            "train/train_opt_exp/fixed.py",
            "tests/vendor/official/capture_lease.py",
            "tests/vendor/other.py",
            "pkg/__pycache__/m.cpython-314.pyc",
            "presubmit-gate",
            "submit-with-gate.sh",
            "agent_trace.jsonl",
            "playground-arm.zip",
            "dpa-mtt-s5000-400f6b3d/data.txt",
            "whitebox-dossier/v7/01.md",
            "docs/reference/official.py",
        ]
        for rel in bad_rel_paths:
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"benign content\n")
                issues, _ = cps.scan_tree(root)
                self.assertTrue(issues, f"{rel} must be blocked")

    def test_forbidden_binary_and_checkpoint_suffixes_blocked(self):
        for name in ("model.ckpt.pt", "frozen.pt2", "weights.pt", "lib.so", "kernel.mubin", "custom.mu", "cache.pyc"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / name).write_bytes(b"not-an-executable-binary-payload\n")
                issues, _ = cps.scan_tree(root)
                self.assertTrue(issues, name)

    def test_npz_allowed_only_under_f6_plans_and_under_size_cap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good = root / "train" / "f6" / "f6-plans" / "A01-payloads" / "1_2.npz"
            good.parent.mkdir(parents=True)
            good.write_bytes(b"PK\x03\x04\x00\x00fake-npz")
            self.assertEqual(cps.scan_tree(root)[0], [])

            outside = root / "data" / "ag25.npz"
            outside.parent.mkdir(parents=True)
            outside.write_bytes(b"PK\x03\x04npz")
            issues, _ = cps.scan_tree(root)
            self.assertTrue(any(".npz allowed only" in i for i in issues), issues)

            outside.unlink()
            big = root / "train" / "f6" / "f6-plans" / "big.npz"
            with big.open("wb") as f:
                f.truncate(cps.MAX_PLAN_NPZ_BYTES)
            issues2, _ = cps.scan_tree(root)
            self.assertTrue(any("plan .npz exceeds size limit" in i for i in issues2), issues2)

            big.write_bytes(b"PK\x03\x04small-again")
            self.assertEqual(cps.scan_tree(root)[0], [])

    def test_byte_faithful_exemptions_require_exact_sha256(self):
        # A file at the same path with modified bytes loses the exemption.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "train" / "opt" / "run_train_opt.sh"
            p.parent.mkdir(parents=True)
            p.write_text(f"# {BUNDLE_WORD} note\n# {SES_PREFIX}zzzz9999 comment\n", encoding="utf-8")
            issues, _ = cps.scan_tree(root)
            self.assertTrue(any("session id prefix" in i for i in issues), issues)
            self.assertTrue(any("sensitive token SHA-256 match" in i for i in issues), issues)

            # Different .worktrees path in the SHA-pinned bucket plan still blocked on mismatch.
            p2 = root / "train" / "f6" / "A01-bucket-plan.json"
            p2.parent.mkdir(parents=True)
            p2.write_text(f'{{"p": "{WORKTREE_PREFIX}v9g-pool/other.json"}}', encoding="utf-8")
            issues2, _ = cps.scan_tree(root)
            self.assertTrue(any("internal worktree path" in i for i in issues2), issues2)

            # Real pinned files in the repo pass with exemptions active:
            self.assertEqual(cps.find_issues_for_bytes((ROOT / "train/opt/run_train_opt.sh").read_bytes(),
                                                      "train/opt/run_train_opt.sh"), [])

    def test_provenance_doc_exempts_only_platform_word(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prov = root / "provenance" / "PROVENANCE.md"
            prov.parent.mkdir(parents=True)
            prov.write_text(f"{BUNDLE_WORD} tag v9af-20261221\n", encoding="utf-8")
            self.assertEqual(cps.scan_tree(root)[0], [])

            # Other sensitive strings in provenance doc still blocked:
            prov.write_text(f"{BUNDLE_WORD} tag v9af {SES_PREFIX}abc1234\n", encoding="utf-8")
            self.assertTrue(cps.scan_tree(root)[0])
            prov.write_text(f"{BUNDLE_WORD} at {HOME_PREFIX}user/x\n", encoding="utf-8")
            self.assertTrue(cps.scan_tree(root)[0])
            prov.write_text(f"{CJK_CHAR}\n", encoding="utf-8")
            self.assertTrue(cps.scan_tree(root)[0])

            # Platform word is NOT exempted in other docs.
            other = root / "NOTICE2.md"
            other.write_text(f"{BUNDLE_WORD}\n", encoding="utf-8")
            self.assertTrue(cps.scan_tree(root)[0])


if __name__ == "__main__":
    unittest.main()
