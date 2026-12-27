#!/usr/bin/env python3
"""Standard-library unit tests for numerical audit and public-safety checks.

Positive cases verify that unmodified repository and a temporary copy pass both checks.
Negative cases mutate an isolated temporary copy and assert non-zero exit codes.
No network or GPU access is used.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import shutil
import uuid
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def copy_minimal_tree(dst: Path) -> None:
    (dst / "data").mkdir(parents=True)
    (dst / "report" / "sections").mkdir(parents=True)
    (dst / "scripts").mkdir(parents=True)
    (dst / "figures" / "scripts").mkdir(parents=True)

    for p in (ROOT / "data").glob("*.csv"):
        shutil.copy2(p, dst / "data" / p.name)
    shutil.copy2(ROOT / "data" / "provenance.md", dst / "data" / "provenance.md")

    for p in (ROOT / "report").glob("*.tex"):
        shutil.copy2(p, dst / "report" / p.name)
    for p in (ROOT / "report" / "sections").glob("*.tex"):
        shutil.copy2(p, dst / "report" / "sections" / p.name)

    for name in ("audit_numbers.py", "check_public_safety.py"):
        shutil.copy2(ROOT / "scripts" / name, dst / "scripts" / name)
    for p in (ROOT / "figures" / "scripts").glob("*.py"):
        shutil.copy2(p, dst / "figures" / "scripts" / p.name)
    for ext in (".pdf", ".png"):
        for p in (ROOT / "figures").glob(f"*{ext}"):
            shutil.copy2(p, dst / "figures" / p.name)
    shutil.copy2(ROOT / "number_audit.md", dst / "number_audit.md")


def run_script(script: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=str(script.parents[1]),
        capture_output=True,
        text=True,
        timeout=120,
    )


class AuditAndSafetyTests(unittest.TestCase):
    def test_positive_repository(self):
        r1 = run_script(ROOT / "scripts" / "audit_numbers.py")
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        r2 = run_script(ROOT / "scripts" / "check_public_safety.py")
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)

    def test_positive_temp_copy(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy_minimal_tree(tmp)
            r1 = run_script(tmp / "scripts" / "audit_numbers.py")
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            r2 = run_script(tmp / "scripts" / "check_public_safety.py")
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)

    def test_negative_tamper_csv_value(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy_minimal_tree(tmp)
            csv_path = tmp / "data" / "official_scores.csv"
            with csv_path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            changed = 0
            for r in rows:
                if r["record"] == "v9af" and r["category"] == "aggregate" and r["item"] == "S_total":
                    r["value"] = "2.8123"
                    changed += 1
            self.assertEqual(changed, 1)
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            res = run_script(tmp / "scripts" / "audit_numbers.py")
            self.assertNotEqual(res.returncode, 0, "tampered CSV value must fail number audit")

    def test_negative_tamper_tex_literal(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy_minimal_tree(tmp)
            tex_path = tmp / "report" / "sections" / "03-results.tex"
            txt = tex_path.read_text(encoding="utf-8")
            self.assertIn("2.9060", txt)
            tex_path.write_text(txt.replace("2.9060", "2.9061"), encoding="utf-8")
            res = run_script(tmp / "scripts" / "audit_numbers.py")
            self.assertNotEqual(res.returncode, 0, "tampered .tex literal must fail number audit")

    def test_negative_public_safety_injection(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy_minimal_tree(tmp)
            bad = tmp / "notes.txt"
            bad.write_text("local path " + "/" + "home" + "/example/project\n", encoding="utf-8")
            res = run_script(tmp / "scripts" / "check_public_safety.py")
            self.assertNotEqual(res.returncode, 0, "injected internal path must fail public safety")

    def test_negative_cjk_injection(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy_minimal_tree(tmp)
            bad = tmp / "cjk.txt"
            bad.write_text("character: " + chr(0x4E2D) + "\n", encoding="utf-8")
            res = run_script(tmp / "scripts" / "check_public_safety.py")
            self.assertNotEqual(res.returncode, 0, "CJK character must fail public safety")

    def test_positive_github_noreply_email_allowed(self):
        spec = importlib.util.spec_from_file_location("cps_test", ROOT / "scripts" / "check_public_safety.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        noreply = "108950354+MorningStar0709@users.noreply.github.com"
        self.assertEqual(mod.find_issues_in_text(f"contact {noreply} now", "contact.txt"), [])
        for h in mod.FORBIDDEN_TOKEN_SHA256:
            self.assertRegex(h, r"^[0-9a-f]{64}$")

    def test_negative_hash_rule_library_random_token(self):
        spec = importlib.util.spec_from_file_location("cps_test2", ROOT / "scripts" / "check_public_safety.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        token = "zzprobe" + uuid.uuid4().hex
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        self.assertNotEqual(mod.find_issues_in_text(f"data {token} end", "a.txt", extra_forbidden_hashes=[digest]), [])
        self.assertNotEqual(mod.find_issues_in_text(f"data {token.upper()} end", "a.txt", extra_forbidden_hashes=[digest]), [])
        self.assertEqual(mod.find_issues_in_text("unrelated clean text", "a.txt", extra_forbidden_hashes=[digest]), [])

    def test_negative_hash_rule_subprocess_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy_minimal_tree(tmp)
            token = "zzproc" + uuid.uuid4().hex
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            bad_file = tmp / "random_token_fixture.txt"
            bad_file.write_text(f"value = {token}\n", encoding="utf-8")
            code = (
                "import sys; from pathlib import Path; "
                "sys.path.insert(0, 'scripts'); import check_public_safety as c; "
                "issues, n = c.scan_tree(Path('.'), extra_forbidden_hashes=[sys.argv[1]]); "
                "print('hash_rule_issues=' + str(len(issues))); "
                "raise SystemExit(1 if issues else 0)"
            )
            r_bad = subprocess.run([sys.executable, "-c", code, digest], cwd=str(tmp), capture_output=True, text=True, timeout=60)
            self.assertEqual(r_bad.returncode, 1, r_bad.stdout + r_bad.stderr)
            bad_file.unlink()
            r_clean = subprocess.run([sys.executable, "-c", code, digest], cwd=str(tmp), capture_output=True, text=True, timeout=60)
            self.assertEqual(r_clean.returncode, 0, r_clean.stdout + r_clean.stderr)

    def test_metadata_readme_blocks_match_json_exactly(self):
        import json
        readme = (ROOT / "metadata" / "README.md").read_text(encoding="utf-8")
        meta = json.loads((ROOT / "metadata" / "zenodo-metadata.json").read_text(encoding="utf-8"))["metadata"]
        blocks = []
        cur = None
        for line in readme.splitlines():
            if cur is None:
                if line == "```text":
                    cur = []
            else:
                if line == "```":
                    blocks.append("\n".join(cur))
                    cur = None
                else:
                    cur.append(line)
        self.assertIsNone(cur, "unclosed ```text fence in metadata/README.md")
        self.assertEqual(len(blocks), 4, f"expected 4 text code blocks, got {len(blocks)}")
        for idx, b in enumerate(blocks):
            for lineno, bl in enumerate(b.split("\n"), 1):
                self.assertEqual(bl, bl.lstrip(" \t"), f"block {idx} line {lineno} has leading whitespace")
        self.assertEqual(blocks[0], meta["title"])
        self.assertEqual(blocks[1], meta["description"])
        self.assertEqual(blocks[2], "\n".join(meta["keywords"]))
        self.assertEqual(blocks[3], meta["notes"])
        self.assertEqual(len(meta["keywords"]), 11)


if __name__ == "__main__":
    unittest.main()
