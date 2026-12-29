"""Tests for provenance ledger accuracy, LICENSE partition, README policy, metadata."""

from __future__ import annotations

import csv
import functools
import hashlib
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@functools.lru_cache(maxsize=1)
def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001
        return False


@functools.lru_cache(maxsize=1)
def _gpu_stack_available() -> bool:
    if not (_module_available("torch") and _module_available("triton")):
        return False
    r = subprocess.run(
        [sys.executable, "-c", "import torch; print(bool(torch.cuda.is_available()))"],
        capture_output=True, text=True, timeout=120,
    )
    return r.returncode == 0 and r.stdout.strip() == "True"


def repo_delivery_files() -> list[str]:
    """Return repo/ZIP-root-relative POSIX paths of files in this tree.

    Uses git ls-files only when ROOT itself is a git checkout/worktree; otherwise
    (e.g. unpacked code Software ZIP) walks files directly (skipping .git/caches).
    """
    if (ROOT / ".git").exists():
        r = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0 and r.stdout:
            return sorted(p for p in r.stdout.split("\x00") if p and p != ".git" and not p.startswith(".git/"))
    out = []
    for p in ROOT.rglob("*"):
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and p.suffix != ".pyc":
            out.append(p.relative_to(ROOT).as_posix())
    return sorted(out)


def extract_table_rows(md: str) -> list[tuple[str, str, int, str]]:
    m = re.search(r"<!-- BEGIN VERIFIED FILE TABLE -->(.*?)<!-- END VERIFIED FILE TABLE -->", md, re.S)
    assert m is not None, "verified file table markers missing in PROVENANCE.md"
    rows = []
    for line in m.group(1).splitlines():
        row = re.match(r"^\| `([^`]+)` \| `([^`]+)` \| (\d+) \| `([0-9a-f]{64})` \|$", line)
        if row:
            rows.append((row.group(1), row.group(2), int(row.group(3)), row.group(4)))
    return rows


class ProvenanceAndLicenseTests(unittest.TestCase):
    def test_provenance_manifest_hash_and_metadata_facts(self):
        prov_path = ROOT / "provenance" / "PROVENANCE.md"
        self.assertTrue(prov_path.is_file())
        md = prov_path.read_text(encoding="utf-8")

        mfile = ROOT / "provenance" / "submission-173827.manifest.sha256"
        self.assertEqual(
            hashlib.sha256(mfile.read_bytes()).hexdigest(),
            "78b456300aedb686185f50b7e9faca58633fd4ae37c14f58f39d3ee4b7ccde4e",
        )
        self.assertEqual(len(mfile.read_text(encoding="utf-8").splitlines()), 744)

        for token in (
            "173827",
            "2026-12-21T12:09:09+08:00",
            "v9af-20261221",
            "78b456300aedb686185f50b7e9faca58633fd4ae37c14f58f39d3ee4b7ccde4e",
            "sha256:96a03ba14906b211b3366a69ce5606be56d217dda7c8af7e8d7408fd5e9e49b7",
            "registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208",
            "0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c",
            "caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219",
            "541300ba2c5e0a70440645a3cd112e92dfea7ee0",
            "10.5281/zenodo.25711200",
        ):
            self.assertIn(token, md, token)

    def test_provenance_table_matches_all_copied_files_on_disk(self):
        md = (ROOT / "provenance" / "PROVENANCE.md").read_text(encoding="utf-8")
        rows = extract_table_rows(md)
        self.assertEqual(len(rows), 686)
        listed = [r[0] for r in rows]
        self.assertEqual(len(listed), len(set(listed)), "duplicate paths in provenance table")

        for rel, orig, size, sha in rows:
            p = ROOT / rel
            self.assertTrue(p.is_file(), rel)
            self.assertTrue(rel.startswith("train/") or rel == "infer/predict.sh", rel)
            self.assertEqual(orig, "V/submission/" + rel, rel)
            raw = p.read_bytes()
            self.assertEqual(len(raw), size, rel)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), sha, rel)

        actual = set()
        for p in (ROOT / "train").rglob("*"):
            if p.is_file():
                rel = p.relative_to(ROOT).as_posix()
                if rel != "train/opt/run_train_base.sh":
                    actual.add(rel)
        actual.add("infer/predict.sh")
        self.assertEqual(set(listed), actual, "table must cover exactly all shipped train/ and infer/predict.sh files")

    def test_license_group_a_group_b_exact_partition_and_readme_zh_listed(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        a_start = text.index("Group A - MIT License")
        b_start = text.index("Group B - Creative Commons Attribution")
        b_end = text.index("Files intentionally NOT distributed")
        sec_a = text[a_start:b_start]
        sec_b = text[b_start:b_end]

        pat_a = re.findall(r"^- `([^`]+)`", sec_a, re.M)
        pat_b = re.findall(r"^- `([^`]+)`", sec_b, re.M)
        self.assertTrue(pat_a and pat_b)
        self.assertIn("README.zh.md", pat_b, "LICENSE Group B must list README.zh.md")
        self.assertIn("README.md", pat_b)
        self.assertIn("LICENSE", pat_b)
        self.assertIn("LICENSE-MIT", pat_a)
        self.assertIn("LICENSE-CC-BY-4.0", pat_b)

        def matches(rel, pat):
            return rel.startswith(pat) if pat.endswith("/") else rel == pat

        files = repo_delivery_files()
        self.assertGreater(len(files), 100)
        for rel in files:
            in_a = any(matches(rel, p) for p in pat_a)
            in_b = any(matches(rel, p) for p in pat_b)
            self.assertNotEqual(in_a, in_b, f"{rel} must belong to exactly one license group (A={in_a}, B={in_b})")

        # Non-emptiness of patterns is checked on the full git checkout (in a code-only
        # ZIP, report-only patterns like data/ or report/ are intentionally absent).
        in_full_checkout = (ROOT / "data" / "official_scores.csv").is_file()
        if in_full_checkout:
            for p in pat_a + pat_b:
                if p == "SHA256SUMS":
                    # Archive-generated member manifest (verified on extracted files).
                    continue
                self.assertTrue(any(matches(rel, p) for rel in files), f"LICENSE pattern matches nothing: {p}")

    def test_exec_permissions_and_dockerignore(self):
        for rel in ("train/run_train.sh", "train/opt/run_train_opt.sh", "infer/predict.sh"):
            mode = (ROOT / rel).stat().st_mode
            self.assertTrue(mode & 0o111, f"{rel} must be executable")
        di_path = ROOT / ".dockerignore"
        if di_path.is_file():
            di_lines = di_path.read_text(encoding="utf-8").splitlines()
            di = [l.strip().rstrip("/") for l in di_lines if l.strip() and not l.strip().startswith("#")]
            self.assertIn("train/opt/run_train_base.sh", di)
            self.assertIn("infer/md.sh", di)
            self.assertIn("LICENSE", di)
            self.assertIn("LICENSE-CC-BY-4.0", di)
            self.assertNotIn("LICENSE-MIT", di, ".dockerignore must allow LICENSE-MIT for image COPY")
            for pat in ("application", "runs", "tools", "train_opt", "train_opt_exp", "tests/vendor",
                        "playground-arm.zip", "agent_trace.jsonl", "dpa-mtt-s5000-400f6b3d", "docs", "vendor"):
                self.assertIn(pat, di, f".dockerignore missing {pat}")


CJK_RE = re.compile("[\u4e00-\u9fff]")
# Built from code points so this test file itself stays CJK-free (public-safety rule).
ZH_AUTHOR_WORD = chr(0x4F5C) + chr(0x8005)
ZH_PERSON_NAME = chr(0x5F20) + chr(0x7FFC) + chr(0x7FD4)
ZH_HEADING_TEXT = chr(0x4E2D) + chr(0x6587) + chr(0x6807) + chr(0x9898)
LATIN_PERSON_NAME = "Yixiang"
AUTHOR_LINE_EN = re.compile(r"(?m)^[ \t]*(?:\*\*Author\b|Author:)")


def markdown_headings(text: str) -> list[str]:
    """Return ATX Markdown heading lines, skipping fenced code blocks."""
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if re.match(r"^#{1,6}[ \t]+\S", line):
            out.append(line)
    return out


def readme_policy_issues(text: str, lang: str) -> list[str]:
    """Return policy violations for one README text; an empty list means compliant.

    Rules (no structural parity between the two languages is required):
      * neither language may carry a personal author name;
      * "en": zero CJK ideographs, no bold ``**Author`` label, no ``Author:`` line;
      * "zh": every Markdown heading must contain at least one CJK ideograph and
        the Chinese word for author must not appear anywhere.
    """
    issues: list[str] = []
    if LATIN_PERSON_NAME in text:
        issues.append("latin personal name present")
    if ZH_PERSON_NAME in text:
        issues.append("CJK personal name present")
    if lang == "en":
        if CJK_RE.search(text):
            issues.append("CJK ideograph present in English README")
        if "**Author" in text:
            issues.append("bold Author label present")
        if AUTHOR_LINE_EN.search(text):
            issues.append("standalone Author: attribution line present")
    elif lang == "zh":
        for line in markdown_headings(text):
            if not CJK_RE.search(line):
                issues.append("non-Chinese Markdown heading: " + line)
        if ZH_AUTHOR_WORD in text:
            issues.append("Chinese word for author present")
    else:
        raise ValueError("unknown lang: " + lang)
    return issues


class ReadmePolicyTests(unittest.TestCase):
    def test_english_readme_has_no_cjk_and_no_author_attribution(self):
        en = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(readme_policy_issues(en, "en"), [])
        self.assertIsNone(CJK_RE.search(en))

    def test_chinese_readme_headings_are_all_natural_chinese(self):
        zh = (ROOT / "README.zh.md").read_text(encoding="utf-8")
        self.assertEqual(readme_policy_issues(zh, "zh"), [])
        self.assertIsNotNone(CJK_RE.search(zh))
        heads = markdown_headings(zh)
        self.assertGreaterEqual(len(heads), 5)
        for line in heads:
            self.assertIsNotNone(CJK_RE.search(line), line)

    def test_readmes_have_no_internal_review_codes_or_stale_doi(self):
        for name in ("README.md", "README.zh.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"\bBL[123]\b|Low #\d", text), name)
            self.assertNotIn("10.5281/zenodo.25715517", text, name)
            self.assertNotIn("10.5281/zenodo.25711199", text, name)
            body_lines = []
            in_fence = False
            for line in text.splitlines():
                if line.strip().startswith("```"):
                    in_fence = not in_fence
                    continue
                if not in_fence:
                    body_lines.append(line)
            body_outside_fences = "\n".join(body_lines)
            self.assertNotIn("`https://", body_outside_fences, name)

    def test_readmes_are_concise(self):
        for name in ("README.md", "README.zh.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertLessEqual(len(text.splitlines()), 200, name)
            self.assertLessEqual(len(text.encode("utf-8")), 14_000, name)

    def test_both_readmes_carry_required_facts_and_entrypoints(self):
        en = (ROOT / "README.md").read_text(encoding="utf-8")
        zh = (ROOT / "README.zh.md").read_text(encoding="utf-8")

        for doc in (en, zh):
            for ident in (
                "https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization",
                "10.5281/zenodo.25712439",
                "10.5281/zenodo.25740647",
                "10.5281/zenodo.25711200",
                "8.4757", "0.9964", "2.9060", "95.2102",
                "train/run_train.sh",
                "examples/loss_fusion_minimal.py",
                "report.pdf",
            ):
                self.assertIn(ident, doc, ident)
            for doi in (
                "10.5281/zenodo.25712439",
                "10.5281/zenodo.25740647",
                "10.5281/zenodo.25711200",
            ):
                self.assertIn(f"[{doi}](https://doi.org/{doi})", doc)
            self.assertIn(
                "[github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization](https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization)",
                doc,
            )

        # The wrapper module presence list is extracted from run_train_opt.sh; if a
        # README states its length, that number must match the real list length.
        wrapper_src = (ROOT / "train/opt/run_train_opt.sh").read_text(encoding="utf-8")
        m_for = re.search(r"for _m in (.*?); do", wrapper_src, re.S)
        self.assertIsNotNone(m_for)
        mods = [tok for tok in m_for.group(1).split() if tok != "\\"]
        self.assertEqual(len(mods), 29)
        for doc in (en, zh):
            m = re.search(r"(\d+)-module", doc) or re.search(r"(\d+)\s*(?:\u4e2a)?\u6a21\u5757", doc)
            if m:
                self.assertEqual(int(m.group(1)), len(mods), doc[:80])

    def test_recipe_diff_between_a01_and_v4_is_only_disp_freq(self):
        # Recursive JSON diff between A01.json and A01_V4.json is ONLY disp_freq.
        import json as _json
        a1 = _json.loads((ROOT / "train/recipes/A01.json").read_text(encoding="utf-8"))
        v4 = _json.loads((ROOT / "train/recipes/A01_V4.json").read_text(encoding="utf-8"))

        def diff(a, b, prefix=""):
            out = []
            if isinstance(a, dict) and isinstance(b, dict):
                for k in sorted(set(a) | set(b)):
                    key = f"{prefix}.{k}" if prefix else k
                    out.extend(diff(a.get(k), b.get(k), key))
            elif a != b:
                out.append((prefix, a, b))
            return out

        self.assertEqual(diff(a1, v4), [("training.disp_freq", 1000, 100)])


class ReadmeAblationTableTests(unittest.TestCase):
    """Check that README ablation rows match data/lever_effects.csv (stdlib only)."""

    def test_readme_ablation_rows_match_lever_effects_csv(self):
        data_dir = ROOT / "data"
        if not data_dir.is_dir():
            # data/ is not shipped in the standalone code Software ZIP.
            return
        csv_path = data_dir / "lever_effects.csv"
        self.assertTrue(csv_path.is_file(), f"missing {csv_path} in full checkout")
        with csv_path.open(newline="", encoding="utf-8") as fh:
            rows = {r["row_id"]: r for r in csv.DictReader(fh)}

        for name in ("README.md", "README.zh.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            found = set()
            for line in text.splitlines():
                if not line.startswith("|"):
                    continue
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if not cells:
                    continue
                rid = cells[0].strip("`")
                if rid not in rows:
                    continue
                r = rows[rid]
                self.assertEqual(r["evidence_tier"], "primary", (name, rid))
                self.assertGreaterEqual(len(cells), 8, (name, rid, line))
                self.assertEqual(cells[3], f"{float(r['base_ms']):.4f}", (name, rid))
                self.assertEqual(cells[4], f"{float(r['opt_ms']):.4f}", (name, rid))
                self.assertEqual(cells[5], f"{float(r['speedup']):.3f}", (name, rid))
                seeds = [r["per_seed_1"], r["per_seed_2"], r["per_seed_3"]]
                expected_sd = (
                    f"{statistics.stdev(float(x) for x in seeds):.4f}" if all(seeds) else "\u2014"
                )
                self.assertEqual(cells[6], expected_sd, (name, rid))
                found.add(rid)
            self.assertGreaterEqual(len(found), 1, name)


class ExampleScriptTests(unittest.TestCase):
    def test_cpu_reference_exit_contract(self):
        script = ROOT / "examples" / "loss_fusion_minimal.py"
        self.assertTrue(script.is_file())
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run(
            [sys.executable, "-B", str(script), "--cpu-reference"],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180,
        )
        if _module_available("torch"):
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("CPU reference-only self-check (Triton GPU kernel NOT executed)", r.stdout)
            self.assertIn("PASS", r.stdout)
        else:
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("requires torch", r.stderr)

    @unittest.skipUnless(_gpu_stack_available(), "GPU fusion example requires torch+CUDA+triton")
    def test_gpu_fusion_example_runs_and_passes(self):
        script = ROOT / "examples" / "loss_fusion_minimal.py"
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run(
            [sys.executable, "-B", str(script)],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PASS: fused EnergyLoss matches FP64 eager reference", r.stdout)
        self.assertIn("Note: NVIDIA GPU run verifies numerical equivalence only", r.stdout)


class ReadmePolicyNegativeTests(unittest.TestCase):
    """Negative cases proving the policy helpers actually catch bad READMEs."""

    def test_english_heading_in_chinese_sample_is_flagged(self):
        sample = "## Overview\n\n" + ZH_HEADING_TEXT + "\n"
        issues = readme_policy_issues(sample, "zh")
        self.assertTrue(issues)
        self.assertTrue(any("non-Chinese Markdown heading" in i for i in issues), issues)

    def test_author_attribution_lines_are_flagged(self):
        zh_sample = "**" + ZH_AUTHOR_WORD + "：** Someone\n"
        self.assertTrue(readme_policy_issues(zh_sample, "zh"))
        en_sample = "**Author:** Someone\n"
        issues_en = readme_policy_issues(en_sample, "en")
        self.assertTrue(issues_en)
        self.assertTrue(any("Author" in i for i in issues_en), issues_en)
        en_line = "Author: Someone\n"
        self.assertTrue(readme_policy_issues(en_line, "en"))

    def test_personal_names_are_flagged(self):
        self.assertTrue(readme_policy_issues(ZH_PERSON_NAME + "\n", "zh"))
        self.assertTrue(readme_policy_issues(ZH_PERSON_NAME + "\n", "en"))
        self.assertTrue(readme_policy_issues(LATIN_PERSON_NAME + "\n", "zh"))
        self.assertTrue(readme_policy_issues(LATIN_PERSON_NAME + "\n", "en"))

    def test_chinese_author_word_in_prose_is_flagged(self):
        sample = "## " + ZH_HEADING_TEXT + "\n\n" + ZH_AUTHOR_WORD + "\n"
        issues = readme_policy_issues(sample, "zh")
        self.assertTrue(issues)
        self.assertTrue(any("author" in i for i in issues), issues)

    def test_cjk_in_english_sample_is_flagged(self):
        self.assertTrue(readme_policy_issues(ZH_HEADING_TEXT + "\n", "en"))

    def test_fenced_bash_comment_is_not_treated_as_heading(self):
        sample = (
            "## " + ZH_HEADING_TEXT + "\n\n"
            "```bash\n"
            "# English comment inside a fence\n"
            "sha256sum train/opt/run_train_opt.sh\n"
            "```\n"
        )
        self.assertEqual(markdown_headings(sample), ["## " + ZH_HEADING_TEXT])
        self.assertEqual(readme_policy_issues(sample, "zh"), [])
        fence_only = "```bash\n# only a comment\n```\n"
        self.assertEqual(markdown_headings(fence_only), [])

    def test_compliant_samples_return_no_issues(self):
        en_ok = "# Title\n\n## Overview\n\nAll English prose, no attribution line.\n"
        self.assertEqual(readme_policy_issues(en_ok, "en"), [])
        zh_ok = "# " + ZH_HEADING_TEXT + "\n\n## " + ZH_HEADING_TEXT + "\n\n### " + ZH_HEADING_TEXT + "\n"
        self.assertEqual(readme_policy_issues(zh_ok, "zh"), [])

    def test_unknown_language_is_rejected(self):
        with self.assertRaises(ValueError):
            readme_policy_issues("x", "fr")


class MetadataDraftTests(unittest.TestCase):
    def test_report_zenodo_metadata_related_identifiers(self):
        doc = json.loads((ROOT / "metadata" / "zenodo-metadata.json").read_text(encoding="utf-8"))
        m = doc["metadata"]
        rels = m["related_identifiers"]
        self.assertIn({"identifier": "https://github.com/lhhhappy/dpa4c-mtt-s5000", "relation": "references", "resource_type": "software"}, rels)
        self.assertIn({
            "identifier": "https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization",
            "relation": "isSupplementTo", "resource_type": "software",
        }, rels)
        self.assertIn({"identifier": "https://doi.org/10.5281/zenodo.25712439", "relation": "isSupplementTo", "resource_type": "software"}, rels)

        mreadme = (ROOT / "metadata" / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("will be added", mreadme)
        self.assertNotIn("after that repository is published", mreadme)

    def test_software_zenodo_metadata_fields(self):
        raw = (ROOT / "metadata" / "software-zenodo-metadata.json").read_text(encoding="utf-8")
        self.assertIsNone(re.search("[\u4e00-\u9fff]", raw))
        m = json.loads(raw)["metadata"]
        self.assertEqual(m["title"], "DPA4C on MTT S5000 PyTorch Optimization: v9af Implementation Code (Attempt 173827)")
        self.assertEqual(m["creators"], [{"name": "Zhang, Yixiang"}])
        self.assertEqual(m["publication_date"], "2026-12-28")
        self.assertEqual(m["upload_type"], "software")
        self.assertEqual(m["resource_type"], "software")
        self.assertEqual(m["license"], "mit")
        self.assertEqual(m["version"], "v9af")
        self.assertTrue(10 <= len(m["keywords"]) <= 12)
        rels = m["related_identifiers"]
        self.assertIn({
            "identifier": "https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization",
            "relation": "isSupplementTo", "resource_type": "software",
        }, rels)
        self.assertIn({
            "identifier": "https://doi.org/10.5281/zenodo.25711200",
            "relation": "isDocumentedBy", "resource_type": "publication",
        }, rels)
        self.assertIn({
            "identifier": "https://github.com/lhhhappy/dpa4c-mtt-s5000",
            "relation": "references", "resource_type": "software",
        }, rels)
        self.assertIn("Mia", m["notes"])
        self.assertIn("starter", m["notes"])

    def test_notice_and_makefile_and_gitignore(self):
        notice = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
        self.assertIsNone(re.search("[\u4e00-\u9fff]", notice))
        for s in (
            "541300ba2c5e0a70440645a3cd112e92dfea7ee0",
            "0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c",
            "caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219",
            "/opt/dpa4-delivery/f6/overlay.tar.gz",
        ):
            self.assertIn(s, notice)
        mk = (ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn("package-code:", mk)
        self.assertIn("test:", mk)


if __name__ == "__main__":
    unittest.main()
