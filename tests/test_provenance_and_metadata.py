"""Tests for provenance ledger accuracy, LICENSE partition, bilingual parity, metadata."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
        self.assertIn("README.zh.md", pat_b, "LICENSE Group B must list README.zh.md (Low #1)")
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


def table_signatures(md: str) -> list[list[tuple[int, int]]]:
    """Return list of tables; each table is list of (row_index, col_count)."""
    tables = []
    cur = []
    for line in md.splitlines():
        if line.lstrip().startswith("|"):
            cells = len(line.strip().strip("|").split("|"))
            cur.append(cells)
        else:
            if cur:
                tables.append(cur)
                cur = []
    if cur:
        tables.append(cur)
    return [[(i, c) for i, c in enumerate(t)] for t in tables]


def fenced_blocks(md: str, lang: str) -> list[str]:
    out = []
    cur = None
    for line in md.splitlines():
        if cur is None and line.strip() == f"```{lang}":
            cur = []
        elif cur is not None and line.strip() == "```":
            out.append("\n".join(cur))
            cur = None
        elif cur is not None:
            cur.append(line)
    assert cur is None
    return out


class BilingualReadmeParityTests(unittest.TestCase):
    def test_structure_tables_badges_commands_links_match(self):
        en = (ROOT / "README.md").read_text(encoding="utf-8")
        zh = (ROOT / "README.zh.md").read_text(encoding="utf-8")

        # Low #2: identical table count, row count per table, and column counts.
        t_en = table_signatures(en)
        t_zh = table_signatures(zh)
        self.assertEqual(len(t_en), len(t_zh), "README table count differs between EN and ZH")
        for i, (a, b) in enumerate(zip(t_en, t_zh)):
            self.assertEqual(a, b, f"table {i} row/column structure differs between EN and ZH")

        h2_en = [l for l in en.splitlines() if l.startswith("## ")]
        h2_zh = [l for l in zh.splitlines() if l.startswith("## ")]
        self.assertEqual(len(h2_en), len(h2_zh), "H2 section count differs")
        h3_en = [l for l in en.splitlines() if l.startswith("### ")]
        h3_zh = [l for l in zh.splitlines() if l.startswith("### ")]
        self.assertEqual(len(h3_en), len(h3_zh), "H3 section count differs")

        # Commands inside ```bash blocks are identical in both files.
        self.assertEqual(fenced_blocks(en, "bash"), fenced_blocks(zh, "bash"))
        self.assertGreaterEqual(len(fenced_blocks(en, "bash")), 3)

        # Badges identical.
        self.assertIn(
            "https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25712439-blue",
            en,
        )
        self.assertIn(
            "https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25712439-blue",
            zh,
        )
        for doc in (en, zh):
            self.assertIn("[![Code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25712439-blue)](https://doi.org/10.5281/zenodo.25712439)", doc)
            self.assertIn("https://img.shields.io/badge/report%20DOI-10.5281%2Fzenodo.25711200-blue", doc)
            for ident in (
                "https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization",
                "10.5281/zenodo.25712439",
                "10.5281/zenodo.25712440",
                "10.5281/zenodo.25711200",
                "10.5281/zenodo.25711199",
                "2.9060", "8.4757", "0.9964", "95.2102",
                "report.pdf", "number_audit.md", "provenance/PROVENANCE.md",
                "0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c",
                "caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219",
                "541300ba2c5e0a70440645a3cd112e92dfea7ee0",
                "0ac0cef", "DPA_TRAIN_BASE_SCRIPT", "DPA_TRAIN_F6", "DPA_X1_AT",
                "X7_SPLIT_S", "DPA_LOSS_FUSION", "DPA_INDUCTOR_TILING", "H1B_FAST_GUARD",
                "DPA_AUTOTUNE_SEED", "DPA_B1_POOL",
            ):
                self.assertIn(ident, doc, ident)

        # EN README has zero CJK; ZH README has CJK.
        cjk_re = re.compile("[\u4e00-\u9fff]")
        self.assertIsNone(cjk_re.search(en))
        self.assertIsNotNone(cjk_re.search(zh))

        # BL2 truth check: recursive JSON diff between A01.json and A01_V4.json is ONLY disp_freq.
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
        for doc in (en, zh):
            self.assertIn("training.disp_freq", doc)
            self.assertIn("DPA_TRAIN_SYNC_ELIM", doc)
            self.assertIn("81–87", doc)
            self.assertIn("run_train_opt.sh", doc)

        # BL3: wrapper for _m existence-check module list extracted from run_train_opt.sh (29 names).
        wrapper_src = (ROOT / "train/opt/run_train_opt.sh").read_text(encoding="utf-8")
        m_for = re.search(r"for _m in (.*?); do", wrapper_src, re.S)
        self.assertIsNotNone(m_for)
        mods = [tok for tok in m_for.group(1).split() if tok != "\\"]
        self.assertEqual(len(mods), 29)
        for doc in (en, zh):
            for mod in mods:
                self.assertIn(mod, doc, f"README missing exact for _m module {mod}")
            for absent_mod in ("graph_preload_cache", "fast_guard", "metadata_census"):
                self.assertIn(absent_mod, doc)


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
