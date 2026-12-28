#!/usr/bin/env python3
"""Build the two Zenodo report-record upload artifacts from the repository tree.

Outputs inside --out <dir>:
  - Zhang_DPA4C_S5000_PyTorch_Report.pdf  (copy of root report.pdf)
  - DPA4C_S5000_PyTorch_Source.zip       (report LaTeX/figure/data/scripts source archive)

This script serves the report record (10.5281/zenodo.25711200). The v9af
implementation code Software ZIP is built separately by build_code_package.py.

All entries live under one top-level directory `DPA4C_S5000_PyTorch_Source/`.
Before writing the ZIP, every text entry is checked with check_public_safety and
verified to be free of CJK characters except `README.zh.md` (the Chinese-language
README). Standard library only.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
TOP_DIR = "DPA4C_S5000_PyTorch_Source"
PDF_NAME = "Zhang_DPA4C_S5000_PyTorch_Report.pdf"
ZIP_NAME = "DPA4C_S5000_PyTorch_Source.zip"

EXCLUDE_DIR_PARTS = {".git", "build", "__pycache__", ".venv", "dist"}
EXCLUDE_SUFFIXES = {
    ".aux", ".log", ".out", ".toc", ".bbl", ".blg", ".bcf", ".fls",
    ".pyc", ".pyo", ".fdb_latexmk", ".synctex.gz", ".run.xml",
}
EXCLUDE_REL_PATHS = {
    "report/main.pdf",
    "report.pdf",
}

# Directory whitelist -> allowed suffixes (recursively collected so new files are not dropped).
DIR_WHITELIST: list[tuple[str, set[str]]] = [
    ("report", {".tex", ".bib", ".sty", ".cls"}),
    ("diagrams", {".tex"}),
    ("figures", {".py", ".pdf", ".png"}),
    ("data", {".csv", ".md"}),
    ("scripts", {".py"}),
    ("tests", {".py"}),
    ("metadata", {".json", ".md"}),
]

EXACT_EXTRA_FILES = [
    "figures/scripts/requirements.txt",
]

ROOT_FILES = [
    "Makefile",
    "README.md",
    "README.zh.md",
    "number_audit.md",
    "LICENSE",
    "LICENSE-MIT",
    "LICENSE-CC-BY-4.0",
    "requirements.txt",
]

REQUIRED_PATHS = [
    "report.pdf",
    "report/main.tex",
    "report/preamble.tex",
    "report/references.bib",
    "diagrams/our_stack.tex",
    "figures/fig1_host_device_capture.pdf",
    "figures/fig2_lever_effects.pdf",
    "figures/fig3_hardware_anchors.pdf",
    "figures/scripts/make_all_figures.py",
    "data/provenance.md",
    "number_audit.md",
    "metadata/zenodo-metadata.json",
    "LICENSE-MIT",
    "LICENSE-CC-BY-4.0",
]


def load_safety_module(root: Path):
    spec = importlib.util.spec_from_file_location("check_public_safety", root / "scripts" / "check_public_safety.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect_files(root: Path) -> list[Path]:
    missing = [rel for rel in REQUIRED_PATHS if not (root / rel).is_file()]
    if missing:
        raise SystemExit(f"ERROR: required files missing (run `make report` and `make figures` first): {missing}")

    chosen: dict[str, Path] = {}
    for drel, suffixes in DIR_WHITELIST:
        base = root / drel
        if not base.is_dir():
            raise SystemExit(f"ERROR: whitelisted directory missing: {drel}")
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if any(part in EXCLUDE_DIR_PARTS for part in rel.parts):
                continue
            rstr = rel.as_posix()
            if rstr in EXCLUDE_REL_PATHS:
                continue
            name = p.name
            if any(name.endswith(suf) for suf in EXCLUDE_SUFFIXES):
                continue
            if p.suffix.lower() not in suffixes:
                continue
            if drel == "tests" and rstr not in ("tests/__init__.py", "tests/test_audit_numbers.py"):
                # Implementation tests require train/ payload shipped in the code ZIP.
                continue
            chosen[rstr] = p

    for rel in ROOT_FILES + EXACT_EXTRA_FILES:
        p = root / rel
        if not p.is_file():
            raise SystemExit(f"ERROR: required whitelisted file missing: {rel}")
        chosen[rel] = p

    return [chosen[k] for k in sorted(chosen)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Zenodo PDF and source ZIP upload artifacts.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for the two artifacts")
    parser.add_argument("--root", type=Path, default=ROOT, help="Source repository root")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    safety = load_safety_module(root)
    files = collect_files(root)

    # Pre-flight public-safety and CJK validation on every entry before creating the archive.
    problems: list[str] = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        arc_rel = f"{TOP_DIR}/{rel}"
        if any(ord(ch) > 127 and "\u4e00" <= ch <= "\u9fff" for ch in arc_rel):
            problems.append(f"{arc_rel}: non-ASCII/CJK path")
        if not safety.is_binary_file(p):
            text = p.read_text(encoding="utf-8")
            for issue in safety.find_issues_in_text(text, arc_rel):
                problems.append(issue)
    if problems:
        print(f"PACKAGE ABORTED: {len(problems)} public-safety problem(s) in candidate entries:", file=sys.stderr)
        for item in problems:
            print("  " + item, file=sys.stderr)
        return 1

    pdf_dest = out_dir / PDF_NAME
    shutil.copy2(root / "report.pdf", pdf_dest)

    zip_dest = out_dir / ZIP_NAME
    with zipfile.ZipFile(zip_dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files:
            rel = p.relative_to(root).as_posix()
            arcname = f"{TOP_DIR}/{rel}"
            info = zipfile.ZipInfo(arcname, date_time=(2026, 12, 27, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if p.suffix == ".py" else 0o644) << 16
            zf.writestr(info, p.read_bytes())

    # Post-write verification: reopen archive, check names, single top directory, and text safety.
    with zipfile.ZipFile(zip_dest, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            print(f"PACKAGE FAILED CRC check on {bad_member}", file=sys.stderr)
            return 1
        names = zf.namelist()
        assert all(n.startswith(TOP_DIR + "/") for n in names), "archive member outside top-level directory"
        assert not any("__pycache__" in n or "/.git/" in n or "/build/" in n for n in names), "forbidden directory in zip"
        for n in names:
            raw = zf.read(n)
            if b"\x00" in raw[:4096] or n.endswith((".pdf", ".png")):
                continue
            text = raw.decode("utf-8")
            issues = safety.find_issues_in_text(text, n)
            if issues:
                print(f"PACKAGE POST-CHECK FAILED: {issues}", file=sys.stderr)
                return 1

    print(f"Wrote {pdf_dest} ({pdf_dest.stat().st_size} bytes)")
    print(f"Wrote {zip_dest} ({zip_dest.stat().st_size} bytes, {len(files)} files under {TOP_DIR}/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
