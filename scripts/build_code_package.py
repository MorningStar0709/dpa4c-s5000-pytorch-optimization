#!/usr/bin/env python3
"""Build the deterministic Zenodo Software code ZIP for v9af implementation code.

Output (`--out <path-to-zip>`) is a deterministic zip with all members under one
top-level directory `DPA4C_S5000_v9af_Code/` plus a `SHA256SUMS` manifest inside
that top-level directory (standard `sha256sum -c` format with paths relative to
the zip root).

Included content (repository-relative paths preserved inside TOP_DIR):
  - train/ (excluding any local official train/opt/run_train_base.sh)
  - infer/ (only infer/predict.sh; any local official infer/md.sh excluded)
  - image/ (Dockerfile and README.md)
  - tests/ (Python sources only; no __pycache__ or .pyc)
  - scripts/ (public Python scripts)
  - provenance/ (PROVENANCE.md and the historical submission manifest)
  - root files: README.md, README.zh.md, LICENSE, LICENSE-MIT, LICENSE-CC-BY-4.0,
    NOTICE.md, Makefile

Excluded: .git* metadata, data/, report/ LaTeX sources, report.pdf, number_audit.md,
application/, tools/, run_train_base.sh, md.sh, model checkpoints / .pt / .so /
.mubin files. Report PDF (report.pdf, renamed to Zhang_DPA4C_S5000_PyTorch_Report.pdf
on upload) is uploaded as a separate second file on the Zenodo Software record.

Determinism: fixed timestamp (2026-12-28 00:00:00), sorted member order, explicit
Unix permission bits, ZIP_DEFLATED level 9. Two runs over identical inputs produce
byte-identical ZIPs. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
TOP_DIR = "DPA4C_S5000_v9af_Code"
ZIP_DATE_TIME = (2026, 12, 28, 0, 0, 0)
MANIFEST_NAME = "SHA256SUMS"

INCLUDE_DIRS = ("train", "infer", "image", "tests", "scripts", "provenance")
INCLUDE_SUFFIXES_BY_DIR = {
    "train": {".py", ".sh", ".json", ".npz", ".best_config"},
    "infer": {".sh"},
    "image": {".md"},  # plus exact Dockerfile below
    "tests": {".py", ".md"},
    "scripts": {".py"},
    "provenance": {".md", ".sha256"},
}
ROOT_FILES = [
    "Makefile",
    "README.md",
    "README.zh.md",
    "LICENSE",
    "LICENSE-MIT",
    "LICENSE-CC-BY-4.0",
    "NOTICE.md",
]

EXCLUDED_FILENAMES = {"run_train_base.sh", "md.sh", ".gitignore", ".gitattributes", ".dockerignore"}
EXCLUDED_PARTS = {".git", "__pycache__", ".venv", "build", "dist", "application", "tools", "runs", "vendor"}


def load_safety_module(root: Path):
    spec = importlib.util.spec_from_file_location(
        "check_public_safety", root / "scripts" / "check_public_safety.py"
    )
    if spec is None or spec.loader is None:
        raise SystemExit("ERROR: cannot load scripts/check_public_safety.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect_files(root: Path) -> list[Path]:
    root = root.resolve()
    required = [
        "train/run_train.sh",
        "train/opt/run_train_opt.sh",
        "infer/predict.sh",
        "image/Dockerfile",
        "image/README.md",
        "tests/test_audit_numbers.py",
        "scripts/audit_numbers.py",
        "scripts/check_public_safety.py",
        "scripts/build_code_package.py",
        "scripts/check_image_redlines.py",
        "provenance/PROVENANCE.md",
        "provenance/submission-173827.manifest.sha256",
    ] + ROOT_FILES
    missing = [rel for rel in required if not (root / rel).is_file()]
    if missing:
        raise SystemExit(f"ERROR: required code-package files missing: {missing}")

    chosen: dict[str, Path] = {}
    for drel in INCLUDE_DIRS:
        base = root / drel
        if not base.is_dir():
            raise SystemExit(f"ERROR: required directory missing: {drel}/")
        suffixes = INCLUDE_SUFFIXES_BY_DIR[drel]
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            rel_str = rel.as_posix()
            if any(part in EXCLUDED_PARTS or part.startswith(".git") for part in rel.parts):
                continue
            if any(part in ("train_opt", "train_opt_exp") for part in rel.parts[:-1]):
                continue
            if p.name in EXCLUDED_FILENAMES:
                continue
            if p.suffix == ".pyc" or p.suffix == ".pyo":
                continue
            if drel == "image":
                if p.name != "Dockerfile" and p.suffix.lower() not in suffixes:
                    continue
            elif p.suffix.lower() not in suffixes:
                continue
            chosen[rel_str] = p

    for rel in ROOT_FILES:
        chosen[rel] = root / rel
    return [chosen[k] for k in sorted(chosen)]


def _zip_info(arcname: str, mode: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(arcname, date_time=ZIP_DATE_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3  # Unix
    info.external_attr = (0o100000 | mode) << 16
    return info


def build_zip(root: Path, out_path: Path) -> tuple[int, str]:
    root = root.resolve()
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    safety = load_safety_module(root)
    files = collect_files(root)

    # Pre-flight public-safety and redistribution checks on candidate bytes.
    problems: list[str] = []
    payloads: dict[str, tuple[bytes, int]] = {}
    for p in files:
        rel = p.relative_to(root).as_posix()
        raw = p.read_bytes()
        for issue in safety.find_issues_for_bytes(raw, rel, suffix_hint=p.suffix):
            problems.append(issue)
        mode = 0o755 if (p.stat().st_mode & 0o111) else 0o644
        payloads[rel] = (raw, mode)
    if problems:
        print("CODE PACKAGE ABORTED: public-safety problems in candidate files:", file=sys.stderr)
        for item in problems:
            print("  " + item, file=sys.stderr)
        raise SystemExit(1)

    manifest_lines = []
    for rel in sorted(payloads):
        raw = payloads[rel][0]
        sha = hashlib.sha256(raw).hexdigest()
        manifest_lines.append(f"{sha}  {TOP_DIR}/{rel}")
    manifest_bytes = ("\n".join(manifest_lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in sorted(payloads):
            raw, mode = payloads[rel]
            zf.writestr(_zip_info(f"{TOP_DIR}/{rel}", mode), raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        zf.writestr(_zip_info(f"{TOP_DIR}/{MANIFEST_NAME}", 0o644), manifest_bytes, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

    # Post-write verification: CRC, manifest consistency, safety, and forbidden paths.
    with zipfile.ZipFile(out_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise SystemExit(f"ERROR: CRC failure on member {bad}")
        names = zf.namelist()
        prefix = TOP_DIR + "/"
        if not all(n.startswith(prefix) for n in names):
            raise SystemExit("ERROR: archive member outside top-level directory")
        manifest_member = prefix + MANIFEST_NAME
        expected_members = {prefix + rel for rel in payloads}
        if set(names) - {manifest_member} != expected_members or len(names) != len(expected_members) + 1:
            raise SystemExit("ERROR: archive member set does not match manifest plan")
        recorded: dict[str, str] = {}
        for line in zf.read(manifest_member).decode("utf-8").splitlines():
            sha, mpath = line.split("  ", 1)
            recorded[mpath] = sha
        if set(recorded) != expected_members:
            raise SystemExit("ERROR: SHA256SUMS path set mismatch")
        for mpath, sha in recorded.items():
            raw = zf.read(mpath)
            if hashlib.sha256(raw).hexdigest() != sha:
                raise SystemExit(f"ERROR: SHA256SUMS hash mismatch for {mpath}")
            rel = mpath[len(prefix):]
            for issue in safety.find_issues_for_bytes(raw, rel, suffix_hint=Path(rel).suffix):
                print(f"ERROR: post-check safety failure: {issue}", file=sys.stderr)
                raise SystemExit(1)
        for forbidden in ("data/", "report/", ".git", "__pycache__", ".pyc"):
            if any(forbidden in n for n in names):
                raise SystemExit(f"ERROR: forbidden substring {forbidden!r} in archive member")

    zip_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return len(payloads), zip_sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic v9af code Software ZIP.")
    parser.add_argument("--out", type=Path, required=True, help="Output ZIP file path")
    parser.add_argument("--root", type=Path, default=ROOT, help="Source repository root")
    args = parser.parse_args(argv)

    n_files, zip_sha = build_zip(args.root, args.out)
    out_abs = args.out.resolve()
    print(
        f"Wrote {out_abs} ({out_abs.stat().st_size} bytes, {n_files} files under {TOP_DIR}/, sha256={zip_sha})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
