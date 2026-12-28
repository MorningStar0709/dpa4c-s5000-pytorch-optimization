#!/usr/bin/env python3
"""Static redline self-check for the public image/Dockerfile (stdlib only).

Contract checked on the Dockerfile:
  - exactly one FROM instruction and it is the official locked t4-r4 baseline;
  - instruction whitelist is strictly {FROM, COPY}: no RUN, ENV, ADD, ENTRYPOINT,
    CMD, USER, WORKDIR, SHELL, HEALTHCHECK, STOPSIGNAL, ONBUILD, ARG, LABEL, etc.;
  - no LD_PRELOAD / sitecustomize / package-install / network fetch strings in
    active instruction text;
  - every COPY uses plain relative non-glob sources that exist inside the build
    context (no dangling COPY, no `..` escape, no absolute host source, no
    `--from=` multi-stage flag) and no redistributed official base/md script;
  - every COPY destination normalizes to a path under /opt/dpa-opt/;
  - fallback wrapper layout self-consistency (computed from COPY mappings using
    the scripts' real relative-path formulas): when `run_train_opt.sh` is copied,
    `F6_BUNDLE = dirname(wrapper)/../f6` must contain the copied `f6_inject.py`,
    and `/opt/dpa-opt/LICENSE-MIT` must be present for license attribution.

Usage:
  python3 scripts/check_image_redlines.py [DOCKERFILE] [--context DIR]
Default DOCKERFILE is image/Dockerfile and default context is the repository root.
Exit 0 = pass; exit 1 = findings printed to stdout.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import shlex
import sys
from pathlib import Path, PurePosixPath

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]

BASELINE_IMAGE = (
    "registry.dp.tech/dptech/dp/native/prod-4666715/4591218/"
    "dpa4-s5000-baseline:t4-r4-20261208"
)
OPT_DEST_PREFIX = "/opt/dpa-opt/"

ALLOWED_INSTRUCTIONS = {"FROM", "COPY"}
FORBIDDEN_TOKEN_IN_ARGS = (
    "ld_preload",
    "sitecustomize",
    "usercustomize",
    "pip install",
    "pip3 install",
    "apt-get",
    "apt install",
    "conda install",
    "npm install",
    "curl ",
    "wget ",
)
FORBIDDEN_COPY_SOURCE_NAMES = {"run_train_base.sh", "md.sh"}
FORBIDDEN_COPY_SOURCE_SUFFIXES = {".pt", ".pt2", ".so", ".mubin", ".mu"}


def _parse_instructions(text: str) -> list[tuple[int, str, str]]:
    """Return (line_no, INSTRUCTION, joined_args) with continuations merged."""
    out: list[tuple[int, str, str]] = []
    pending = ""
    start_line = 0
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not pending and (not stripped or stripped.startswith("#")):
            continue
        if not pending:
            start_line = line_no
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
            continue
        pending += stripped
        parts = pending.split(None, 1)
        keyword = parts[0].upper()
        args = parts[1] if len(parts) > 1 else ""
        out.append((start_line, keyword, args))
        pending = ""
    if pending:
        out.append((start_line, "<UNCLOSED>", pending))
    return out


def _check_copy_source_file(path: Path, label: str, findings: list[dict]) -> None:
    if path.name in FORBIDDEN_COPY_SOURCE_NAMES:
        findings.append({
            "code": "forbidden-copy-source",
            "message": f"COPY source must not include official/local script name {label}",
        })
    if path.suffix.lower() in FORBIDDEN_COPY_SOURCE_SUFFIXES:
        findings.append({
            "code": "forbidden-copy-source",
            "message": f"COPY source must not include binary/kernel payload {label}",
        })


def check_dockerfile(dockerfile: Path, context: Path) -> list[dict]:
    findings: list[dict] = []
    dockerfile = Path(dockerfile)
    context = Path(context).resolve()

    if not dockerfile.is_file():
        return [{"code": "missing-dockerfile", "message": f"Dockerfile not found: {dockerfile}"}]
    if not context.is_dir():
        return [{"code": "missing-context", "message": f"build context not found: {context}"}]

    try:
        text = dockerfile.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [{"code": "unreadable-dockerfile", "message": f"cannot read Dockerfile: {exc}"}]

    instructions = _parse_instructions(text)
    if not instructions:
        return [{"code": "empty-dockerfile", "message": "Dockerfile has no instructions"}]

    froms = [(ln, args) for ln, ins, args in instructions if ins == "FROM"]
    if len(froms) != 1:
        findings.append({
            "code": "from-count",
            "message": f"expected exactly 1 FROM instruction, got {len(froms)}",
        })
    if instructions[0][1] != "FROM":
        findings.append({
            "code": "first-instruction-not-from",
            "message": "first instruction must be FROM",
        })
    for ln, args in froms:
        ref = args.strip()
        if ref != BASELINE_IMAGE:
            findings.append({
                "code": "baseline-image-mismatch",
                "message": f"line {ln}: FROM must be exactly {BASELINE_IMAGE}, got {ref!r}",
            })

    ctx_root = context.resolve()
    mapped_image_files: dict[str, str] = {}  # image absolute file path -> context rel path
    for ln, ins, args in instructions:
        if ins not in ALLOWED_INSTRUCTIONS:
            findings.append({
                "code": f"forbidden-instruction:{ins}",
                "message": f"line {ln}: instruction {ins} is forbidden (only FROM and COPY allowed)",
            })
            continue

        low = args.lower()
        for token in FORBIDDEN_TOKEN_IN_ARGS:
            if token in low:
                findings.append({
                    "code": "content-redline",
                    "message": f"line {ln}: forbidden content token {token.strip()!r} in instruction",
                })

        if ins != "COPY":
            continue

        try:
            tokens = shlex.split(args, posix=True)
        except ValueError as exc:
            findings.append({
                "code": "copy-parse-error",
                "message": f"line {ln}: cannot parse COPY arguments: {exc}",
            })
            continue
        if len(tokens) < 2:
            findings.append({
                "code": "copy-arity",
                "message": f"line {ln}: COPY needs at least one source and one destination",
            })
            continue
        for tok in tokens:
            if tok.startswith("--"):
                findings.append({
                    "code": "copy-flag-forbidden",
                    "message": f"line {ln}: COPY flags are not allowed ({tok})",
                })

        dst = tokens[-1]
        dst_norm = posixpath.normpath(dst)
        if not dst.startswith("/") or not (
            dst_norm == "/opt/dpa-opt" or dst_norm.startswith(OPT_DEST_PREFIX)
        ):
            findings.append({
                "code": "dest-outside-opt-dpa-opt",
                "message": f"line {ln}: COPY destination {dst!r} must stay under {OPT_DEST_PREFIX}",
            })

        for src in tokens[:-1]:
            src_parts = PurePosixPath(src).parts
            if (
                not src
                or src.startswith("/")
                or ".." in src_parts
                or "://" in src
                or any(ch in src for ch in "*?[")
            ):
                findings.append({
                    "code": "invalid-copy-source",
                    "message": f"line {ln}: COPY source {src!r} must be a plain relative non-glob path inside context",
                })
                continue
            src_path = context / src
            if not src_path.exists():
                findings.append({
                    "code": "dangling-copy-source",
                    "message": f"line {ln}: COPY source does not exist in build context: {src!r}",
                })
                continue
            try:
                resolved = src_path.resolve()
                inside = resolved == ctx_root or resolved.is_relative_to(ctx_root)
            except OSError:
                inside = False
            if not inside:
                findings.append({
                    "code": "copy-source-outside-context",
                    "message": f"line {ln}: COPY source {src!r} resolves outside build context",
                })
                continue
            if src_path.is_symlink():
                findings.append({
                    "code": "symlink-copy-source",
                    "message": f"line {ln}: symlink COPY source {src!r} is not allowed",
                })
            if src_path.is_dir():
                for child in sorted(src_path.rglob("*")):
                    if child.is_file():
                        rel_child = child.relative_to(context).as_posix()
                        _check_copy_source_file(child, rel_child, findings)
                        inner_rel = child.relative_to(src_path).as_posix()
                        mapped_image_files[posixpath.join(dst_norm, inner_rel)] = rel_child
            else:
                _check_copy_source_file(src_path, src, findings)
                img_file = (
                    posixpath.join(dst_norm, posixpath.basename(src.rstrip("/")))
                    if dst.endswith("/")
                    else dst_norm
                )
                mapped_image_files[img_file] = (src_path.relative_to(context).as_posix())

    # Bundle relative-path formula checks (pure path arithmetic, no docker/bash):
    # run_train_opt.sh line 115: F6_BUNDLE="$SCRIPT_DIR/../f6"
    for w_img in sorted(p for p in mapped_image_files if posixpath.basename(p) == "run_train_opt.sh"):
        script_dir = posixpath.dirname(w_img)
        f6_bundle = posixpath.normpath(posixpath.join(script_dir, "..", "f6"))
        f6_probe = posixpath.join(f6_bundle, "f6_inject.py")
        if f6_probe not in mapped_image_files:
            findings.append({
                "code": "f6-bundle-path-mismatch",
                "message": (
                    f"wrapper at {w_img} resolves F6_BUNDLE to {f6_bundle} ($SCRIPT_DIR/../f6), "
                    f"but no COPY lands f6_inject.py at {f6_probe}"
                ),
            })
        if "/opt/dpa-opt/LICENSE-MIT" not in mapped_image_files:
            findings.append({
                "code": "license-mit-missing",
                "message": "fallback F6 payload scripts require MIT license text COPY'd to /opt/dpa-opt/LICENSE-MIT",
            })

    # run_train.sh delegation check when run_train.sh and wrapper share an image tree:
    # run_train.sh line 70 checks "${_entry_dir}/opt/run_train_opt.sh" before fallback.
    for entry_img in sorted(p for p in mapped_image_files if posixpath.basename(p) == "run_train.sh"):
        entry_dir = posixpath.dirname(entry_img)
        expected_opt = posixpath.join(entry_dir, "opt", "run_train_opt.sh")
        # Only enforce sibling-opt layout when wrapper is also inside this tree (or misplaced under entry_dir).
        sibling_or_misplaced = [
            w for w in mapped_image_files
            if posixpath.basename(w) == "run_train_opt.sh"
            and (w.startswith(entry_dir + "/") or posixpath.dirname(w) == entry_dir)
        ]
        if sibling_or_misplaced and expected_opt not in mapped_image_files:
            findings.append({
                "code": "entry-wrapper-delegation-mismatch",
                "message": (
                    f"run_train.sh at {entry_img} prefers {expected_opt} via ${{_entry_dir}}/opt/run_train_opt.sh, "
                    "which is not where its wrapper COPY lands"
                ),
            })

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static redline check for image/Dockerfile.")
    parser.add_argument("dockerfile", nargs="?", type=Path, default=ROOT / "image" / "Dockerfile")
    parser.add_argument("--context", type=Path, default=ROOT, help="Docker build context (default: repo root)")
    args = parser.parse_args(argv)

    findings = check_dockerfile(args.dockerfile, args.context)
    if findings:
        print(f"IMAGE REDLINE FAIL: {len(findings)} finding(s) in {args.dockerfile}")
        print(json.dumps(findings, indent=2))
        return 1
    print(
        f"IMAGE REDLINE PASS: {args.dockerfile} (FROM official t4-r4 baseline; COPY-only under /opt/dpa-opt/; no dangling COPY)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
