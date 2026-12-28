#!/usr/bin/env python3
"""Public-safety scanner for the companion repository.

Generic regex rules catch internal absolute paths, worktree paths, session/context
IDs, API tokens, public personal free-mail addresses, and CJK ideographs.

`README.zh.md` is the Chinese-language README, so CJK ideographs are allowed in that
one file and nowhere else: every other file in the repository and in the published
archive must stay CJK-free. `scripts/build_zenodo_package.py` scans archive member
paths, so the file is recognized in both spellings (`README.zh.md` and
`<archive top dir>/README.zh.md`). No other rule is relaxed for it.

Platform-specific names, chat domains, personal email prefixes, and local account
names are checked ONLY as precomputed SHA-256 digests of normalized lowercase
tokens (never stored as plaintext or concatenated plaintext in this script), so
the scanner source itself cannot be reversed to recover those strings.

Usable as a CLI (`python3 scripts/check_public_safety.py [root]`) and as a library
(`find_issues_in_text(text, rel_path, extra_forbidden_hashes=None)`).
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".git", "build", "__pycache__", ".venv", "dist"}
BINARY_SUFFIXES = {
    ".pdf", ".png", ".jpg", ".jpeg", ".zip", ".gz", ".pyc", ".pyo",
    ".aux", ".log", ".out", ".toc", ".bbl", ".blg", ".bcf", ".fls",
}

# Precomputed SHA-256 hex digests (64 lowercase hex chars) of lowercase sensitive
# tokens. Matching hashes tokens extracted from text, lowercased, including
# dotted-domain labels and dot-suffixes so subdomains and case changes are caught.
FORBIDDEN_TOKEN_SHA256 = frozenset({
    "5ed0d740eb0d2ce6914f0f31415d8fc512dcaa579ff541bcc922459cde90e512",
    "6a334d4591f57be51388540642b9e55880656d469fa379ce382dd694b20d3080",
    "99ad7cddd1136443b0db1f1f6b92a1551a4fb7da677ba5e9de0a4b8e26768686",
    "9a524f3570b7320080b0c8851e56fc2ff6d858d9fb94b7178c16397630837061",
    "a13376e80409b1f2eccbeed6755441578e6fb90c338d21afd1021d2279c9106a",
    "bbe1b2c524c2f5421578a36d13cfb9bf22b361ad8b2b38defadf399ce2fccc7b",
    "c8916e65e41f2329f406c41d03899e5eaaf2990e3f721689e4cbbe2f1e0864f9",
    "e7eca62ed935b3c46f3a42c0a6f735ca5af99e16c664a3ba97ec6c621529d3c1",
})

# Generic structural regexes (no personal identifiers or platform names).
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("internal home path", re.compile(re.escape("/" + "home" + "/"))),
    ("macOS user path", re.compile(re.escape("/" + "Users" + "/"))),
    ("internal worktree path", re.compile(re.escape("." + "worktrees/"))),
    ("session id prefix", re.compile("ses" + r"_[A-Za-z0-9]{4,}")),
    ("context/session token", re.compile(r"(?<![A-Za-z0-9_])" + "oc" + r"_[A-Za-z0-9]{4,}")),
    ("token ghp", re.compile("ghp" + r"_[A-Za-z0-9]{16,}")),
    ("token gho", re.compile("gho" + r"_[A-Za-z0-9]{16,}")),
    ("token github_pat", re.compile("github" + r"_pat_[A-Za-z0-9_]{16,}")),
    ("token sk", re.compile(r"(?<![A-Za-z0-9])" + "sk" + r"-[A-Za-z0-9]{20,}")),
    ("CJK ideograph", re.compile("[\u4e00-\u9fff]")),
    (
        "public personal free-mail address",
        re.compile(
            r"[A-Za-z0-9._%+-]+@"
            r"(?:gmail|outlook|hotmail|live|yahoo|icloud|me|aol|qq|163|126|sina|protonmail)"
            r"\.(?:com|cn|net)\b",
            re.IGNORECASE,
        ),
    ),
]

# This companion is distributed via its Zenodo record, not a separate repository.
INTERNAL_COMPANION_GITHUB = re.compile(r"github\.com/[^\s)\]]*/DPA-public-companion")

# README.zh.md is the Chinese-language README and is the only file allowed to contain
# CJK ideographs. The packaging script passes archive member paths, so the same file
# also appears as `<archive top dir>/README.zh.md`; both spellings are recognized and
# nothing else is exempted.
CJK_ALLOWED_PATHS = frozenset({"README.zh.md", "DPA4C_S5000_PyTorch_Source/README.zh.md"})

TOKEN_CANDIDATE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def line_candidate_hashes(line: str) -> set[str]:
    """Compute SHA-256 hex digests for lowercase candidate tokens on one line.

    Includes full tokens, every dotted label, and every trailing dot-suffix, so
    a token embedded in a domain or URL is still matched by its digest.
    """
    hashes: set[str] = set()
    for m in TOKEN_CANDIDATE_RE.finditer(line):
        tok = m.group(0).lower()
        variants = {tok}
        if "." in tok:
            parts = tok.split(".")
            for i in range(len(parts)):
                variants.add(".".join(parts[i:]))
            variants.update(p for p in parts if p)
        for v in variants:
            if v:
                hashes.add(hashlib.sha256(v.encode("utf-8")).hexdigest())
    return hashes


def is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_SUFFIXES:
        return True
    try:
        chunk = path.read_bytes()[:4096]
    except OSError:
        return True
    return b"\x00" in chunk


def iter_text_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if is_binary_file(p):
            continue
        out.append(p)
    return out


def find_issues_in_text(
    text: str,
    rel_path: str,
    extra_forbidden_hashes=None,
) -> list[str]:
    """Return a list of human-readable issues in `text` (empty when clean).

    `extra_forbidden_hashes` is an optional iterable of SHA-256 hex digests to
    treat as forbidden in addition to FORBIDDEN_TOKEN_SHA256 (used by tests with
    freshly generated random tokens).
    """
    issues: list[str] = []
    lines = text.splitlines()
    target_hashes = set(FORBIDDEN_TOKEN_SHA256)
    if extra_forbidden_hashes is not None:
        target_hashes.update(str(h).lower() for h in extra_forbidden_hashes)
    cjk_allowed = rel_path.replace("\\", "/") in CJK_ALLOWED_PATHS

    for line_no, line in enumerate(lines, start=1):
        for label, pat in FORBIDDEN_PATTERNS:
            if cjk_allowed and label == "CJK ideograph":
                continue
            for m in pat.finditer(line):
                issues.append(f"{rel_path}:{line_no}: [{label}] {m.group(0)[:40]}")
        for m in INTERNAL_COMPANION_GITHUB.finditer(line):
            issues.append(f"{rel_path}:{line_no}: [nonexistent companion GitHub URL] {m.group(0)}")
        if target_hashes and (line_candidate_hashes(line) & target_hashes):
            issues.append(
                f"{rel_path}:{line_no}: [sensitive token SHA-256 match] (token withheld from log)"
            )
    return issues


def scan_tree(root: Path, extra_forbidden_hashes=None) -> tuple[list[str], int]:
    root = Path(root).resolve()
    issues: list[str] = []
    files = iter_text_files(root)
    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel.endswith(".mu") or rel.startswith("docs/reference/") or "/docs/reference/" in f"/{rel}":
            issues.append(f"{rel}:1: [third-party snapshot or device kernel file present]")
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            issues.append(f"{rel}:1: [non-UTF-8 non-binary text file]")
            continue
        issues.extend(find_issues_in_text(text, rel, extra_forbidden_hashes=extra_forbidden_hashes))

    forbidden_rel_ext = {".mu"}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if rel.suffix.lower() in forbidden_rel_ext:
            rstr = rel.as_posix()
            msg = f"{rstr}:1: [hand-written device kernel source must not be distributed]"
            if msg not in issues and not any(s.startswith(rstr + ":") for s in issues):
                issues.append(msg)
    return issues, len(files)


def main() -> int:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT
    issues, n_files = scan_tree(root)
    if issues:
        print(f"PUBLIC SAFETY FAIL: {len(issues)} issue(s) across {n_files} text files")
        for item in issues:
            print("  " + item)
        return 1
    print(
        f"PUBLIC SAFETY PASS: 0 issues across {n_files} scanned text files "
        "(CJK=0 except README.zh.md, no internal paths, no tokens, no hashed sensitive tokens)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
