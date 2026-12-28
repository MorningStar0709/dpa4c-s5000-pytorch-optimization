"""Unit tests for scripts/check_image_redlines.py (positive and negative fixtures)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_image_redlines.py"
DOCKERFILE = ROOT / "image" / "Dockerfile"

spec = importlib.util.spec_from_file_location("check_image_redlines_under_test", SCRIPT)
cir = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cir)

BASE = cir.BASELINE_IMAGE


def run_cli(dockerfile: Path, context: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), str(dockerfile), "--context", str(context)],
        capture_output=True,
        text=True,
        timeout=30,
    )


def make_fixture_context(tmp: Path, body: str, extra_files: dict[str, str] | None = None) -> tuple[Path, Path]:
    ctx = tmp / "ctx"
    (ctx / "train" / "opt").mkdir(parents=True, exist_ok=True)
    (ctx / "train" / "run_train.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (ctx / "train" / "opt" / "run_train_opt.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    for rel, content in (extra_files or {}).items():
        p = ctx / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    df = tmp / "Dockerfile"
    df.write_text(body, encoding="utf-8")
    return df, ctx


class ImageRedlineTests(unittest.TestCase):
    def test_repo_dockerfile_passes_cli_and_library(self):
        proc = run_cli(DOCKERFILE, ROOT)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("IMAGE REDLINE PASS", proc.stdout)
        self.assertEqual(cir.check_dockerfile(DOCKERFILE, ROOT), [])

        # Acceptance argv form without --context also passes from repo root.
        proc2 = subprocess.run(
            [sys.executable, "-B", "scripts/check_image_redlines.py", "image/Dockerfile"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stdout + proc2.stderr)

    def _make_context(self, tmp: Path, body: str, extra_files: dict[str, str] | None = None) -> tuple[Path, Path]:
        return make_fixture_context(tmp, body, extra_files)

    def test_clean_minimal_fixture_passes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            df, ctx = self._make_context(
                tmp, f"FROM {BASE}\nCOPY train/run_train.sh /opt/dpa-opt/train/run_train.sh\n"
            )
            proc = run_cli(df, ctx)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_negative_redline_cases_all_blocked(self):
        cases = [
            (
                "dangling_copy",
                f"FROM {BASE}\nCOPY train/missing.py /opt/dpa-opt/train/missing.py\n",
                "dangling-copy-source",
            ),
            (
                "run_instruction",
                f"FROM {BASE}\nRUN echo hello\n",
                "forbidden-instruction:RUN",
            ),
            (
                "run_pip_install",
                f"FROM {BASE}\nRUN pip install foo\n",
                "forbidden-instruction:RUN",
            ),
            (
                "env_ld_preload",
                f"FROM {BASE}\nENV LD_PRELOAD=/tmp/evil.so\n",
                "forbidden-instruction:ENV",
            ),
            (
                "env_opt_switch",
                f"FROM {BASE}\nENV DPA_TRAIN_F6=1\n",
                "forbidden-instruction:ENV",
            ),
            (
                "dest_system_path",
                f"FROM {BASE}\nCOPY train/run_train.sh /usr/local/bin/run_train.sh\n",
                "dest-outside-opt-dpa-opt",
            ),
            (
                "dest_dotdot_escape",
                f"FROM {BASE}\nCOPY train/run_train.sh /opt/dpa-opt/../etc/passwd\n",
                "dest-outside-opt-dpa-opt",
            ),
            (
                "source_traversal",
                f"FROM {BASE}\nCOPY ../outside.txt /opt/dpa-opt/train/x\n",
                "invalid-copy-source",
            ),
            (
                "source_absolute",
                f"FROM {BASE}\nCOPY /etc/hosts /opt/dpa-opt/train/hosts\n",
                "invalid-copy-source",
            ),
            (
                "wrong_base_image",
                "FROM ubuntu:24.04\nCOPY train/run_train.sh /opt/dpa-opt/train/run_train.sh\n",
                "baseline-image-mismatch",
            ),
            (
                "entrypoint_override",
                f"FROM {BASE}\nENTRYPOINT [\"/bin/bash\"]\n",
                "forbidden-instruction:ENTRYPOINT",
            ),
            (
                "cmd_override",
                f"FROM {BASE}\nCMD [\"bash\"]\n",
                "forbidden-instruction:CMD",
            ),
            (
                "multi_stage_from_flag",
                f"FROM {BASE}\nCOPY --from=0 train/run_train.sh /opt/dpa-opt/train/run_train.sh\n",
                "copy-flag-forbidden",
            ),
            (
                "add_instruction",
                f"FROM {BASE}\nADD train/run_train.sh /opt/dpa-opt/train/run_train.sh\n",
                "forbidden-instruction:ADD",
            ),
            (
                "workdir_instruction",
                f"FROM {BASE}\nWORKDIR /opt/dpa-opt\n",
                "forbidden-instruction:WORKDIR",
            ),
        ]
        for name, content, expected_code in cases:
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as td:
                    tmp = Path(td)
                    df, ctx = self._make_context(tmp, content)
                    proc = run_cli(df, ctx)
                    self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                    self.assertIn("IMAGE REDLINE FAIL", proc.stdout)
                    self.assertIn(expected_code, proc.stdout)

    def test_official_scripts_cannot_be_copied_even_indirectly(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "c1"
            # Official filename inside a directory COPY source is caught by directory walk.
            df, ctx = self._make_context(
                tmp,
                f"FROM {BASE}\nCOPY train/ /opt/dpa-opt/train/\n",
                extra_files={"train/opt/run_train_base.sh": "#!/usr/bin/env bash\n"},
            )
            proc = run_cli(df, ctx)
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("forbidden-copy-source", proc.stdout)

            df2, ctx2 = self._make_context(
                Path(td) / "c2",
                f"FROM {BASE}\nCOPY infer/md.sh /opt/dpa-opt/infer/md.sh\n",
                extra_files={"infer/md.sh": "#!/usr/bin/env bash\n"},
            )
            proc2 = run_cli(df2, ctx2)
            self.assertEqual(proc2.returncode, 1)
            self.assertIn("forbidden-copy-source", proc2.stdout)


def dockerignore_matches(rel: str, patterns: list[str]) -> bool:
    """Conservative .dockerignore matcher (standard segment and dir-prefix rules).

    Matches rel (repo-relative POSIX path) if any pattern (or parent dir pattern)
    matches rel or any of its path segments/prefixes. Deliberately errs on the side
    of matching so a passing test proves COPY sources are never excluded.
    """
    import fnmatch
    clean_patterns = []
    for raw in patterns:
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("!"):
            continue
        s = s.strip("/")
        if s:
            clean_patterns.append(s)
    rel_clean = rel.strip("/")
    segs = rel_clean.split("/")
    prefixes = ["/".join(segs[:i]) for i in range(1, len(segs) + 1)]
    for pat in clean_patterns:
        for cand in prefixes:
            if "/" in pat:
                if fnmatch.fnmatchcase(cand, pat) or cand == pat or cand.startswith(pat + "/"):
                    return True
            else:
                if fnmatch.fnmatchcase(cand, pat) or fnmatch.fnmatchcase(cand.split("/")[-1], pat):
                    return True
    return False


def mapped_image_file_set() -> dict[str, str]:
    """Parse real Dockerfile COPYs and return {image_abs_file_path: context_rel_path}."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    out: dict[str, str] = {}
    import posixpath
    for _ln, ins, args in cir._parse_instructions(text):
        if ins != "COPY":
            continue
        toks = args.split()
        dst = posixpath.normpath(toks[-1])
        for src in toks[:-1]:
            src_clean = src.rstrip("/")
            p = ROOT / src_clean
            self_test_dir = p.is_dir()
            if self_test_dir:
                for child in sorted(p.rglob("*")):
                    if child.is_file():
                        inner = child.relative_to(p).as_posix()
                        out[posixpath.join(dst, inner)] = child.relative_to(ROOT).as_posix()
            else:
                img = posixpath.join(dst, src_clean.split("/")[-1]) if dst.endswith("/") else dst
                # dst was normpath'd (trailing slash stripped); use raw dst check:
                raw_dst = toks[-1]
                if raw_dst.endswith("/"):
                    img = posixpath.join(dst, src_clean.split("/")[-1])
                else:
                    img = dst
                out[img] = p.relative_to(ROOT).as_posix()
    return out


class BundleLayoutAndDockerignoreTests(unittest.TestCase):
    @staticmethod
    def _make_context(tmp, body, extra_files=None):
        return make_fixture_context(tmp, body, extra_files)

    def test_copy_layout_resolves_entry_and_f6_bundle_formulas(self):
        import posixpath
        mapping = mapped_image_file_set()

        # Exact recommended bundle-mirror destinations.
        self.assertEqual(mapping.get("/opt/dpa-opt/train/run_train.sh"), "train/run_train.sh")
        self.assertEqual(mapping.get("/opt/dpa-opt/train/opt/run_train_opt.sh"), "train/opt/run_train_opt.sh")
        self.assertEqual(mapping.get("/opt/dpa-opt/LICENSE-MIT"), "LICENSE-MIT")

        # Formula 1: run_train.sh lines 69-89 (_entry_dir, sibling opt/, handoff DPA_OPT_TRAIN_DIR).
        run_train_img = next(p for p, src in mapping.items() if src == "train/run_train.sh")
        entry_dir = posixpath.dirname(run_train_img)
        sibling_opt_wrapper = posixpath.join(entry_dir, "opt", "run_train_opt.sh")
        self.assertIn(sibling_opt_wrapper, mapping, "run_train.sh ${_entry_dir}/opt/run_train_opt.sh must exist")
        self.assertEqual(mapping[sibling_opt_wrapper], "train/opt/run_train_opt.sh")
        # Also verify explicit fallback DPA_OPT_TRAIN_DIR documented in image/README points to wrapper dir.
        explicit_opt_train_dir = posixpath.dirname(sibling_opt_wrapper)
        self.assertIn(posixpath.join(explicit_opt_train_dir, "run_train_opt.sh"), mapping)
        self.assertIn(explicit_opt_train_dir, (ROOT / "image" / "README.md").read_text(encoding="utf-8"))

        # Formula 2: run_train_opt.sh SCRIPT_DIR and F6_BUNDLE="$SCRIPT_DIR/../f6" (line 115).
        script_dir = posixpath.dirname(sibling_opt_wrapper)
        f6_bundle = posixpath.normpath(posixpath.join(script_dir, "..", "f6"))
        self.assertEqual(f6_bundle, "/opt/dpa-opt/train/f6")
        for f6_file in sorted((ROOT / "train" / "f6").rglob("*")):
            if f6_file.is_file():
                rel_in_f6 = f6_file.relative_to(ROOT / "train" / "f6").as_posix()
                expected_img = posixpath.join(f6_bundle, rel_in_f6)
                self.assertEqual(mapping.get(expected_img), f"train/f6/{rel_in_f6}", expected_img)

        # BASE_SCRIPT candidates from run_train_opt.sh lines 38-48 resolve cleanly.
        base_candidates = [
            posixpath.join(explicit_opt_train_dir, "run_train_base.sh"),
            posixpath.join(script_dir, "run_train_base.sh"),
            posixpath.normpath(posixpath.join(script_dir, "..", "run_train_base.sh")),
        ]
        self.assertEqual(base_candidates[0], "/opt/dpa-opt/train/opt/run_train_base.sh")
        self.assertTrue(all(not p.endswith("/../run_train_base.sh") for p in base_candidates))

    def test_old_misaligned_layout_is_caught_by_redline_checker(self):
        # Old broken layout: wrapper directly under /opt/dpa-opt/train/run_train_opt.sh
        # while f6 sits at /opt/dpa-opt/train/f6 -> F6_BUNDLE would be /opt/dpa-opt/f6.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            df, ctx = self._make_context(
                tmp,
                (
                    f"FROM {BASE}\n"
                    "COPY train/run_train.sh /opt/dpa-opt/train/run_train.sh\n"
                    "COPY train/opt/run_train_opt.sh /opt/dpa-opt/train/run_train_opt.sh\n"
                    "COPY train/f6/ /opt/dpa-opt/train/f6/\n"
                    "COPY LICENSE-MIT /opt/dpa-opt/LICENSE-MIT\n"
                ),
                extra_files={"train/f6/f6_inject.py": "# fixture\n", "LICENSE-MIT": "MIT license text\n"},
            )
            codes = [f["code"] for f in cir.check_dockerfile(df, ctx)]
            self.assertNotIn("dangling-copy-source", codes, codes)
            self.assertIn("f6-bundle-path-mismatch", codes)
            self.assertIn("entry-wrapper-delegation-mismatch", codes)
            self.assertNotIn("license-mit-missing", codes)

        # Wrapper without LICENSE-MIT COPY is also rejected.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            df, ctx = self._make_context(
                tmp,
                (
                    f"FROM {BASE}\n"
                    "COPY train/opt/run_train_opt.sh /opt/dpa-opt/train/opt/run_train_opt.sh\n"
                    "COPY train/f6/ /opt/dpa-opt/train/f6/\n"
                ),
                extra_files={"train/f6/f6_inject.py": "# fixture\n"},
            )
            codes = [f["code"] for f in cir.check_dockerfile(df, ctx)]
            self.assertIn("license-mit-missing", codes)
            self.assertNotIn("f6-bundle-path-mismatch", codes)

    def test_dockerignore_allows_all_copy_sources_and_blocks_sensitive_paths(self):
        di_path = ROOT / ".dockerignore"
        if di_path.is_file():
            patterns = di_path.read_text(encoding="utf-8").splitlines()
            self.assertFalse(dockerignore_matches("LICENSE-MIT", patterns))
            self.assertTrue(dockerignore_matches("LICENSE", patterns))
            self.assertTrue(dockerignore_matches("LICENSE-CC-BY-4.0", patterns))
            self.assertTrue(dockerignore_matches("train/opt/run_train_base.sh", patterns))
            self.assertTrue(dockerignore_matches("infer/md.sh", patterns))

            for forbidden_rel in (
                "application/A01/x.json",
                "runs/exp/a.json",
                "tools/dpa/train_opt/a.py",
                "train_opt/a.py",
                "train_opt_exp/b.py",
                "tests/vendor/official/x.py",
                "playground-arm.zip",
                "agent_trace.jsonl",
                "dpa-mtt-s5000-400f6b3d/data/a",
                "docs/whitebox/a.md",
                "vendor/x/y",
                "presubmit-gate",
            ):
                self.assertTrue(dockerignore_matches(forbidden_rel, patterns), forbidden_rel)

        # Every Dockerfile COPY source (and all files inside dir COPY sources) survives .dockerignore
        # (when .dockerignore is present; code Software ZIP omits dotfiles).
        mapping = mapped_image_file_set()
        self.assertTrue(mapping)
        if di_path.is_file():
            for src_rel in mapping.values():
                self.assertFalse(dockerignore_matches(src_rel, patterns), f"COPY source excluded by .dockerignore: {src_rel}")
            for dir_src in ("train/recipes", "train/f6"):
                for f in (ROOT / dir_src).rglob("*"):
                    if f.is_file():
                        self.assertFalse(dockerignore_matches(f.relative_to(ROOT).as_posix(), patterns), str(f))


class MakefileAuditConditionalTests(unittest.TestCase):
    def test_make_n_audit_includes_image_check_only_when_dockerfile_present(self):
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        for has_image, expect_image_check in ((True, True), (False, False)):
            with self.subTest(has_image=has_image), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "Makefile").write_text(makefile, encoding="utf-8")
                if has_image:
                    (root / "image").mkdir()
                    (root / "image" / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                proc = subprocess.run(
                    ["make", "-n", "audit"],
                    cwd=str(root), capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("scripts/audit_numbers.py", proc.stdout)
                self.assertEqual(
                    "check_image_redlines.py" in proc.stdout,
                    expect_image_check,
                    proc.stdout,
                )


if __name__ == "__main__":
    unittest.main()
