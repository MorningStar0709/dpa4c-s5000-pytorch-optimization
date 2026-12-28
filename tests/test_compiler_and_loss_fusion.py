"""CPU unit tests for Inductor tiling, EnergyLoss fusion guard logic, and autotune seed.

Runs real train/f6/inductor_tiling.py, train/f6/loss_fusion.py (_block/_view/_prepare),
and train/f6/autotune_seed_install.py using self-written minimal stubs from
tests/stubs/minimal_modules.py. Triton kernels are never executed on CPU; tests
verify compiler configuration re-application, fail-closed eligibility filtering,
and seed manifest/installation integrity with filesystem writes mocked out.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.stubs.minimal_modules import (  # noqa: E402
    make_torch_stub,
    make_triton_stubs,
    patched_modules,
)

F6 = ROOT / "train" / "f6"


def make_inductor_stub_modules():
    torch = make_torch_stub()
    cfg = types.ModuleType("torch._inductor.config")
    cfg.max_fusion_size = 16
    cfg.triton = types.SimpleNamespace(
        max_tiles=4,
        prefer_nd_tiling=False,
        tile_reductions=False,
        persistent_reductions=False,
    )
    calls = []

    def orig_cfx(*a, **kw):
        calls.append("cfx")
        return "cfx-ok"

    cfx = types.ModuleType("torch._inductor.compile_fx")
    cfx.compile_fx = orig_cfx
    sched = types.ModuleType("torch._inductor.scheduler")

    class Scheduler:
        def __init__(self, *a, **kw):
            calls.append("Scheduler")

    sched.Scheduler = Scheduler
    ind = types.ModuleType("torch._inductor")
    ind.config = cfg
    ind.compile_fx = cfx
    ind.scheduler = sched
    torch._inductor = ind

    def stub_compile(*a, **kw):
        calls.append("torch.compile")
        return "compile-ok"

    torch.compile = stub_compile
    mods = {
        "torch": torch,
        "torch._inductor": ind,
        "torch._inductor.config": cfg,
        "torch._inductor.compile_fx": cfx,
        "torch._inductor.scheduler": sched,
    }
    return mods, cfg, cfx, sched, calls


class InductorTilingTests(unittest.TestCase):
    def test_disabled_env_leaves_config_and_entry_points_untouched(self):
        mods, cfg, cfx, sched, calls = make_inductor_stub_modules()
        orig_compile = mods["torch"].compile
        env_patch = mock.patch.dict(os.environ, {"DPA_INDUCTOR_TILING": "0"}, clear=False)
        with env_patch, patched_modules(mods):
            ns = {"__name__": "inductor_tiling_off", "__file__": str(F6 / "inductor_tiling.py")}
            exec(compile((F6 / "inductor_tiling.py").read_text(), ns["__file__"], "exec"), ns)
            self.assertFalse(ns["STATE"]["installed"])
            self.assertEqual(cfg.max_fusion_size, 16)
            self.assertIs(cfx.compile_fx, mods["torch._inductor.compile_fx"].compile_fx)
            self.assertFalse(getattr(cfx.compile_fx, "_inductor_tiling_wrapped", False))
            self.assertIs(mods["torch"].compile, orig_compile)

    def test_enabled_applies_all_config_keys_and_reapplies_at_three_sites(self):
        mods, cfg, cfx, sched, calls = make_inductor_stub_modules()
        with mock.patch.dict(os.environ, {"DPA_INDUCTOR_TILING": "1"}, clear=False), patched_modules(mods):
            ns = {"__name__": "inductor_tiling_on", "__file__": str(F6 / "inductor_tiling.py")}
            exec(compile((F6 / "inductor_tiling.py").read_text(), ns["__file__"], "exec"), ns)
            self.assertTrue(ns["STATE"]["installed"])
            self.assertEqual(ns["TILING_CONFIG"], {
                "max_fusion_size": 64,
                "triton.max_tiles": 2,
                "triton.prefer_nd_tiling": True,
                "triton.tile_reductions": True,
                "triton.persistent_reductions": True,
            })

            def reset_cfg():
                cfg.max_fusion_size = 16
                cfg.triton.max_tiles = 4
                cfg.triton.persistent_reductions = False

            reset_cfg()
            self.assertEqual(mods["torch"].compile("fn"), "compile-ok")
            self.assertEqual(cfg.max_fusion_size, 64)
            self.assertEqual(cfg.triton.max_tiles, 2)
            self.assertTrue(cfg.triton.persistent_reductions)

            reset_cfg()
            self.assertEqual(cfx.compile_fx(), "cfx-ok")
            self.assertEqual(cfg.max_fusion_size, 64)
            self.assertEqual(cfg.triton.max_tiles, 2)

            reset_cfg()
            sched.Scheduler()
            self.assertEqual(cfg.max_fusion_size, 64)
            self.assertTrue(cfg.triton.persistent_reductions)

            self.assertEqual(set(ns["STATE"]["sites"]), {"torch.compile", "compile_fx", "Scheduler"})
            applied_before = ns["STATE"]["applied"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(ns["install"]())
            self.assertEqual(ns["STATE"]["applied"], applied_before, "install is idempotent")


class FakeTensor:
    def __init__(self, shape, dtype="float64", device="musa:0", contig=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._contig = contig

    def numel(self):
        return math.prod(self.shape)

    def dim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self._contig

    def view(self, shape):
        return FakeTensor(tuple(shape), self.dtype, self.device, self._contig)


def make_loss(**overrides):
    attrs = dict(
        loss_func="mse",
        use_huber=False,
        relative_f=None,
        enable_atom_ener_coeff=False,
        intensive_ener_virial=False,
        symm_virial=False,
        has_e=True,
        has_f=True,
        has_v=False,
        has_ae=False,
        has_pf=False,
        has_gf=False,
        has_h=False,
    )
    attrs.update(overrides)
    return types.SimpleNamespace(**attrs)


def make_inputs(nf=2, nloc=4):
    model_dict = {
        "energy": FakeTensor((nf,)),
        "force": FakeTensor((nf, nloc, 3)),
        "mask": FakeTensor((nf, nloc), dtype="int64"),
    }
    label_dict = {
        "energy": FakeTensor((nf, 1)),
        "force": FakeTensor((nf, nloc, 3)),
    }
    return model_dict, label_dict


class LossFusionGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch = make_torch_stub()
        triton, tl = make_triton_stubs()
        cls.mods = {
            "torch": torch,
            "triton": triton,
            "triton.language": tl,
        }
        with patched_modules(cls.mods), mock.patch.dict(os.environ, {"DPA_LOSS_FUSION": "0"}, clear=False):
            cls.ns = {"__name__": "loss_fusion_under_test", "__file__": str(F6 / "loss_fusion.py")}
            exec(compile((F6 / "loss_fusion.py").read_text(encoding="utf-8"), cls.ns["__file__"], "exec"), cls.ns)
        cls.torch = torch

    def test_block_power_of_two_clamps(self):
        b = self.ns["_block"]
        for nloc, expected in ((1, 16), (15, 16), (16, 16), (17, 32), (33, 64), (200, 256), (256, 256), (1024, 256)):
            self.assertEqual(b(nloc), expected, f"nloc={nloc}")

    def test_view_semantics(self):
        v = self.ns["_view"]
        t = FakeTensor((4, 4))
        self.assertIs(v(t, (4, 4)), t)
        self.assertEqual(v(FakeTensor((16,)), (4, 4)).shape, (4, 4))
        self.assertIsNone(v(FakeTensor((16,), contig=False), (4, 4)))
        self.assertEqual(v(FakeTensor((1,)), (1, 1)).shape, (1, 1))
        self.assertIsNone(v(FakeTensor((1,)), (1, 4)))
        self.assertIsNone(v(FakeTensor((6,)), (4, 4)))

    def test_supported_rectangular_mse_returns_none_reason(self):
        md, ld = make_inputs(nf=2, nloc=4)
        reason, prepared = self.ns["_prepare"](make_loss(), md, ld, False)
        self.assertIsNone(reason)
        self.assertIsNotNone(prepared)
        self.assertEqual(len(prepared), 5)
        self.assertEqual(prepared[0].shape, (2, 1))
        self.assertEqual(prepared[1].shape, (2, 4, 3))

    def test_unsupported_configurations_fail_closed_with_exact_reasons(self):
        prepare = self.ns["_prepare"]
        cases = []
        md, ld = make_inputs()
        cases.append(("mae", md, ld, True, "mae"))
        cases.append(("loss_func", md, ld, False, "loss_func"))

        def with_loss(**kw):
            m, l = make_inputs()
            return m, l, make_loss(**kw)

        loss_cases = [
            ("loss_func", dict(loss_func="l2"), "loss_func"),
            ("huber", dict(use_huber=True), "huber"),
            ("relative_f", dict(relative_f=0.1), "relative_f"),
            ("flags_eac", dict(enable_atom_ener_coeff=True), "flags"),
            ("flags_ie", dict(intensive_ener_virial=True), "flags"),
            ("flags_sym", dict(symm_virial=True), "flags"),
            ("terms_no_e", dict(has_e=False), "terms"),
            ("terms_no_f", dict(has_f=False), "terms"),
            ("extra_v", dict(has_v=True), "extra_terms"),
            ("extra_h", dict(has_h=True), "extra_terms"),
        ]
        for name, kw, expected in loss_cases:
            m, l, loss = with_loss(**kw)
            r, prep = prepare(loss, m, l, False)
            self.assertEqual((r, prep), (expected, None), name)

        r, prep = prepare(make_loss(), *make_inputs(), True)
        self.assertEqual((r, prep), ("mae", None))
        r, prep = prepare(make_loss(**{"loss_func": "other"}), *make_inputs(), False)
        self.assertEqual((r, prep), ("loss_func", None))

        # Dictionary / tensor-level gates
        m, l = make_inputs()
        m_bad = dict(m, n_node=[4, 4])
        self.assertEqual(prepare(make_loss(), m_bad, l, False)[0], "ragged")

        l_bad = dict(l, frame_mask=FakeTensor((2, 1)))
        self.assertEqual(prepare(make_loss(), m, l_bad, False)[0], "frame_mask")

        m_nomask = dict(m)
        m_nomask.pop("mask")
        self.assertEqual(prepare(make_loss(), m_nomask, l, False)[0], "no_mask")

        m_noenergy = dict(m)
        m_noenergy.pop("energy")
        self.assertEqual(prepare(make_loss(), m_noenergy, l, False)[0], "labels")

        for bad_mask, tag in [
            (FakeTensor((2, 4), dtype="bool"), "bool dtype"),
            (FakeTensor((8,), dtype="int64"), "1d mask"),
            (FakeTensor((2, 4), dtype="int64", contig=False), "noncontig mask"),
            (FakeTensor((0, 4), dtype="int64"), "nf=0"),
        ]:
            self.assertEqual(prepare(make_loss(), dict(m, mask=bad_mask), l, False)[0], "mask", tag)

        self.assertEqual(prepare(make_loss(), dict(m, energy=FakeTensor((2,), dtype="float32")), l, False)[0], "dtype")
        self.assertEqual(prepare(make_loss(), dict(m, force=FakeTensor((2, 4, 3), device="cpu")), l, False)[0], "dtype")
        self.assertEqual(prepare(make_loss(), dict(m, energy=FakeTensor((6,))), l, False)[0], "shape")
        self.assertEqual(prepare(make_loss(), dict(m, force=FakeTensor((24,), contig=False)), l, False)[0], "shape")


class AutotuneSeedTests(unittest.TestCase):
    def test_manifest_sha256_integrity_for_all_615_files(self):
        seed_dir = F6 / "autotune_seed"
        manifest = json.loads((seed_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["kind"], "g06-autotune-seed/1")
        self.assertEqual(manifest["n_files"], 615)
        self.assertEqual(len(manifest["files"]), 615)

        disk_files = sorted(p.relative_to(seed_dir).as_posix() for p in seed_dir.rglob("*.best_config"))
        listed = sorted(entry["path"] for entry in manifest["files"])
        self.assertEqual(disk_files, listed, "manifest must list exactly the shipped .best_config files")

        total_bytes = 0
        for entry in manifest["files"]:
            p = seed_dir / entry["path"]
            raw = p.read_bytes()
            total_bytes += len(raw)
            self.assertEqual(len(raw), entry["bytes"], entry["path"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"], entry["path"])
            # Content audit: pure scalar tuning metadata, no model weights or home paths.
            text = raw.decode("utf-8")
            self.assertNotIn("/" + "home" + "/", text)
        self.assertEqual(total_bytes, manifest["total_bytes"])

    def test_install_gates_and_copy_behavior_with_mocked_writes(self):
        src_path = F6 / "autotune_seed_install.py"
        code = compile(src_path.read_text(encoding="utf-8"), str(src_path), "exec")

        with mock.patch.object(shutil, "copyfile") as cp_mock, mock.patch("os.makedirs") as mk_mock:
            # Top-level install() during exec runs with seed disabled -> zero writes.
            ns = {"__name__": "seed_test_off", "__file__": str(src_path)}
            with mock.patch.dict(os.environ, {"DPA_AUTOTUNE_SEED": "0"}, clear=False):
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(code, ns)
            cp_mock.assert_not_called()

            # Enabled but non-G06 -> no-op.
            with mock.patch.dict(os.environ, {"DPA_AUTOTUNE_SEED": "1", "G2_CASE": "A01"}, clear=False):
                with contextlib.redirect_stdout(io.StringIO()):
                    ns["install"]()
            cp_mock.assert_not_called()

            # Enabled on G06 -> copies all 615 .best_config files under cache root.
            with mock.patch.dict(os.environ, {"DPA_AUTOTUNE_SEED": "1", "G2_CASE": "G06"}, clear=False):
                with contextlib.redirect_stdout(io.StringIO()):
                    ns["install"]()
            self.assertEqual(cp_mock.call_count, 615)
            for call in cp_mock.call_args_list:
                dst = call.args[1]
                self.assertTrue(dst.startswith("/tmp/dpa-fast-cache-0/"), dst)
                self.assertTrue(dst.endswith(".best_config"), dst)
            self.assertTrue(mk_mock.called)

    def test_missing_seed_directory_fails_closed(self):
        src_path = F6 / "autotune_seed_install.py"
        code = compile(src_path.read_text(encoding="utf-8"), str(src_path), "exec")
        with tempfile.TemporaryDirectory() as td:
            fake_file = str(Path(td) / "autotune_seed_install.py")
            ns = {"__name__": "seed_test_missing", "__file__": fake_file}
            with mock.patch.dict(os.environ, {"DPA_AUTOTUNE_SEED": "0"}, clear=False):
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(code, ns)
            with mock.patch.dict(os.environ, {"DPA_AUTOTUNE_SEED": "1", "G2_CASE": "G06"}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "seed directory missing"):
                    with contextlib.redirect_stdout(io.StringIO()):
                        ns["install"]()


if __name__ == "__main__":
    unittest.main()
