"""CPU unit tests for train/f6/h1b_frameid_a08.py FrameIdSampler.

Uses a minimal self-written numpy stub (tests/stubs/minimal_modules.py) supplying
only np.asarray for 1-D lists; h1b_frameid_a08.py uses no other numpy attribute.
All reader/data-system doubles are constructed below from simple namespaces.
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.stubs.minimal_modules import make_numpy_minimal_stub, patched_modules  # noqa: E402

FID_PATH = ROOT / "train" / "f6" / "h1b_frameid_a08.py"


def load_frameid():
    ns = {"__name__": "h1b_frameid_a08_under_test", "__file__": str(FID_PATH)}
    exec(compile(FID_PATH.read_text(encoding="utf-8"), str(FID_PATH), "exec"), ns)
    return ns["FrameIdSampler"]


def make_sub(*, dirs=None, numb_set=1, modifier=None, data_dict=None, set_count=1, iterator=0, with_hooks=True):
    orig_calls = []

    def _get_subdata(data, idx=None):
        orig_calls.append(("subdata", idx))
        return {"native": True, "idx": idx}

    def _load_set(set_name):
        orig_calls.append(("load", set_name))
        return f"native-set:{set_name}"

    sub = types.SimpleNamespace(
        dirs=list(dirs if dirs is not None else ["set.000"]),
        modifier=modifier,
        data_dict=dict(data_dict or {}),
        set_count=set_count,
        iterator=iterator,
        _batch_set_name=None,
        get_numb_set=lambda: numb_set,
        _orig_calls=orig_calls,
    )
    if with_hooks:
        sub._get_subdata = _get_subdata
        sub._load_set = _load_set
    return sub


def make_ds(subs, batch_size=1):
    state = types.SimpleNamespace(batch_calls=0)

    def get_batch():
        state.batch_calls += 1
        idx = state.next_idx
        out = None
        for sub in ds.data_systems:
            out = sub._get_subdata(None, idx=idx)
        return out

    ds = types.SimpleNamespace(
        mixed_systems=False,
        data_systems=list(subs),
        batch_size=[batch_size] * len(subs),
        pick_idx=0,
        get_batch=get_batch,
        _state=state,
    )
    state.next_idx = [3]
    return ds


class FrameIdSamplerValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.numpy_patch = patched_modules({"numpy": make_numpy_minimal_stub()})
        cls.numpy_patch.__enter__()
        cls.Sampler = load_frameid()

    @classmethod
    def tearDownClass(cls):
        cls.numpy_patch.__exit__(None, None, None)

    def test_invalid_reader_configurations_fail_closed(self):
        bad_cases = []

        ds_mixed = make_ds([make_sub()])
        ds_mixed.mixed_systems = True
        bad_cases.append(("mixed", ds_mixed, "non-mixed"))

        bad_cases.append(("modifier", make_ds([make_sub(modifier=object())]), "modifier=None"))
        bad_cases.append(("pair_margin", make_ds([make_sub(data_dict={"pair_margin": True})]), "pair_margin"))
        bad_cases.append(("batch2", make_ds([make_sub()], batch_size=2), "batch_size==1"))
        bad_cases.append(("multi_set_numb", make_ds([make_sub(numb_set=2)]), "single set"))
        bad_cases.append(("multi_set_dirs", make_ds([make_sub(dirs=["set.000", "set.001"])]), "single set"))
        bad_cases.append(("missing_hooks", make_ds([make_sub(with_hooks=False)]), "missing native reader hooks"))

        ds_empty = types.SimpleNamespace(mixed_systems=False, data_systems=[], batch_size=[])
        bad_cases.append(("empty", ds_empty, "requires data systems"))

        for name, ds, expected in bad_cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, expected):
                    self.Sampler(ds)

    def test_install_uninstall_and_inactive_passthrough(self):
        sub = make_sub()
        orig_subdata = sub._get_subdata
        orig_load = sub._load_set
        ds = make_ds([sub])
        s = self.Sampler(ds)

        s.install()
        s.install()  # idempotent: original list not double-wrapped
        self.assertTrue(s._installed)
        self.assertIsNot(sub._get_subdata, orig_subdata)

        # Inactive: delegates to native hook and loads real set.
        self.assertEqual(sub._get_subdata("d", idx=[5]), {"native": True, "idx": [5]})
        self.assertEqual(sub._load_set("set.000"), "native-set:set.000")
        self.assertEqual(s.cap, {})

        # Active load hook uses registered population cache when present.
        s.register_population(0, "set.000", {"coord": types.SimpleNamespace(shape=(50, 4))})
        s.active = True
        try:
            self.assertIs(sub._load_set("set.000"), s._pop_cache[(0, "set.000")])
        finally:
            s.active = False

        s.uninstall()
        self.assertFalse(s._installed)
        self.assertIs(sub._get_subdata, orig_subdata)
        self.assertIs(sub._load_set, orig_load)
        s.uninstall()  # idempotent

    def test_next_frame_happy_path_advances_native_sampler(self):
        sub = make_sub(set_count=1, iterator=7)
        ds = make_ds([sub])
        s = self.Sampler(ds)
        s.install()

        name, cap = s.next_frame()
        self.assertEqual(name, "0/0/3")
        self.assertEqual(cap["fid"], 3)
        self.assertEqual(cap["sid"], 0)
        self.assertEqual(cap["setid"], 0)
        self.assertEqual(cap["set_count"], 1)
        self.assertEqual(cap["iterator"], 7)
        self.assertFalse(s.active)
        self.assertEqual(s.calls, 1)

        ds._state.next_idx = [11]
        sub.set_count = 2  # setid = (2-1) % 1 == 0
        name2, cap2 = s.next_frame()
        self.assertEqual(name2, "0/0/11")
        self.assertEqual(cap2["setid"], 0)
        self.assertEqual(s.calls, 2)
        s.uninstall()


class FrameIdSamplerFailClosedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.numpy_patch = patched_modules({"numpy": make_numpy_minimal_stub()})
        cls.numpy_patch.__enter__()
        cls.Sampler = load_frameid()

    @classmethod
    def tearDownClass(cls):
        cls.numpy_patch.__exit__(None, None, None)

    def test_missing_hook_call_fails_and_resets_active(self):
        sub = make_sub()
        ds = make_ds([sub])
        ds.get_batch = lambda: {"not_marker": True}
        s = self.Sampler(ds)
        s.install()
        with self.assertRaisesRegex(RuntimeError, "did not hit capture hook"):
            s.next_frame()
        self.assertFalse(s.active)
        self.assertEqual(s.calls, 0)

    def test_pick_idx_mismatch_fails_closed(self):
        sub = make_sub()
        ds = make_ds([sub])
        ds.pick_idx = 1
        s = self.Sampler(ds)
        s.install()
        with self.assertRaisesRegex(RuntimeError, "hooked sid 0 != native pick_idx 1"):
            s.next_frame()
        self.assertFalse(s.active)

    def test_multiple_captures_in_one_call_fail_closed(self):
        sub = make_sub()
        ds = make_ds([sub])

        def bad_batch():
            sub._get_subdata(None, idx=[1])
            return sub._get_subdata(None, idx=[2])

        ds.get_batch = bad_batch
        s = self.Sampler(ds)
        s.install()
        with self.assertRaisesRegex(RuntimeError, "multiple _get_subdata captures"):
            s.next_frame()
        self.assertFalse(s.active)

    def test_bad_idx_and_set_metadata_fail_closed(self):
        def run_with_setup(setup, expected):
            sub = make_sub()
            ds = make_ds([sub])
            setup(sub, ds)
            s = self.Sampler(ds)
            s.install()
            with self.assertRaisesRegex(RuntimeError, expected):
                s.next_frame()

        run_with_setup(lambda sub, ds: setattr(ds._state, "next_idx", None), "idx=None")
        run_with_setup(lambda sub, ds: setattr(ds._state, "next_idx", [1, 2]), r"!= \(1,\)")
        run_with_setup(lambda sub, ds: setattr(sub, "set_count", 0), "set_count=0")
        run_with_setup(lambda sub, ds: setattr(sub, "_batch_set_name", "set.999"), "active set name")

    def test_population_fid_bounds_enforced(self):
        for fid, ok in ((5, True), (0, True), (10, False), (-1, False)):
            sub = make_sub()
            ds = make_ds([sub])
            ds._state.next_idx = [fid]
            s = self.Sampler(ds)
            s.register_population(0, "set.000", {"coord": types.SimpleNamespace(shape=(10, 4))})
            s.install()
            if ok:
                name, cap = s.next_frame()
                self.assertEqual(cap["fid"], fid)
            else:
                with self.assertRaisesRegex(RuntimeError, "outside population"):
                    s.next_frame()


if __name__ == "__main__":
    unittest.main()
