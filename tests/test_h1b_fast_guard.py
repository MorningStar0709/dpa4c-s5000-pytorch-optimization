"""CPU unit tests for train/f6/h1b_fast_guard.py using self-written stubs.

Covers install() env gating and the fast_guard() decision branches:
  - unchanged state passes on cold and warm cache with zero fallback calls;
  - storage/pointer/shape/version/mode/thread/stream/generation mutations raise
    Rejected (or RuntimeError for maps mutations) and revoke the lease;
  - p.grad identity mismatch raises Rejected;
  - structural anomalies (parameter key sequence change, grad presence change,
    dynamic slot key change, token object replacement) fall back to the original
    guard without raising or revoking, preserving accept/reject equivalence.

The full 11-mutation bitwise equivalence suite against official CaptureLease /
FrozenMaps / execution_contract / map_plan sources requires official overlay
modules and torch inside the competition image (see README 'Tests'). No official
source code is vendored here; every double lives in tests/stubs/.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.stubs import fast_guard_doubles as D  # noqa: E402
from tests.stubs.minimal_modules import patched_modules  # noqa: E402

FG_PATH = ROOT / "train" / "f6" / "h1b_fast_guard.py"


class FastGuardTestCase(unittest.TestCase):
    def setUp(self):
        self.holder, self.modules, self.CL, self.FM, self.new_lease = D.make_harness()
        self.env_patch = patched_modules(self.modules)
        self.env_patch.__enter__()
        self._saved_env = {k: os.environ.get(k) for k in ("H1B_FAST_GUARD",)}
        os.environ.pop("H1B_FAST_GUARD", None)
        self.ns = {"__name__": "h1b_fast_guard_under_test", "__file__": str(FG_PATH)}
        exec(compile(FG_PATH.read_text(encoding="utf-8"), str(FG_PATH), "exec"), self.ns)

    def tearDown(self):
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.env_patch.__exit__(None, None, None)

    def test_install_env_gate_and_idempotence(self):
        orig_guard = self.CL.guard
        self.assertFalse(self.ns["install"]())
        self.assertIs(self.CL.guard, orig_guard)

        os.environ["H1B_FAST_GUARD"] = "0"
        self.assertFalse(self.ns["install"]())
        self.assertIs(self.CL.guard, orig_guard)

        os.environ["H1B_FAST_GUARD"] = "yes"
        self.assertFalse(self.ns["install"]())
        self.assertIs(self.CL.guard, orig_guard)

        os.environ["H1B_FAST_GUARD"] = "1"
        self.assertTrue(self.ns["install"]())
        self.assertIs(self.CL.guard, self.ns["fast_guard"])
        self.assertTrue(self.ns["install"](), "install must be idempotent")

    def test_unchanged_state_ok_on_cold_and_warm_cache(self):
        lease = self.new_lease()
        self.ns["fast_guard"](lease)
        self.ns["fast_guard"](lease)
        self.assertEqual(self.holder.lease_fallbacks, [])
        self.assertEqual(self.holder.maps_fallbacks, [])
        self.assertEqual(lease.revoke_calls, 0)

    def test_storage_pointer_shape_version_mutations_reject_and_revoke(self):
        cases = [
            ("data_ptr", lambda t: setattr(t, "_ptr", t._ptr + 4096)),
            ("nbytes", lambda t: setattr(t, "_nbytes", t._nbytes + 64)),
            ("storage_offset", lambda t: setattr(t, "_offset", 8)),
            ("shape", lambda t: setattr(t, "shape", (2, 8))),
            ("stride", lambda t: setattr(t, "_stride", (1, 4))),
            ("dtype", lambda t: setattr(t, "dtype", "float64")),
            ("version", lambda t: setattr(t, "_version", t._version + 1)),
        ]
        for field, mut in cases:
            with self.subTest(field=field):
                lease = self.new_lease()
                self.ns["fast_guard"](lease)
                mut(lease._test_tensors["p"])
                with self.assertRaises(D.FakeRejected) as cm:
                    self.ns["fast_guard"](lease)
                self.assertIn("storage/offset/layout/immutable-buffer changed", str(cm.exception))
                self.assertEqual(lease.revoke_calls, 1)
                self.assertEqual(self.holder.lease_fallbacks, [])

    def test_generation_thread_stream_and_grad_identity_mutations_reject(self):
        mutators = [
            ("w1_generation", lambda l: setattr(l.maps, "generation", object()), "revoked capture/W1 generation"),
            ("mode", lambda l: setattr(l, "mode", ((123, True),)), "mode generation changed"),
            ("b_thread", lambda l: setattr(l.bindings, "thread", l.bindings.thread + 1), "revoked generation/thread/stream"),
            ("b_stream", lambda l: setattr(l.bindings, "stream", object()), "revoked generation/thread/stream"),
            ("b_revoked", lambda l: setattr(l.bindings, "revoked", True), "revoked generation/thread/stream"),
            ("lease_generation", lambda l: setattr(l, "generation", object()), "revoked generation/thread/stream"),
            ("grad_identity", lambda l: setattr(l, "grads", {"w": object()}), "p.grad object/None set changed"),
        ]
        for name, mut, expected in mutators:
            with self.subTest(name=name):
                lease = self.new_lease()
                self.ns["fast_guard"](lease)
                mut(lease)
                with self.assertRaisesRegex(D.FakeRejected, expected):
                    self.ns["fast_guard"](lease)
                self.assertEqual(lease.revoke_calls, 1)
                self.assertEqual(self.holder.lease_fallbacks, [])

    def test_maps_source_tensor_mutation_raises_and_revokes(self):
        lease = self.new_lease()
        self.ns["fast_guard"](lease)
        lease._test_tensors["src"]._version += 1
        with self.assertRaisesRegex(RuntimeError, "model buffer/storage/version/context changed"):
            self.ns["fast_guard"](lease)
        self.assertEqual(lease.revoke_calls, 1)
        self.assertEqual(self.holder.lease_fallbacks, [])

    def test_structural_parameter_and_slot_anomalies_fall_back_to_original_guard(self):
        def swap_param_names(lease):
            lease.wrapper._params = [("renamed", lease._test_tensors["p"])]

        def add_buffer_key(lease):
            extra = D.FakeTensor(shape=(1,))
            lease.wrapper._buffers = [("b", lease._test_tensors["buf"]), ("extra", extra)]

        def drop_grad_presence(lease):
            lease._test_tensors["p"].grad = None

        def change_dynamic_keys(lease):
            lease.dynamic = lambda: {"other_slot": lease._test_tensors["slot"]}

        for name, mut in [
            ("param_name_change", swap_param_names),
            ("extra_buffer_key", add_buffer_key),
            ("grad_presence_change", drop_grad_presence),
            ("dynamic_keys_change", change_dynamic_keys),
        ]:
            with self.subTest(name=name):
                lease = self.new_lease()
                self.ns["fast_guard"](lease)
                self.holder.lease_fallbacks.clear()
                mut(lease)
                # Must delegate to original guard and NOT raise / revoke here.
                self.ns["fast_guard"](lease)
                self.assertEqual(self.holder.lease_fallbacks, [lease])
                self.assertEqual(lease.revoke_calls, 0)

    def test_token_object_replacement_falls_back_to_original_maps_guard(self):
        lease = self.new_lease()
        self.ns["fast_guard"](lease)
        self.holder.maps_fallbacks.clear()
        old_tok = lease.maps.tokens["map_token"]
        new_tok = type(old_tok)(**{k: getattr(old_tok, k) for k in ("index", "order", "sorted_ids", "_stamps", "_plan")})
        lease.maps.tokens["map_token"] = new_tok
        self.ns["fast_guard"](lease)
        self.assertEqual(self.holder.maps_fallbacks, [lease.maps])
        self.assertEqual(lease.revoke_calls, 0)


if __name__ == "__main__":
    unittest.main()
