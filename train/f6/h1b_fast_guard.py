"""Semantically-equivalent fast path for CaptureLease.guard() (experiment copy).

Enabled only when H1B_FAST_GUARD=1 (default off). Patches CaptureLease.guard
at import/install time in the current process; official overlay files are not
modified. All fail-closed checks are preserved:
  * early closed/W1 generation / mode tuple / maps.guard / bindings.guard /
    p.grad identity;
  * Bindings: revoked/thread/stream/generation; exact owner key set;
    every owner's execution_contract.stamp fields (device, storage cdata,
    storage nbytes, storage_offset, data_ptr, shape, stride, dtype, and
    _version for immutable keys);
  * FrozenMaps: descriptor/readout/config/code identity; source paths identity;
    map_plan.stamp fields for all sources and token tensors; context checks.
Structural anomalies (duplicate/reordered/unknown keys, changed token object,
etc.) fall back to the original official method so acceptance/rejection is
identical. Current tensors are still read from wrapper.named_parameters(),
wrapper.named_buffers() and self.dynamic() every step; no tensor object is
cached as a substitute for the live owner.
"""
import os
import threading
import torch

import capture_lease
import execution_contract
import frozen_maps
import map_plan
from capture_lease import CaptureLease
from execution_contract import Bindings, Rejected
from frozen_maps import FrozenMaps
from map_plan import context as map_context

_ORIG_GUARD = CaptureLease.guard
_ORIG_FM_GUARD = FrozenMaps.guard
_INSTALLED = False
_LEASE_CACHE = {}
_MAPS_CACHE = {}


def _build_lease_cache(lease, b):
    expected = b.expected
    owners = b.owners
    keys = list(expected)
    meta_by_key = {}
    ok = True
    for k in keys:
        old = expected[k]
        t = owners[k]
        dev = t.device
        dtype = t.dtype
        if str(dev) != old[0] or str(dtype) != old[7]:
            ok = False
        meta_by_key[k] = (dev, old[1], old[2], old[3], old[4], old[5], old[6], dtype, old[8])
    param_names = tuple(k[len("parameter:"):] for k in keys if k.startswith("parameter:"))
    grad_names = tuple(k[len("grad:"):] for k in keys if k.startswith("grad:"))
    buffer_names = tuple(k[len("buffer:"):] for k in keys if k.startswith("buffer:"))
    slot_keys = tuple(k[len("slot:"):] for k in keys if k.startswith("slot:"))
    if len(param_names) + len(grad_names) + len(buffer_names) + len(slot_keys) != len(keys):
        ok = False
    grad_present = tuple(("grad:" + n) in meta_by_key for n in param_names)
    if sum(grad_present) != len(grad_names):
        ok = False
    return {
        "lease": lease,
        "bindings": b,
        "expected_obj": expected,
        "ok": ok,
        "param_names": param_names,
        "grad_present": grad_present,
        "buffer_names": buffer_names,
        "slot_keys": slot_keys,
        "param_meta": tuple(meta_by_key["parameter:" + n] for n in param_names),
        "grad_meta": tuple(meta_by_key.get("grad:" + n) for n in param_names),
        "buffer_meta": tuple(meta_by_key["buffer:" + n] for n in buffer_names),
        "slot_meta": tuple(meta_by_key["slot:" + k] for k in slot_keys),
    }


def _build_maps_cache(maps):
    sources = []
    for path, (source, old) in maps.sources.items():
        parts = tuple(path.split("."))
        # map_plan.stamp order: cdata, nbytes, ptr, offset, shape, stride, dtype, device, version
        sources.append((path, parts, source, old, old))
    tokens = []
    for name, tok in maps.tokens.items():
        tensors = (tok.index, tok.order, tok.sorted_ids)
        tokens.append((name, tok, tok._stamps, tensors))
    return {"maps": maps, "sources": sources, "tokens": tokens,
            "n_src": len(sources), "n_tok": len(tokens)}


def _map_stamp_fields_eq(t, old):
    s = t.untyped_storage()
    return (s._cdata == old[0] and s.nbytes() == old[1] and
            t.data_ptr() == old[2] and t.storage_offset() == old[3] and
            t.shape == old[4] and t.stride() == old[5] and
            t.dtype == old[6] and t.device == old[7] and t._version == old[8])


def _check_maps_fast(maps, descriptor, cache):
    """Return True if fully checked here; False means fallback to original."""
    if len(maps.sources) != cache["n_src"] or len(maps.tokens) != cache["n_tok"]:
        return False
    if (maps.closed or descriptor is not maps.owner or
            descriptor.readout is not maps._readout or
            frozen_maps.config(descriptor) != maps._config):
        raise RuntimeError("expired/replaced/configuration/mode generation")
    if maps._code_identity() != maps._code:
        raise RuntimeError("producer/consumer code generation changed")
    ctx_cache = {}
    for path, parts, source, old, _ in cache["sources"]:
        ent = maps.sources.get(path)
        if ent is None or ent[0] is not source or ent[1] is not old:
            return False
        obj = descriptor
        for p in parts:
            obj = getattr(obj, p)
        if obj is not source:
            raise RuntimeError("model buffer/storage/version/context changed: " + path)
        if not _map_stamp_fields_eq(source, old):
            raise RuntimeError("model buffer/storage/version/context changed: " + path)
        dev = source.device
        ok_ctx = ctx_cache.get(dev)
        if ok_ctx is None:
            ok_ctx = (map_context(dev) == maps._context)
            ctx_cache[dev] = ok_ctx
        if not ok_ctx:
            raise RuntimeError("model buffer/storage/version/context changed: " + path)
    for name, tok, stamps, tensors in cache["tokens"]:
        if maps.tokens.get(name) is not tok or tok._stamps is not stamps:
            return False
        if (tok.index is not tensors[0] or tok.order is not tensors[1] or
                tok.sorted_ids is not tensors[2]):
            return False
        if tok._plan.closed:
            raise RuntimeError("private final mapping/order mutated")
        for cur_t, old in zip(tensors, stamps):
            if not _map_stamp_fields_eq(cur_t, old):
                raise RuntimeError("private final mapping/order mutated")
    return True


def fast_guard(self):
    try:
        if self.closed or self.maps.generation is not self.w1_generation:
            raise Rejected("revoked capture/W1 generation")
        if tuple((id(m), m.training) for m in self.wrapper.modules()) != self.mode:
            raise Rejected("mode generation changed")
        mc = _MAPS_CACHE.get(self.maps)
        if mc is None:
            mc = _build_maps_cache(self.maps)
            _MAPS_CACHE[self.maps] = mc
        if not _check_maps_fast(self.maps, self.raw.atomic_model.descriptor, mc):
            _ORIG_FM_GUARD(self.maps, self.raw.atomic_model.descriptor)

        stream = torch.musa.current_stream()
        b = self.bindings
        if (b.revoked or b.thread != threading.get_ident() or
                b.stream != stream or self.generation != b.generation):
            raise Rejected("revoked generation/thread/stream")
        bc = _LEASE_CACHE.get(self)
        if (bc is None or not bc["ok"] or bc["bindings"] is not b or
                bc["expected_obj"] is not b.expected):
            bc = _build_lease_cache(self, b)
            _LEASE_CACHE[self] = bc
            if not bc["ok"]:
                return _ORIG_GUARD(self)

        wrapper = self.wrapper
        # structural key checks first (exact same key-set rejection via fallback)
        plist = list(wrapper.named_parameters())
        pnames = tuple(n for n, _ in plist)
        if pnames != bc["param_names"]:
            return _ORIG_GUARD(self)
        gpresent = tuple(p.grad is not None for _, p in plist)
        if gpresent != bc["grad_present"]:
            return _ORIG_GUARD(self)
        blist = list(wrapper.named_buffers())
        if tuple(n for n, _ in blist) != bc["buffer_names"]:
            return _ORIG_GUARD(self)
        dyn = self.dynamic()
        if tuple(dyn.keys()) != bc["slot_keys"]:
            return _ORIG_GUARD(self)

        # inline equivalent of execution_contract.stamp comparison
        for (_, p), ex in zip(plist, bc["param_meta"]):
            s = p.untyped_storage()
            if (p.device != ex[0] or s._cdata != ex[1] or s.nbytes() != ex[2] or
                    p.storage_offset() != ex[3] or p.data_ptr() != ex[4] or
                    p.shape != ex[5] or p.stride() != ex[6] or p.dtype != ex[7] or
                    (ex[8] is not None and p._version != ex[8])):
                raise Rejected("storage/offset/layout/immutable-buffer changed")
        gi = 0
        for (_, p), present in zip(plist, bc["grad_present"]):
            if present:
                g = p.grad
                ex = bc["grad_meta"][gi]
                gi += 1
                s = g.untyped_storage()
                if (g.device != ex[0] or s._cdata != ex[1] or s.nbytes() != ex[2] or
                        g.storage_offset() != ex[3] or g.data_ptr() != ex[4] or
                        g.shape != ex[5] or g.stride() != ex[6] or g.dtype != ex[7] or
                        (ex[8] is not None and g._version != ex[8])):
                    raise Rejected("storage/offset/layout/immutable-buffer changed")
        for (_, bt), ex in zip(blist, bc["buffer_meta"]):
            s = bt.untyped_storage()
            if (bt.device != ex[0] or s._cdata != ex[1] or s.nbytes() != ex[2] or
                    bt.storage_offset() != ex[3] or bt.data_ptr() != ex[4] or
                    bt.shape != ex[5] or bt.stride() != ex[6] or bt.dtype != ex[7] or
                    (ex[8] is not None and bt._version != ex[8])):
                raise Rejected("storage/offset/layout/immutable-buffer changed")
        for t, ex in zip(dyn.values(), bc["slot_meta"]):
            s = t.untyped_storage()
            if (t.device != ex[0] or s._cdata != ex[1] or s.nbytes() != ex[2] or
                    t.storage_offset() != ex[3] or t.data_ptr() != ex[4] or
                    t.shape != ex[5] or t.stride() != ex[6] or t.dtype != ex[7] or
                    (ex[8] is not None and t._version != ex[8])):
                raise Rejected("storage/offset/layout/immutable-buffer changed")
        for n_name, p in self.parameters.items():
            if p.grad is not self.grads[n_name]:
                raise Rejected("p.grad object/None set changed")
    except BaseException:
        self.revoke()
        raise


def install():
    global _INSTALLED
    if _INSTALLED:
        return True
    if os.environ.get("H1B_FAST_GUARD", "0") != "1":
        return False
    CaptureLease.guard = fast_guard
    _INSTALLED = True
    return True
