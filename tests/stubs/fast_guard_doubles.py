"""Self-written minimal doubles for exercising h1b_fast_guard.py on CPU.

These classes are purpose-built fakes with only the attributes/methods that
`fast_guard` reads. They are NOT copies of official CaptureLease / Bindings /
FrozenMaps / map_plan implementations.
"""

from __future__ import annotations

import threading
import types

from tests.stubs.minimal_modules import make_torch_stub


class FakeRejected(Exception):
    """Stand-in exception type for execution_contract.Rejected."""


class _FakeStorage:
    def __init__(self, cdata: int, nbytes: int):
        self._cdata = cdata
        self._nbytes = nbytes

    def nbytes(self) -> int:
        return self._nbytes


class FakeTensor:
    _next_id = 1000

    def __init__(self, *, shape=(4, 4), dtype="float32", device="musa:0", version=0):
        FakeTensor._next_id += 1
        uid = FakeTensor._next_id
        self._cdata = 100000 + uid * 16
        self._ptr = 500000 + uid * 64
        self._nbytes = 4 * max(1, shape[0]) * max(1, shape[1] if len(shape) > 1 else 1)
        self._shape = tuple(shape)
        self._stride = (self._shape[-1], 1) if len(self._shape) == 2 else (1,)
        self._offset = 0
        self.device = device
        self.dtype = dtype
        self._version = version
        self.grad = None

    # Methods read by h1b_fast_guard (t.shape / t.dtype / t.device are attributes
    # on tensors; stub methods below only wrap them for local calls):
    def untyped_storage(self):
        return _FakeStorage(self._cdata, self._nbytes)

    def data_ptr(self):
        return self._ptr

    def storage_offset(self):
        return self._offset

    def stride(self):
        return self._stride


# NOTE: fast_guard accesses t.shape directly (attribute), so patch shape access:
# FakeTensor stores _shape and exposes `.shape` as a plain attribute via property below.
def _get_shape(self):
    return self._shape


def _set_shape(self, value):
    self._shape = tuple(value)


FakeTensor.shape = property(_get_shape, _set_shape)


def exec_stamp(t: FakeTensor) -> tuple:
    """Tuple in the exact index layout read by h1b_fast_guard._build_lease_cache."""
    return (
        str(t.device),
        t._cdata,
        t._nbytes,
        t._offset,
        t.data_ptr(),
        t.shape,
        t.stride(),
        str(t.dtype),
        t._version,
    )


def map_stamp(t: FakeTensor) -> tuple:
    """Tuple in the exact index layout read by h1b_fast_guard._map_stamp_fields_eq."""
    return (
        t._cdata,
        t._nbytes,
        t.data_ptr(),
        t.storage_offset(),
        t.shape,
        t.stride(),
        t.dtype,
        t.device,
        t._version,
    )


class _Wrapper:
    def __init__(self, params, buffers, modules_list):
        self._params = list(params)
        self._buffers = list(buffers)
        self._modules = list(modules_list)

    def named_parameters(self):
        return list(self._params)

    def named_buffers(self):
        return list(self._buffers)

    def modules(self):
        return list(self._modules)


class _Maps:
    def __init__(self, descriptor, source_tensor, holder):
        self.closed = False
        self.owner = descriptor
        self._readout = object()
        descriptor.readout = self._readout
        self._config = ("cfg", 1)
        self._code = ("code", 7)
        self._context = holder.map_context
        self.generation = object()
        self.sources = {"weight": (source_tensor, map_stamp(source_tensor))}
        tok_idx = FakeTensor(shape=(4,))
        tok_order = FakeTensor(shape=(4,))
        tok_sorted = FakeTensor(shape=(4,))
        tok = types.SimpleNamespace(
            index=tok_idx,
            order=tok_order,
            sorted_ids=tok_sorted,
            _stamps=[map_stamp(tok_idx), map_stamp(tok_order), map_stamp(tok_sorted)],
            _plan=types.SimpleNamespace(closed=False),
        )
        self.tokens = {"map_token": tok}

    def _code_identity(self):
        return self._code


class _Lease:
    def __init__(self, holder):
        self.holder = holder
        self.revoke_calls = 0
        self.closed = False

    def revoke(self):
        self.revoke_calls += 1


def make_harness():
    """Return (holder, modules_dict) with self-contained stubs ready for exec()."""
    holder = types.SimpleNamespace(
        lease_fallbacks=[],
        maps_fallbacks=[],
        map_context=("ctx", 0),
    )
    torch_mod = make_torch_stub()

    class CaptureLease:
        def guard(self, *args):
            holder.lease_fallbacks.append(self)

    class FrozenMaps:
        def guard(self, *args):
            holder.maps_fallbacks.append(self)

    class Bindings:
        pass

    capture_mod = types.ModuleType("capture_lease")
    capture_mod.CaptureLease = CaptureLease

    ec_mod = types.ModuleType("execution_contract")
    ec_mod.Bindings = Bindings
    ec_mod.Rejected = FakeRejected

    fm_mod = types.ModuleType("frozen_maps")
    fm_mod.FrozenMaps = FrozenMaps
    fm_mod.config = lambda descriptor: descriptor._config_ref

    mp_mod = types.ModuleType("map_plan")
    mp_mod.context = lambda dev: holder.map_context

    modules = {
        "torch": torch_mod,
        "capture_lease": capture_mod,
        "execution_contract": ec_mod,
        "frozen_maps": fm_mod,
        "map_plan": mp_mod,
    }

    def new_lease():
        p = FakeTensor(shape=(4, 4), dtype="float32", version=3)
        g = FakeTensor(shape=(4, 4), dtype="float32", version=0)
        p.grad = g
        buf = FakeTensor(shape=(2, 2), dtype="float64", version=5)
        slot = FakeTensor(shape=(1,), dtype="float64", version=1)
        src = FakeTensor(shape=(3, 3), dtype="float64", version=2)
        descriptor = types.SimpleNamespace(weight=src, _config_ref=("cfg", 1))

        maps = _Maps(descriptor, src, holder)
        descriptor._config_ref = maps._config

        wrapper = _Wrapper([("w", p)], [("b", buf)], [])
        b = types.SimpleNamespace(
            revoked=False,
            thread=threading.get_ident(),
            stream=holder.__dict__.get("stream"),
            generation=object(),
            expected={
                "parameter:w": exec_stamp(p),
                "grad:w": exec_stamp(g),
                "buffer:b": exec_stamp(buf),
                "slot:s": exec_stamp(slot),
            },
            owners={
                "parameter:w": p,
                "grad:w": g,
                "buffer:b": buf,
                "slot:s": slot,
            },
        )
        torch_holder = torch_mod._stream_holder
        if "stream" not in holder.__dict__:
            holder.stream = torch_holder.stream
        b.stream = torch_holder.stream

        lease = _Lease(holder)
        lease.maps = maps
        lease.w1_generation = maps.generation
        lease.mode = tuple((id(m), m.training) for m in wrapper.modules())
        lease.wrapper = wrapper
        lease.bindings = b
        lease.generation = b.generation
        lease.dynamic = lambda: {"s": slot}
        lease.parameters = {"w": p}
        lease.grads = {"w": g}
        lease.raw = types.SimpleNamespace(
            atomic_model=types.SimpleNamespace(descriptor=descriptor)
        )
        lease._test_tensors = {"p": p, "g": g, "buf": buf, "slot": slot, "src": src}
        return lease

    return holder, modules, CaptureLease, FrozenMaps, new_lease
