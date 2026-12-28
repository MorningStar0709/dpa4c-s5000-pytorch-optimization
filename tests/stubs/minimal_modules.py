"""Minimal module factories (torch / triton / numpy) written from scratch for tests."""

from __future__ import annotations

import contextlib
import math
import sys
import types


def next_power_of_2(n: int) -> int:
    n = int(n)
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def make_torch_stub() -> types.ModuleType:
    """Minimal `torch` module object for modules that only reference attributes."""
    torch = types.ModuleType("torch")

    class _Function:
        @staticmethod
        def apply(*args, **kwargs):
            raise RuntimeError("stub autograd.Function.apply must not run on CPU tests")

    torch.autograd = types.SimpleNamespace(Function=_Function)
    torch.Tensor = type("Tensor", (), {})
    torch.float32 = "float32"
    torch.float64 = "float64"
    torch.int32 = "int32"
    torch.int64 = "int64"
    torch.no_grad = lambda: contextlib.nullcontext()
    torch.compile = lambda *a, **kw: ("stub-compile", a, kw)
    holder = types.SimpleNamespace(stream=object())

    class _Graph:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    torch.musa = types.SimpleNamespace(
        current_stream=lambda: holder.stream,
        graph=_Graph,
    )
    torch.cuda = types.SimpleNamespace(graph=_Graph)
    torch._stream_holder = holder
    return torch


def make_triton_stubs() -> tuple[types.ModuleType, types.ModuleType]:
    """Minimal `triton` and `triton.language` modules supporting @triton.jit at import."""
    triton = types.ModuleType("triton")
    tl = types.ModuleType("triton.language")

    def jit(fn=None, **kwargs):
        if fn is None:
            return lambda f: f
        return fn

    triton.jit = jit
    triton.next_power_of_2 = next_power_of_2
    triton.language = tl
    tl.constexpr = type("constexpr", (), {})
    tl.math = types.SimpleNamespace(sqrt=math.sqrt)
    tl.float64 = "fp64"
    for name in ("load", "store", "zeros", "arange", "sum", "where"):
        setattr(tl, name, lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("triton kernel body called on CPU")))
    return triton, tl


@contextlib.contextmanager
def patched_modules(mapping: dict[str, object]):
    """Temporarily install objects into sys.modules, restoring exact prior state."""
    sentinel = object()
    saved = {k: sys.modules.get(k, sentinel) for k in mapping}
    try:
        for k, v in mapping.items():
            sys.modules[k] = v
        yield
    finally:
        for k, old in saved.items():
            if old is sentinel:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old


def make_numpy_minimal_stub() -> types.ModuleType:
    """Minimal `numpy` stub supporting np.asarray(seq) for 1-D index lists.

    Only implements what h1b_frameid_a08.py touches on idx: np.asarray, .ndim,
    .shape, indexing, len, and .copy().
    """
    np_mod = types.ModuleType("numpy")

    class _Array:
        def __init__(self, data):
            self._data = list(data)

        @property
        def shape(self):
            return (len(self._data),)

        @property
        def ndim(self):
            return 1

        def __len__(self):
            return len(self._data)

        def __getitem__(self, idx):
            return self._data[idx]

        def copy(self):
            return _Array(self._data)

    def asarray(obj):
        if isinstance(obj, _Array):
            return obj
        if isinstance(obj, (list, tuple)):
            return _Array(obj)
        # Scalar or unsupported shape -> wrap as 0-d-like object with ndim 0
        arr = _Array([obj])
        arr.ndim = 0
        arr.shape = ()
        return arr

    np_mod.asarray = asarray
    np_mod._Array = _Array
    return np_mod
