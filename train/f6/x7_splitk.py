"""X7 split-K rewrite for the 4 K=E radial-embedding weight-gradient GEMMs.

v9j payload injection layer (default OFF): wraps the Inductor extern GEMM
entry points and, ONLY while an H1B bucket graph is being captured, replaces

    mm(A (M,E), B (E,N))            -> bmm(A_split (S,M,E/S), B_split (S,E/S,N)).sum(0)
    addmm(bias, A (M,E), B (E,N))   -> the same split-K sum + bias

for the two radial_embedding weight-gradient shapes (M,N) in {(16,48),(24,8)}
with K=E divisible by S.  Everything else (including all eager warm/verify and
non-captured fallbacks) calls the original extern kernel unchanged.  The
captured graph then contains the split-K batched matmul plus a small S-axis
sum, mathematically equivalent to the original GEMM modulo floating-point
summation order.

The capture window is tracked by wrapping the torch.musa.graph context entry
(and torch.cuda.graph for local tests) rather than importing experiment-only
B10/X5 probes: production payload has no probe modules and with X7_SPLIT_S=0
this module installs no hooks at all (v9i-equivalent baseline).

env:
  X7_SPLIT_S = 0 (off, baseline; default) or 8/16/32 (split factor)
  X7_NO_AUTO_INSTALL = 1 disables install() at import (for local self-tests)
"""
import os

import torch

SPLIT_S = int(os.environ.get("X7_SPLIT_S", "0"))
TARGETS = {(16, 48), (24, 8)}
MIN_K = 1024
CALLS = []
_CAPTURE_DEPTH = 0


def split_k_matmul(mat1, mat2, s):
    """Pure-PyTorch split-K matmul of a 2D strided matmul.

    mat1: (M, K) with arbitrary 2D strides (target shape comes in as the
          transposed contiguous view (E, M).t(), stride (1, M));
    mat2: (K, N);
    returns (M, N) float32 equal to mat1 @ mat2 up to summation order.
    """
    m, k = mat1.shape
    n = mat2.shape[1]
    assert k % s == 0, (k, s)
    # (E, M) contiguous (or reshaped) -> (S, E/S, M) -> (S, M, E/S)
    a_split = mat1.t().reshape(s, k // s, m).permute(0, 2, 1)
    b_split = mat2.reshape(s, k // s, n)
    partials = torch.bmm(a_split, b_split)          # (S, M, N)
    return partials.sum(dim=0).to(mat1.dtype)


def _is_target(attr, args, s):
    try:
        if attr == "mm":
            if len(args) < 2:
                return None
            bias, mat1, mat2 = None, args[0], args[1]
        elif attr == "addmm":
            if len(args) < 3:
                return None
            bias, mat1, mat2 = args[0], args[1], args[2]
        else:
            return None
        if not (isinstance(mat1, torch.Tensor) and isinstance(mat2, torch.Tensor)):
            return None
        if mat1.dtype != torch.float32 or mat2.dtype != torch.float32:
            return None
        if mat1.dim() != 2 or mat2.dim() != 2:
            return None
        m, k = int(mat1.shape[0]), int(mat1.shape[1])
        k2, n = int(mat2.shape[0]), int(mat2.shape[1])
        if k != k2 or (m, n) not in TARGETS or k < MIN_K or k % s != 0:
            return None
        if bias is not None and not isinstance(bias, torch.Tensor):
            return None
        return bias, mat1, mat2
    except Exception:
        return None


def _log(msg):
    print(f"[x7] {msg}", flush=True)


def _install_capture_gate():
    """Patch graph capture contexts so the rewrite is active only during capture."""
    patched = 0
    for holder_name in ("musa", "cuda"):
        holder = getattr(torch, holder_name, None)
        graph_ctx = getattr(holder, "graph", None) if holder is not None else None
        if graph_ctx is None or not hasattr(graph_ctx, "__enter__") or not hasattr(graph_ctx, "__exit__"):
            continue
        if getattr(graph_ctx, "_x7_graph_wrapped", False):
            patched += 1
            continue
        orig_enter, orig_exit = graph_ctx.__enter__, graph_ctx.__exit__

        def make_enter(orig_enter=orig_enter):
            def enter(self, *a, **kw):
                global _CAPTURE_DEPTH
                res = orig_enter(self, *a, **kw)
                _CAPTURE_DEPTH += 1
                return res
            return enter

        def make_exit(orig_exit=orig_exit):
            def exit(self, *a, **kw):
                global _CAPTURE_DEPTH
                try:
                    return orig_exit(self, *a, **kw)
                finally:
                    if _CAPTURE_DEPTH > 0:
                        _CAPTURE_DEPTH -= 1
            return exit

        graph_ctx.__enter__ = make_enter()
        graph_ctx.__exit__ = make_exit()
        graph_ctx._x7_graph_wrapped = True
        patched += 1
    return patched


def _install():
    if SPLIT_S <= 0:
        _log("split-K OFF (baseline arm)")
        return
    gate_patched = _install_capture_gate()
    if gate_patched <= 0:
        raise RuntimeError("[x7] graph capture gate unavailable while X7_SPLIT_S>0")
    try:
        from torch._inductor import select_algorithm
        ns = getattr(select_algorithm, "extern_kernels", None)
    except Exception:
        ns = None
    if ns is None:
        try:
            from torch._inductor.runtime import extern_kernels as ns
        except Exception:
            ns = None
    if ns is None:
        raise RuntimeError("[x7] extern_kernels unavailable while X7_SPLIT_S>0")
    patched = 0
    for attr in ("mm", "addmm"):
        fn = getattr(ns, attr, None)
        if not callable(fn) or getattr(fn, "_x7_wrapped", False):
            continue

        def make(fn=fn, attr=attr):
            def wrapper(*args, **kwargs):
                if _CAPTURE_DEPTH <= 0:
                    return fn(*args, **kwargs)
                hit = _is_target(attr, args, SPLIT_S)
                if hit is None:
                    return fn(*args, **kwargs)
                bias, mat1, mat2 = hit
                out = kwargs.get("out")
                if out is None and len(args) > (2 if attr == "mm" else 3):
                    out = args[2 if attr == "mm" else 3]
                    if not isinstance(out, torch.Tensor):
                        out = None
                m, k = int(mat1.shape[0]), int(mat1.shape[1])
                n = int(mat2.shape[1])
                with torch.no_grad():
                    res = split_k_matmul(mat1, mat2, SPLIT_S)
                    if bias is not None:
                        res = res + bias
                    if out is not None:
                        out.copy_(res)
                        ret = out
                    else:
                        ret = res
                CALLS.append(
                    {"attr": attr, "M": m, "K": k, "N": n,
                     "S": SPLIT_S, "out": out is not None})
                return ret
            wrapper._x7_wrapped = True
            return wrapper

        setattr(ns, attr, make())
        patched += 1
    if patched != 2:
        raise RuntimeError(f"[x7] expected mm+addmm hooks, patched={patched}")
    _log(f"split-K ON S={SPLIT_S} targets={sorted(TARGETS)} min_k={MIN_K} "
         f"patched={patched} capture_gate={gate_patched}")


if os.environ.get("X7_NO_AUTO_INSTALL") != "1":
    _install()
