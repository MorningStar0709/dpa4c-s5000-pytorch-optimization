"""v9k X1: enable Inductor coordinate-descent tuning in-process.

Compiler-level change (allowed 13:09 graph-compile/fused-operator scope): on
torch 2.9.0 this setting tunes Triton launch configs (coordinate descent) and
also decomposes matvec-shaped bmm/mm (K==1 or N==1) into elementwise+Triton
(reference: torch/_inductor/decomposition.py). No model formula or graph math
change; official base image and /opt payloads are untouched.

The wrapper exports TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=1 only for enabled
tasks (A01/A08 by default; G06 remains off unless explicitly enabled). This
module re-applies coordinate_descent_tuning=True at the two Inductor sites C1
proved effective on this image (torch.compile patch alone is not resolved):
compile_fx and Scheduler.__init__.
"""
import os

STATE = {"applied": 0, "sites": {}, "installed": False, "enabled": False}


def _apply(site: str) -> None:
    try:
        import torch._inductor.config as cfg
    except Exception as exc:
        raise RuntimeError(f"[x1_at] cannot import torch._inductor.config: {exc}") from exc
    cfg.coordinate_descent_tuning = True
    STATE["applied"] += 1
    STATE["sites"][site] = STATE["sites"].get(site, 0) + 1
    if STATE["applied"] <= 3:
        print(f"[x1_at] coordinate_descent_tuning=True ({site})", flush=True)


def install() -> bool:
    """Idempotently set config and wrap compile_fx + Scheduler.__init__."""
    if STATE["installed"]:
        return True
    try:
        import torch._inductor.config as cfg
        import torch._inductor.compile_fx as cfx
        from torch._inductor.scheduler import Scheduler
    except Exception as exc:
        raise RuntimeError(f"[x1_at] Inductor patch targets unavailable: {exc}") from exc
    cfg.coordinate_descent_tuning = True
    orig_cfx = cfx.compile_fx
    if not getattr(orig_cfx, "_x1_at_wrapped", False):
        def compile_fx_wrapped(*args, **kwargs):
            _apply("compile_fx")
            return orig_cfx(*args, **kwargs)
        compile_fx_wrapped._x1_at_wrapped = True
        cfx.compile_fx = compile_fx_wrapped
    orig_init = Scheduler.__init__
    if not getattr(orig_init, "_x1_at_wrapped", False):
        def init_wrapped(self, *args, **kwargs):
            _apply("Scheduler")
            return orig_init(self, *args, **kwargs)
        init_wrapped._x1_at_wrapped = True
        Scheduler.__init__ = init_wrapped
    STATE["installed"] = True
    STATE["enabled"] = True
    print("[x1_at] armed: coordinate_descent_tuning=True sites=compile_fx,Scheduler", flush=True)
    return True


STATE["enabled"] = os.environ.get("DPA_X1_AT", "0") == "1"
if STATE["enabled"] and os.environ.get("X1_AT_NO_AUTO_INSTALL") != "1":
    install()
elif not STATE["enabled"]:
    print("[x1_at] disabled: DPA_X1_AT=0", flush=True)
