"""Inductor tiling compiler config for the v9v/v9z training tree (A01/A08/G06).

Injection-layer config assignment only: no model formula, graph math, dtype or
kernel source is changed. torch._inductor.config has no environment mapping for
these knobs, and the image's compile2_hook.finalize pins max_fusion_size=16 and
triton.persistent_reductions=False after config import; therefore re-apply the
values at the three Inductor entry points that actually read them:
torch.compile, torch._inductor.compile_fx.compile_fx and Scheduler.__init__.

Per-task enablement is decided by the wrapper before this module is imported
(DPA_INDUCTOR_TILING=1|0, derived from DPA_INDUCTOR_TILING_TASKS / $TASK).
Each task runs in its own Python process, so the config is process-local and
can be enabled per task. With DPA_INDUCTOR_TILING=0 this module is not imported
and the payload behaves exactly like the baseline bytes.
"""
import os

TILING_CONFIG = {
    "max_fusion_size": 64,
    "triton.max_tiles": 2,
    "triton.prefer_nd_tiling": True,
    "triton.tile_reductions": True,
    "triton.persistent_reductions": True,
}

STATE = {"applied": 0, "sites": {}, "installed": False}


def _apply(site: str) -> None:
    try:
        import torch._inductor.config as cfg
    except Exception as exc:
        raise RuntimeError(f"[inductor_tiling] cannot import torch._inductor.config: {exc}") from exc
    for key, value in TILING_CONFIG.items():
        if "." in key:
            head, tail = key.split(".", 1)
            setattr(getattr(cfg, head), tail, value)
        else:
            setattr(cfg, key, value)
    STATE["applied"] += 1
    STATE["sites"][site] = STATE["sites"].get(site, 0) + 1
    if STATE["applied"] <= 3:
        print(f"[inductor_tiling] applied site={site} config={TILING_CONFIG}", flush=True)


def install() -> bool:
    if STATE["installed"]:
        return True
    try:
        import torch
        import torch._inductor.compile_fx as cfx
        from torch._inductor.scheduler import Scheduler
    except Exception as exc:
        raise RuntimeError(f"[inductor_tiling] Inductor patch targets unavailable: {exc}") from exc
    orig_cfx = cfx.compile_fx
    if not getattr(orig_cfx, "_inductor_tiling_wrapped", False):
        def compile_fx_wrapped(*args, **kwargs):
            _apply("compile_fx")
            return orig_cfx(*args, **kwargs)
        compile_fx_wrapped._inductor_tiling_wrapped = True
        cfx.compile_fx = compile_fx_wrapped
    orig_init = Scheduler.__init__
    if not getattr(orig_init, "_inductor_tiling_wrapped", False):
        def init_wrapped(self, *args, **kwargs):
            _apply("Scheduler")
            return orig_init(self, *args, **kwargs)
        init_wrapped._inductor_tiling_wrapped = True
        Scheduler.__init__ = init_wrapped
    orig_compile = torch.compile
    if not getattr(orig_compile, "_inductor_tiling_wrapped", False):
        def compile_wrapped(*args, **kwargs):
            _apply("torch.compile")
            return orig_compile(*args, **kwargs)
        compile_wrapped._inductor_tiling_wrapped = True
        torch.compile = compile_wrapped
    STATE["installed"] = True
    print(f"[inductor_tiling] armed config={TILING_CONFIG} sites=torch.compile,compile_fx,Scheduler", flush=True)
    return True


if os.environ.get("DPA_INDUCTOR_TILING", "0") == "1":
    install()
else:
    print("[inductor_tiling] disabled: DPA_INDUCTOR_TILING=0", flush=True)
