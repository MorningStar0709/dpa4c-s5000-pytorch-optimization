"""Fused EnergyLoss (energy + force MSE) for the captured training step.

Experiment copy only. Replaces the eager fp64 op chain of ``EnergyLoss.call``
(~45 launches on the G06 b4 bucket) and its backward share (~18 launches) with
ONE Triton forward kernel and ONE Triton backward kernel, behind a custom
autograd Function.

Math (identical to vendor ``deepmd/dpmodel/loss/ener.py`` with
``has_e``/``has_f`` only, mse, no huber, no relative_f, ``intensive_ener_virial``
False, ``enable_atom_ener_coeff`` False, rectangular batch):

    inv_f      = 1 / sum_i mask[f, i]                (0 when the frame is empty)
    per_frame  = (E_f - EH_f)^2
    loss_e     = pref_e * mean_f(per_frame * inv)
    rmse_e     = sqrt(mean_f(per_frame * inv^2))
    total      = sum_{f,i,c} (FH - F)^2 * mask[f, i]
    dof        = 3 * sum_{f,i} mask[f, i]
    l2f        = total / dof                          (0 when dof == 0)
    loss       = loss_e + pref_f * l2f
    rmse_f     = sqrt(l2f);  rmse = sqrt(loss)

    d loss / d E[f]        = pref_e * 2 * (E_f - EH_f) * inv_f / nf
    d loss / d F[f, i, c]  = -pref_f * 2 * (FH - F)[f, i, c] * mask[f, i] / dof

``pref_e`` / ``pref_f`` stay the LossSlots 0-dim fp64 leaves, so the per-step
``slots.update(lr)`` outside the graph keeps working unchanged. The display
metrics keep going through the installed ``display_if_exist`` (DisplaySlots),
so their ``where`` semantics and dtype promotion are byte-identical.

Fail-closed: any configuration outside the supported case falls back to the
original ``LossSlots.call`` and is counted in ``STATS['fallback']``.
"""
import os

import torch
import triton
import triton.language as tl

try:  # Inductor's fp64 sqrt idiom on this stack
    from torch._inductor.runtime.triton_helpers import libdevice
except Exception:  # pragma: no cover - fallback for older torch
    libdevice = tl.math

STATS = {"calls": 0, "fused": 0, "fallback": {}, "fwd_launches": 0, "bwd_launches": 0}


@triton.jit
def _loss_fwd_kernel(E, EH, F, FH, M, PE, PF,
                     LOSS, RMSE, RMSE_E, RMSE_F, INV, DOF,
                     NF: tl.constexpr, NLOC: tl.constexpr, BLOCK: tl.constexpr):
    pe = tl.load(PE)
    pf = tl.load(PF)
    acc_e = tl.zeros((1,), tl.float64)
    acc_e2 = tl.zeros((1,), tl.float64)
    tot_f = tl.zeros((1,), tl.float64)
    tot_m = tl.zeros((1,), tl.float64)
    one = tl.arange(0, 1)
    for f in range(NF):
        de = tl.load(E + f) - tl.load(EH + f)
        se = de * de
        cnt = tl.zeros((1,), tl.float64)
        acc = tl.zeros((1,), tl.float64)
        for start in range(0, NLOC, BLOCK):
            i = start + tl.arange(0, BLOCK)
            m = i < NLOC
            base = f * NLOC + i
            mm = tl.load(M + base, mask=m, other=0).to(tl.float64)
            d0 = tl.load(FH + base * 3 + 0, mask=m, other=0.0) - tl.load(F + base * 3 + 0, mask=m, other=0.0)
            d1 = tl.load(FH + base * 3 + 1, mask=m, other=0.0) - tl.load(F + base * 3 + 1, mask=m, other=0.0)
            d2 = tl.load(FH + base * 3 + 2, mask=m, other=0.0) - tl.load(F + base * 3 + 2, mask=m, other=0.0)
            cnt += tl.sum(mm)
            acc += tl.sum((d0 * d0 + d1 * d1 + d2 * d2) * mm)
        # The Pod's EnergyLoss has no empty-frame guard: inv = 1 / cnt.
        inv = 1.0 / cnt
        tl.store(INV + f + one, inv)
        acc_e += se * inv
        acc_e2 += se * inv * inv
        tot_f += acc
        tot_m += cnt
    nf64 = NF * 1.0
    mean_e = acc_e / nf64
    mean_e2 = acc_e2 / nf64
    dof = tot_m * 3.0
    has_dof = dof > 0.0
    safe_dof = tl.where(has_dof, dof, 1.0)
    l2f = tl.where(has_dof, tot_f / safe_dof, 0.0)
    loss = pe * mean_e + pf * l2f
    tl.store(LOSS + one, loss)
    tl.store(RMSE + one, libdevice.sqrt(loss))
    tl.store(RMSE_E + one, libdevice.sqrt(mean_e2))
    tl.store(RMSE_F + one, libdevice.sqrt(l2f))
    tl.store(DOF + one, safe_dof)


@triton.jit
def _loss_bwd_kernel(E, EH, F, FH, M, PE, PF, GL, INV, DOF, GE, GF,
                     NF: tl.constexpr, NLOC: tl.constexpr, BLOCK: tl.constexpr):
    pe = tl.load(PE)
    pf = tl.load(PF)
    gl = tl.load(GL)
    dof = tl.load(DOF)
    one = tl.arange(0, 1)
    scale_f = pf * 2.0 * gl / dof
    nf64 = NF * 1.0
    for f in range(NF):
        de = tl.load(E + f) - tl.load(EH + f)
        inv = tl.load(INV + f + one)
        ge = pe * 2.0 * gl * de * inv / nf64
        tl.store(GE + f + one, ge)
        for start in range(0, NLOC, BLOCK):
            i = start + tl.arange(0, BLOCK)
            m = i < NLOC
            base = f * NLOC + i
            mm = tl.load(M + base, mask=m, other=0).to(tl.float64)
            g = scale_f * mm
            d0 = tl.load(FH + base * 3 + 0, mask=m, other=0.0) - tl.load(F + base * 3 + 0, mask=m, other=0.0)
            d1 = tl.load(FH + base * 3 + 1, mask=m, other=0.0) - tl.load(F + base * 3 + 1, mask=m, other=0.0)
            d2 = tl.load(FH + base * 3 + 2, mask=m, other=0.0) - tl.load(F + base * 3 + 2, mask=m, other=0.0)
            tl.store(GF + base * 3 + 0, -(g * d0), mask=m)
            tl.store(GF + base * 3 + 1, -(g * d1), mask=m)
            tl.store(GF + base * 3 + 2, -(g * d2), mask=m)


def _block(nloc):
    return max(16, min(256, triton.next_power_of_2(nloc)))


def _note(name):
    """Self-report this kernel to the launch counter when one is installed."""
    import sys
    lc = sys.modules.get("loss_launch_count")
    if lc is not None:
        try:
            lc._record_kernel(name)
        except Exception:  # noqa: BLE001
            pass


class _FusedEnergyForceMSE(torch.autograd.Function):
    """loss, rmse, rmse_e_raw, rmse_f_raw from one forward kernel."""

    @staticmethod
    def forward(ctx, energy, force, energy_hat, force_hat, mask, pref_e, pref_f):
        nf, nloc = int(mask.shape[0]), int(mask.shape[1])
        opts = {"dtype": torch.float64, "device": energy.device}
        loss = torch.empty((), **opts)
        rmse = torch.empty((), **opts)
        rmse_e = torch.empty((), **opts)
        rmse_f = torch.empty((), **opts)
        dof = torch.empty((), **opts)
        inv = torch.empty((nf,), **opts)
        block = _block(nloc)
        _note("_loss_fwd_kernel")
        _loss_fwd_kernel[(1,)](
            energy, energy_hat, force, force_hat, mask, pref_e, pref_f,
            loss, rmse, rmse_e, rmse_f, inv, dof,
            NF=nf, NLOC=nloc, BLOCK=block, num_warps=4)
        STATS["fwd_launches"] += 1
        ctx.save_for_backward(energy, force, energy_hat, force_hat, mask, pref_e, pref_f, inv, dof)
        ctx.mark_non_differentiable(rmse, rmse_e, rmse_f)
        return loss, rmse, rmse_e, rmse_f

    @staticmethod
    def backward(ctx, g_loss, g_rmse, g_rmse_e, g_rmse_f):
        energy, force, energy_hat, force_hat, mask, pref_e, pref_f, inv, dof = ctx.saved_tensors
        nf, nloc = int(mask.shape[0]), int(mask.shape[1])
        grad_energy = torch.empty_like(energy)
        grad_force = torch.empty_like(force)
        if g_loss is None:
            g_loss = torch.ones((), dtype=torch.float64, device=energy.device)
        g_loss = g_loss.reshape(()).contiguous()
        _note("_loss_bwd_kernel")
        _loss_bwd_kernel[(1,)](
            energy, energy_hat, force, force_hat, mask, pref_e, pref_f, g_loss, inv, dof,
            grad_energy, grad_force,
            NF=nf, NLOC=nloc, BLOCK=_block(nloc), num_warps=4)
        STATS["bwd_launches"] += 1
        return grad_energy, grad_force, None, None, None, None, None


def _view(t, shape):
    """Free reshape to `shape`, or None when it would need a copy."""
    shape = tuple(shape)
    if tuple(t.shape) == shape:
        return t
    if t.numel() == 1:
        for s in shape:
            if s != 1:
                break
        else:
            return t.view(shape)
    import math
    if t.numel() == math.prod(shape) and t.is_contiguous():
        return t.view(shape)
    return None


def _prepare(loss, model_dict, label_dict, mae):
    """Return (reason, tensors); reason is None when the fused path applies."""
    if mae:
        return "mae", None
    if getattr(loss, "loss_func", "mse") != "mse":
        return "loss_func", None
    if getattr(loss, "use_huber", False):
        return "huber", None
    if getattr(loss, "relative_f", None) is not None:
        return "relative_f", None
    if (getattr(loss, "enable_atom_ener_coeff", False)
            or getattr(loss, "intensive_ener_virial", False)
            or getattr(loss, "symm_virial", False)):
        return "flags", None
    if not (loss.has_e and loss.has_f):
        return "terms", None
    if loss.has_v or loss.has_ae or loss.has_pf or loss.has_gf or getattr(loss, "has_h", False):
        return "extra_terms", None
    if "n_node" in model_dict:
        return "ragged", None
    if label_dict.get("frame_mask") is not None:
        return "frame_mask", None
    if "mask" not in model_dict:
        return "no_mask", None
    mask = model_dict["mask"]
    try:
        energy, force = model_dict["energy"], model_dict["force"]
        energy_hat, force_hat = label_dict["energy"], label_dict["force"]
    except KeyError:
        return "labels", None
    if mask.dim() != 2 or mask.dtype not in (torch.int32, torch.int64, torch.float32, torch.float64):
        return "mask", None
    nf, nloc = int(mask.shape[0]), int(mask.shape[1])
    if nf < 1 or nloc < 1 or not mask.is_contiguous():
        return "mask", None
    if not all(t.dtype == torch.float64 and t.device == mask.device
               for t in (energy, force, energy_hat, force_hat)):
        return "dtype", None
    views = [_view(energy, (nf, 1)), _view(force, (nf, nloc, 3)),
             _view(energy_hat, (nf, 1)), _view(force_hat, (nf, nloc, 3))]
    if any(v is None for v in views):
        return "shape", None
    return None, (views[0], views[1], views[2], views[3], mask)


def install():
    """Patch LossSlots.call; the fused path is used only for supported configs."""
    import loss_slots

    if getattr(loss_slots.LossSlots.call, "_loss_fusion", False):
        return False
    original = loss_slots.LossSlots.call

    def call(self, lr, *args, **kwargs):
        STATS["calls"] += 1
        try:
            natoms, model_dict, label_dict = args[0], args[1], args[2]
        except IndexError:
            STATS["fallback"]["signature"] = STATS["fallback"].get("signature", 0) + 1
            return original(self, lr, *args, **kwargs)
        reason, prepared = _prepare(self.loss, model_dict, label_dict, kwargs.get("mae", False))
        if reason is not None:
            STATS["fallback"][reason] = STATS["fallback"].get(reason, 0) + 1
            if "shapes" not in STATS:
                rows = {}
                for tag, d in (("model", model_dict), ("label", label_dict)):
                    for k, v in d.items():
                        if isinstance(v, torch.Tensor):
                            rows[f"{tag}:{k}"] = [list(v.shape), str(v.dtype)]
                STATS["shapes"] = rows
            return original(self, lr, *args, **kwargs)
        energy, force, energy_hat, force_hat, mask = prepared
        slots = self.slots
        loss, rmse, rmse_e_raw, rmse_f_raw = _FusedEnergyForceMSE.apply(
            energy, force, energy_hat, force_hat, mask, slots["e"], slots["f"])
        more_loss = {
            "rmse_e": self.loss.display_if_exist(rmse_e_raw, label_dict.get("find_energy", 0.0)),
            "rmse_f": self.loss.display_if_exist(rmse_f_raw, label_dict.get("find_force", 0.0)),
            "rmse": rmse,
        }
        STATS["fused"] += 1
        return loss, more_loss

    call._loss_fusion = True
    loss_slots.LossSlots.call = call
    print("[loss_fusion] installed (fused energy+force MSE path)", flush=True)
    return True


if os.environ.get("DPA_LOSS_FUSION") == "1" and os.environ.get("LOSS_FUSION_NO_AUTO_INSTALL") != "1":
    install()
