#!/usr/bin/env python3
"""Minimal runnable example for the L6 fused EnergyLoss operator.

This script loads the real ``train/f6/loss_fusion.py`` module read-only (via
``importlib``) and exercises its actual Triton FP64 forward/backward kernels and
``torch.autograd.Function`` entry point.  It does not reimplement or modify the
fused kernel; the pure-PyTorch FP64 eager function below is only a numerical
reference implementing the formulas documented in ``loss_fusion.py``.

Modes
-----
default (GPU fusion test):
    Requires ``torch``, CUDA, and ``triton``.  Runs the fused kernel through the
    installed ``LossSlots.call`` path on several supported shapes/masks/prefactors,
    compares loss, dL/dE, and dL/dF against the FP64 eager reference, checks that
    ``STATS['fused']`` increases while ``STATS['fallback']`` stays flat on supported
    cases, and checks that two unsupported configurations trigger the real
    fail-closed fallback counter and still match the eager reference.  Exits 2 when
    torch/CUDA/triton is unavailable so an unexecuted GPU test never looks like PASS.

``--cpu-reference``:
    CPU-only self-check of the reference formula and its analytic gradients using
    autograd.  This mode deliberately does not import ``triton`` or
    ``loss_fusion.py`` (whose module top level imports triton), so it works in a
    CPU-only environment that has torch but no triton.  It does NOT execute the
    Triton GPU kernel and says so explicitly.  Exits 2 when torch is unavailable.

Boundary note: the reference follows the docstring convention ``inv_f = 0`` for an
empty frame and ``l2f = 0`` when ``dof == 0``.  The shipped kernel's forward loop
computes ``inv = 1.0 / cnt`` without an empty-frame guard (comment in
``_loss_fwd_kernel``), so supported GPU cases below use non-empty frames.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOSS_FUSION_PATH = ROOT / "train" / "f6" / "loss_fusion.py"

RTOL = 1e-11
ATOL = 1e-12

NVIDIA_NOTE = (
    "Note: NVIDIA GPU run verifies numerical equivalence only; "
    "S5000 performance numbers come from the technical report."
)


def eager_reference(energy, force, energy_hat, force_hat, mask, pref_e, pref_f):
    """Pure-PyTorch FP64 eager reference matching the loss_fusion.py docstring.

    ``energy`` / ``energy_hat`` broadcast to ``(nf, 1)``; ``force`` / ``force_hat``
    to ``(nf, nloc, 3)``; ``mask`` is ``(nf, nloc)``.  Empty frames use ``inv = 0``
    and ``dof == 0`` yields ``l2f = 0`` as stated in the module docstring.
    """
    import torch

    nf, nloc = int(mask.shape[0]), int(mask.shape[1])
    e = energy.reshape(nf, 1)
    f = force.reshape(nf, nloc, 3)
    eh = energy_hat.reshape(nf, 1)
    fh = force_hat.reshape(nf, nloc, 3)
    m = mask.to(torch.float64)

    cnt = m.sum(dim=1)
    safe_cnt = torch.where(cnt > 0, cnt, torch.ones_like(cnt))
    inv = torch.where(cnt > 0, 1.0 / safe_cnt, torch.zeros_like(cnt))
    de = e - eh
    per_frame = (de * de).squeeze(-1)
    loss_e = pref_e * (per_frame * inv).mean()

    diff = fh - f
    total = ((diff * diff).sum(dim=-1) * m).sum()
    dof = 3.0 * m.sum()
    safe_dof = torch.where(dof > 0, dof, torch.ones_like(dof))
    l2f = torch.where(dof > 0, total / safe_dof, torch.zeros_like(total))
    return loss_e + pref_f * l2f


def analytic_reference_grads(energy, force, energy_hat, force_hat, mask, pref_e, pref_f):
    """Closed-form gradients from the loss_fusion.py docstring (FP64)."""
    import torch

    nf, nloc = int(mask.shape[0]), int(mask.shape[1])
    e = energy.reshape(nf, 1)
    f = force.reshape(nf, nloc, 3)
    eh = energy_hat.reshape(nf, 1)
    fh = force_hat.reshape(nf, nloc, 3)
    m = mask.to(torch.float64)

    cnt = m.sum(dim=1)
    safe_cnt = torch.where(cnt > 0, cnt, torch.ones_like(cnt))
    inv = torch.where(cnt > 0, 1.0 / safe_cnt, torch.zeros_like(cnt))
    grad_e = pref_e * 2.0 * (e - eh) * inv.unsqueeze(-1) / float(nf)

    dof = 3.0 * m.sum()
    safe_dof = torch.where(dof > 0, dof, torch.ones_like(dof))
    grad_f = -pref_f * 2.0 * (fh - f) * m.unsqueeze(-1) / safe_dof
    return grad_e, grad_f


def error_stats(actual, expected):
    """Return (max_abs, max_rel) with relative error over |expected| > 1e-12."""
    diff = (actual - expected).abs()
    max_abs = float(diff.max().item())
    denom = expected.abs()
    keep = denom > 1e-12
    max_rel = float((diff[keep] / denom[keep]).max().item()) if bool(keep.any()) else 0.0
    return max_abs, max_rel


def check_close(name, actual, expected):
    import torch

    max_abs, max_rel = error_stats(actual, expected)
    ok = bool(torch.allclose(actual, expected, rtol=RTOL, atol=ATOL))
    if not ok:
        raise AssertionError(
            f"{name} mismatch: max_abs={max_abs:.3e}, max_rel={max_rel:.3e} "
            f"(rtol={RTOL}, atol={ATOL})"
        )
    return max_abs, max_rel


def make_loss_slots_module():
    """Build a minimal ``loss_slots`` stub whose original call is the eager reference."""
    import torch

    mod = types.ModuleType("loss_slots")

    class LossSlots:
        def __init__(self, loss_obj, pref_e, pref_f):
            self.loss = loss_obj
            self.slots = {"e": pref_e, "f": pref_f}

        def call(self, lr, natoms, model_dict, label_dict, **kwargs):
            # Original eager implementation used only by the fail-closed fallback
            # path in these layout-only negative cases.
            del lr, natoms, kwargs
            return eager_reference(
                model_dict["energy"],
                model_dict["force"],
                label_dict["energy"],
                label_dict["force"],
                model_dict["mask"],
                self.slots["e"],
                self.slots["f"],
            )

    mod.LossSlots = LossSlots
    return mod, LossSlots


def make_loss_object():
    loss = types.SimpleNamespace(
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
    loss.display_if_exist = lambda value, find: value
    return loss


def run_cpu_reference():
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: --cpu-reference requires torch ({exc})", file=sys.stderr)
        return 2

    print("CPU reference-only self-check (Triton GPU kernel NOT executed)")
    print(f"torch={torch.__version__}")

    cases = [
        dict(nf=1, nloc=1, mask_dtype=torch.int64, pref_e=1.0, pref_f=100.0, zero=False, seed=0),
        dict(nf=3, nloc=5, mask_dtype=torch.int32, pref_e=0.5, pref_f=2.5, zero=False, seed=1),
        dict(nf=4, nloc=9, mask_dtype=torch.float64, pref_e=1.0, pref_f=100.0, zero=False, seed=2),
        dict(nf=2, nloc=4, mask_dtype=torch.int64, pref_e=1.0, pref_f=10.0, zero=True, seed=3),
    ]
    all_ok = True
    for idx, c in enumerate(cases):
        gen = torch.Generator().manual_seed(c["seed"])
        nf, nloc = c["nf"], c["nloc"]
        energy = torch.randn(nf, 1, generator=gen, dtype=torch.float64, requires_grad=True)
        force = torch.randn(nf, nloc, 3, generator=gen, dtype=torch.float64, requires_grad=True)
        energy_hat = torch.randn(nf, 1, generator=gen, dtype=torch.float64)
        force_hat = torch.randn(nf, nloc, 3, generator=gen, dtype=torch.float64)
        if c["zero"]:
            mask = torch.zeros(nf, nloc, dtype=c["mask_dtype"])
        else:
            mask = torch.randint(0, 2, (nf, nloc), generator=gen).to(c["mask_dtype"])
            # Ensure every frame is non-empty for the docstring-consistent cases.
            for f in range(nf):
                mask[f, 0] = 1
        pref_e = torch.tensor(c["pref_e"], dtype=torch.float64)
        pref_f = torch.tensor(c["pref_f"], dtype=torch.float64)

        loss = eager_reference(energy, force, energy_hat, force_hat, mask, pref_e, pref_f)
        grad_e, grad_f = torch.autograd.grad(loss, (energy, force), allow_unused=True)
        if grad_e is None:
            grad_e = torch.zeros_like(energy)
        if grad_f is None:
            grad_f = torch.zeros_like(force)
        ana_e, ana_f = analytic_reference_grads(
            energy.detach(), force.detach(), energy_hat, force_hat, mask, pref_e, pref_f
        )
        try:
            e_abs, e_rel = check_close(f"cpu-case-{idx} dL/dE", grad_e, ana_e)
            f_abs, f_rel = check_close(f"cpu-case-{idx} dL/dF", grad_f, ana_f)
            if c["zero"]:
                if float(loss.item()) != 0.0:
                    raise AssertionError(f"cpu-case-{idx} zero-mask loss should be 0, got {loss.item()}")
                if float(grad_e.abs().max().item()) != 0.0 or float(grad_f.abs().max().item()) != 0.0:
                    raise AssertionError(f"cpu-case-{idx} zero-mask gradients should be 0")
        except AssertionError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            all_ok = False
            continue
        print(
            f"case {idx}: nf={nf} nloc={nloc} mask={str(c['mask_dtype']).replace('torch.', '')} "
            f"loss={float(loss.item()):.6e} dE_max_abs={e_abs:.3e} dE_max_rel={e_rel:.3e} "
            f"dF_max_abs={f_abs:.3e} dF_max_rel={f_rel:.3e}"
        )
    if not all_ok:
        return 1
    print("PASS: CPU reference-only self-check (analytic vs autograd, no Triton kernel executed)")
    return 0


def load_loss_fusion_module():
    os.environ["DPA_LOSS_FUSION"] = "0"
    os.environ["LOSS_FUSION_NO_AUTO_INSTALL"] = "1"
    if not LOSS_FUSION_PATH.is_file():
        raise FileNotFoundError(str(LOSS_FUSION_PATH))
    spec = importlib.util.spec_from_file_location("loss_fusion_example_target", LOSS_FUSION_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {LOSS_FUSION_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_inputs(torch, nf, nloc, mask_dtype, pref_e, pref_f, seed, device, *, energy_1d=False):
    gen = torch.Generator(device=device).manual_seed(seed)
    energy = torch.randn((nf,) if energy_1d else (nf, 1), generator=gen, dtype=torch.float64, device=device)
    force = torch.randn(nf, nloc, 3, generator=gen, dtype=torch.float64, device=device)
    energy_hat = torch.randn(nf, 1, generator=gen, dtype=torch.float64, device=device)
    force_hat = torch.randn(nf, nloc, 3, generator=gen, dtype=torch.float64, device=device)
    mask = torch.randint(0, 2, (nf, nloc), generator=gen, device=device).to(mask_dtype)
    for f in range(nf):
        mask[f, 0] = 1
    return energy, force, energy_hat, force_hat, mask, pref_e, pref_f


def run_gpu_fusion():
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: default GPU mode requires torch ({exc}); use --cpu-reference for the CPU-only self-check", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print(
            "ERROR: default GPU mode requires a CUDA GPU (torch.cuda.is_available() is False); "
            "use --cpu-reference for the CPU-only self-check",
            file=sys.stderr,
        )
        return 2
    try:
        import triton
    except Exception as exc:  # noqa: BLE001
        print(
            f"ERROR: default GPU mode requires triton ({exc}); "
            "use --cpu-reference for the CPU-only self-check",
            file=sys.stderr,
        )
        return 2

    try:
        lf = load_loss_fusion_module()
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: failed to load {LOSS_FUSION_PATH}: {exc}", file=sys.stderr)
        return 2

    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(0)
    print(f"torch={torch.__version__} triton={triton.__version__} device={device_name}")
    print(NVIDIA_NOTE)

    loss_slots_mod, LossSlots = make_loss_slots_module()
    sys.modules["loss_slots"] = loss_slots_mod
    lf.install()
    STATS = lf.STATS
    assert "fused" in STATS and "fallback" in STATS and "calls" in STATS

    supported_cases = [
        dict(nf=1, nloc=1, mask_dtype=torch.int64, pref_e=1.0, pref_f=100.0, energy_1d=False, seed=10),
        dict(nf=2, nloc=4, mask_dtype=torch.int32, pref_e=1.0, pref_f=10.0, energy_1d=True, seed=11),
        dict(nf=3, nloc=17, mask_dtype=torch.float32, pref_e=0.5, pref_f=2.5, energy_1d=False, seed=12),
        dict(nf=4, nloc=33, mask_dtype=torch.float64, pref_e=1.0, pref_f=100.0, energy_1d=True, seed=13),
        dict(nf=5, nloc=64, mask_dtype=torch.int64, pref_e=0.0, pref_f=1.0, energy_1d=False, seed=14),
        dict(nf=2, nloc=300, mask_dtype=torch.int64, pref_e=1.0, pref_f=100.0, energy_1d=False, seed=15),
    ]

    fused_total_delta = 0
    for idx, c in enumerate(supported_cases):
        nf, nloc = c["nf"], c["nloc"]
        pref_e = torch.tensor(c["pref_e"], dtype=torch.float64, device=device)
        pref_f = torch.tensor(c["pref_f"], dtype=torch.float64, device=device)
        energy, force, energy_hat, force_hat, mask, pref_e, pref_f = build_inputs(
            torch, nf, nloc, c["mask_dtype"], pref_e, pref_f, c["seed"], device,
            energy_1d=c["energy_1d"],
        )
        energy_f = energy.detach().clone().requires_grad_(True)
        force_f = force.detach().clone().requires_grad_(True)
        model_dict = {"energy": energy_f, "force": force_f, "mask": mask}
        label_dict = {"energy": energy_hat, "force": force_hat}
        loss_obj = make_loss_object()
        slots = LossSlots(loss_obj, pref_e, pref_f)

        fused_before = STATS["fused"]
        fwd_before = STATS["fwd_launches"]
        bwd_before = STATS["bwd_launches"]
        fallback_before = dict(STATS["fallback"])
        loss_fused, _more = slots.call(0.0, int(mask.sum().item()), model_dict, label_dict)
        grads_fused = torch.autograd.grad(loss_fused, (energy_f, force_f))
        fused_delta = STATS["fused"] - fused_before
        fwd_delta = STATS["fwd_launches"] - fwd_before
        bwd_delta = STATS["bwd_launches"] - bwd_before
        fallback_delta = {k: STATS["fallback"].get(k, 0) - fallback_before.get(k, 0) for k in set(STATS["fallback"]) | set(fallback_before)}
        fallback_delta = {k: v for k, v in fallback_delta.items() if v}
        if fused_delta != 1:
            raise AssertionError(f"case {idx}: expected STATS['fused'] delta 1, got {fused_delta}")
        if fwd_delta != 1 or bwd_delta != 1:
            raise AssertionError(
                f"case {idx}: expected kernel launch deltas (1, 1), got fwd={fwd_delta}, bwd={bwd_delta}"
            )
        if fallback_delta:
            raise AssertionError(f"case {idx}: supported case must not increment fallback, got {fallback_delta}")
        fused_total_delta += fused_delta

        # Eager reference on identical logical values.
        energy_r = energy.detach().clone().reshape(nf, 1).requires_grad_(True)
        force_r = force.detach().clone().reshape(nf, nloc, 3).requires_grad_(True)
        loss_ref = eager_reference(energy_r, force_r, energy_hat, force_hat, mask, pref_e, pref_f)
        grad_e_ref, grad_f_ref = torch.autograd.grad(loss_ref, (energy_r, force_r))

        fwd_abs, fwd_rel = check_close(f"case {idx} fwd", loss_fused, loss_ref)
        de_abs, de_rel = check_close(f"case {idx} dE", grads_fused[0].reshape(nf, 1), grad_e_ref)
        df_abs, df_rel = check_close(f"case {idx} dF", grads_fused[1].reshape(nf, nloc, 3), grad_f_ref)

        print(
            f"case {idx}: nf={nf} nloc={nloc} mask={str(c['mask_dtype']).replace('torch.', '')} "
            f"pref_e={c['pref_e']} pref_f={c['pref_f']} "
            f"fwd(max_abs={fwd_abs:.3e}, max_rel={fwd_rel:.3e}) "
            f"dE(max_abs={de_abs:.3e}, max_rel={de_rel:.3e}) "
            f"dF(max_abs={df_abs:.3e}, max_rel={df_rel:.3e}) "
            f"fused_delta={fused_delta} fwd_launches_delta={fwd_delta} "
            f"bwd_launches_delta={bwd_delta} fallback_delta={fallback_delta or 0}"
        )

    # Two real fail-closed configurations from _prepare: non-contiguous mask ("mask")
    # and a force tensor whose shape cannot be viewed to (nf, nloc, 3) ("shape").
    fallback_cases = []
    nf, nloc = 2, 5
    pref_e = torch.tensor(1.0, dtype=torch.float64, device=device)
    pref_f = torch.tensor(100.0, dtype=torch.float64, device=device)
    base = build_inputs(torch, nf, nloc, torch.int64, pref_e, pref_f, 21, device)
    energy, force, energy_hat, force_hat, mask, pref_e, pref_f = base

    # Case A: non-contiguous mask -> _prepare returns reason "mask".
    big_mask = torch.zeros(nf, nloc * 2, dtype=torch.int64, device=device)
    big_mask[:, ::2] = mask
    noncontig_mask = big_mask[:, ::2]
    assert not noncontig_mask.is_contiguous()
    fallback_cases.append(("mask", energy, force, energy_hat, force_hat, noncontig_mask))

    # Case B: force of shape (nf, nloc*3) non-contiguous -> _view returns None -> "shape".
    flat_force = force.reshape(nf, nloc * 3).t().contiguous().t()
    assert flat_force.shape == (nf, nloc * 3) and not flat_force.is_contiguous()
    fallback_cases.append(("shape", energy, flat_force, energy_hat, force_hat, mask))

    fallback_total_delta = 0
    for reason, e_in, f_in, eh_in, fh_in, m_in in fallback_cases:
        e_leaf = e_in.detach().clone().requires_grad_(True)
        f_leaf = f_in.detach().clone().requires_grad_(True)
        model_dict = {"energy": e_leaf, "force": f_leaf, "mask": m_in}
        label_dict = {"energy": eh_in, "force": fh_in}
        slots = LossSlots(make_loss_object(), pref_e, pref_f)
        before = dict(STATS["fallback"])
        fused_before_fb = STATS["fused"]
        loss_fb = slots.call(0.0, int(m_in.sum().item()), model_dict, label_dict)
        grads_fb = torch.autograd.grad(loss_fb, (e_leaf, f_leaf))
        delta = STATS["fallback"].get(reason, 0) - before.get(reason, 0)
        if delta != 1:
            raise AssertionError(f"fallback case {reason}: expected +1, got {delta}")
        if STATS["fused"] != fused_before_fb:
            raise AssertionError(f"fallback case {reason}: STATS['fused'] must not change")
        fallback_total_delta += delta

        e_ref = e_in.detach().clone().reshape(nf, 1).requires_grad_(True)
        f_ref = f_in.detach().clone().reshape(nf, nloc, 3).requires_grad_(True)
        loss_ref = eager_reference(e_ref, f_ref, eh_in, fh_in, m_in, pref_e, pref_f)
        ge_ref, gf_ref = torch.autograd.grad(loss_ref, (e_ref, f_ref))
        fwd_abs, fwd_rel = check_close(f"fallback {reason} fwd", loss_fb, loss_ref)
        de_abs, de_rel = check_close(f"fallback {reason} dE", grads_fb[0].reshape(nf, 1), ge_ref)
        df_abs, df_rel = check_close(f"fallback {reason} dF", grads_fb[1].reshape(nf, nloc, 3), gf_ref)
        print(
            f"fallback {reason}: STATS['fallback']['{reason}']_delta={delta} "
            f"fwd(max_abs={fwd_abs:.3e}, max_rel={fwd_rel:.3e}) "
            f"dE(max_abs={de_abs:.3e}, max_rel={de_rel:.3e}) "
            f"dF(max_abs={df_abs:.3e}, max_rel={df_rel:.3e})"
        )

    print(
        f"summary: fused_delta={fused_total_delta} fallback_delta={fallback_total_delta} "
        f"STATS={STATS['calls']} calls, fused={STATS['fused']}, "
        f"fwd_launches={STATS['fwd_launches']}, bwd_launches={STATS['bwd_launches']}"
    )
    print("PASS: fused EnergyLoss matches FP64 eager reference and fallback accounting")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cpu-reference",
        action="store_true",
        help="run CPU float64 reference self-check only (does not import triton or execute the GPU kernel)",
    )
    args = parser.parse_args(argv)
    if args.cpu_reference:
        return run_cpu_reference()
    return run_gpu_fusion()


if __name__ == "__main__":
    raise SystemExit(main())
