"""v9g A01/G06 injection: aligned frame-ID sampler + resident full-frame pool + captured in-graph gather/compose (H1b); official F6 bucket captured graph/lower/LossSlots untouched.

Built on the v9b/v9e A01/G06 F6 chain (official overlay files byte-unchanged):
  * prefill: per-frame dense neighbor graphs + labels from the immutable
    reader populations are built on the device with the native dense builder
    (chunked), validated bitwise against native duplicate-frame preparation,
    and packed into official checked_frame rows (fixed per-system width W).
  * per-step: the native DeepmdDataSystem sampler advances unchanged (same RNG
    + per-epoch shuffle); FrameIdSampler captures the ordered N-frame ID tuple
    (sid/setid/fid[N]) without materializing/uploading frames.  N official
    InputPool lanes gather the N per-frame rows inside the captured graph;
    static-shape composition builds the exact padded N-frame lower args and
    prepared destination/source orders inside the same captured graph; the
    official bucket lower/loss/backward runs in the same graph;
    acknowledge/finish follows; Adam eager foreach is outside.
  * cold admission: for each official A01/G06 bucket a fresh Arena/entry
    Admission re-runs the official D6 observe/prove/seal sequence; the
    representative N-frame batch is additionally compared bitwise against the
    native prepared lower args (fail closed).
N is the native training batch size of the case (b4 shipped; b8 generalized):
every 4-frame constant below is derived from ``ds.batch_size`` / the number of
lanes, so the b4 path is unchanged.
Official overlay modules are not edited; runtime monkeypatches are disclosed.
"""
import dataclasses
import functools
import itertools
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from types import MappingProxyType

import numpy as np

import torch

import production_runtime as PR
import g1_bucket
import tail_padding
from production_builder import padded
import f6_inject
from input_pool import InputPool, checked_frame
from population_samples import representative
from sampler_state import rng_state, restore_rng, rng_digest, reader_state
from map_plan import stamp
from preload_graphs import unwrap
from deepmd.pt_expt.train import training as T

CASE = os.environ["G2_CASE"]
if CASE not in ("A01", "G06"):
    print(f"[h1b_inject] ERROR: this injection is A01/G06-only, got G2_CASE={CASE!r}",
          file=sys.stderr, flush=True)
    raise SystemExit(2)
ADAM_MODE = os.environ.get("B1_ADAM", "native")
_POOL_RAW = os.environ.get("H1B_POOL", os.environ.get("STAGE1_POOL", "1"))
if ADAM_MODE not in ("native", "foreach", "fused"):
    print(f"[h1b_inject] ERROR: B1_ADAM must be native|foreach|fused, got {ADAM_MODE!r}",
          file=sys.stderr, flush=True)
    raise SystemExit(2)
if _POOL_RAW not in ("0", "1"):
    print(f"[h1b_inject] ERROR: H1B_POOL must be 0|1, got {_POOL_RAW!r}",
          file=sys.stderr, flush=True)
    raise SystemExit(2)
POOL_ON = _POOL_RAW == "1"
# v9z disp_freq=1000 RNG-keep hook: default ON; explicit 0|1; fail-closed on invalid values.
_DISP_RNG_KEEP_RAW = os.environ.get("DPA_DISP_RNG_KEEP", "1")
if _DISP_RNG_KEEP_RAW == "":
    _DISP_RNG_KEEP_RAW = "1"
if _DISP_RNG_KEEP_RAW not in ("0", "1"):
    print(f"[dispfreq-rng] ERROR: DPA_DISP_RNG_KEEP must be 0 or 1, got {_DISP_RNG_KEEP_RAW!r}",
          file=sys.stderr, flush=True)
    raise SystemExit(2)
DISP_RNG_KEEP = _DISP_RNG_KEEP_RAW == "1"
if DISP_RNG_KEEP:
    print("[dispfreq-rng] mock validation RNG keep enabled", flush=True)
_CTRL_ASYNC_RAW = os.environ.get("H1B_CTRL_ASYNC", "1")
if _CTRL_ASYNC_RAW not in ("0", "1"):
    print(f"[h1b_inject] ERROR: H1B_CTRL_ASYNC must be 0|1, got {_CTRL_ASYNC_RAW!r}",
          file=sys.stderr, flush=True)
    raise SystemExit(2)
_CAP_RAW = os.environ.get("H1B_CAP_PLAN", "0")
if _CAP_RAW not in ("0", "1"):
    print(f"[h1b_inject] ERROR: H1B_CAP_PLAN must be 0|1, got {_CAP_RAW!r}",
          file=sys.stderr, flush=True)
    raise SystemExit(2)
if _CAP_RAW == "1":
    print("[h1b_inject] ERROR: H1B_CAP_PLAN is A08-only; A01/G06 use their official F6 plans",
          file=sys.stderr, flush=True)
    raise SystemExit(2)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h1b_frameid import FrameIdSampler  # noqa: E402
import h1b_a01_ops as OPS  # noqa: E402

# --- Adam variant (same as v9b Stage1 v1.2; arm A uses foreach) ---
if ADAM_MODE == "foreach":
    _orig_adam_init = torch.optim.Adam.__init__

    @functools.wraps(_orig_adam_init)
    def _adam_foreach(self, *a, **kw):
        assert kw.get("fused") in (None, False)
        kw["foreach"] = True
        return _orig_adam_init(self, *a, **kw)

    torch.optim.Adam.__init__ = _adam_foreach
elif ADAM_MODE == "fused":
    _orig_create = T.Trainer._create_optimizer

    def _create_fused(self, cls, **kw):
        if cls is torch.optim.Adam:
            import torch_musa.optim
            cls = torch_musa.optim.FusedAdam
        return _orig_create(self, cls, **kw)

    T.Trainer._create_optimizer = _create_fused

if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
    torch.autograd.graph.set_override_stale_capture_stream(True)

GUARD_EDGES = 2  # native dense builder pad_and_guard_edges(min_edges=2)


def _cap_of_edges(edges):
    """Native lower-boundary padded cap (G06 adds the per-frame segment floor).

    ``edges`` is the ordered per-frame real-edge list of one batch; its length
    is the batch size N (b4: 4).  A01: ceil((sum+guard)/1024)*1024.  G06: the
    max of that with ceil(N*max(edges)/1024)*1024.
    """
    edges = [int(x) for x in edges]
    if len(edges) < 1:
        raise RuntimeError("cap rule requires at least one frame edge count")
    total = ((sum(edges) + GUARD_EDGES + 1023) // 1024) * 1024
    if CASE == "G06":
        return max(total, ((len(edges) * max(edges) + 1023) // 1024) * 1024)
    return total


def _g06_tmpl(sid, setid, fids):
    return ("G06/initial/training/train/"
            + f"{int(sid)}/{int(setid)}/" + ",".join(str(int(x)) for x in fids))


def _choose_g06_fids(ecnt, cap, sid, nf=4, rare_caps=None):
    """Deterministically choose nf frame ids whose G06 cap rule gives `cap`.

    ``rare_caps`` are the buckets whose combos need high-edge frames; they are
    searched high-pool first.  Default keeps the shipped b4 behaviour
    (cap 6144 high-first) and uses no high-first bucket for other batch sizes;
    the caller passes plan-derived rare caps for those.
    """
    nf = int(nf)
    cap = int(cap)
    C = cap // nf
    eligible = [f for f, e in enumerate(ecnt) if int(e) <= C]
    if len(eligible) < nf:
        raise RuntimeError(f"g06 B1 prefill: fewer than {nf} eligible frames for cap {cap}")
    cap_of = lambda ids: _cap_of_edges([int(ecnt[f]) for f in ids])
    # high-edge candidate pool first for the rare 6144 bucket
    high = sorted(eligible, key=lambda f: (-int(ecnt[f]), f))[:12]
    low = sorted(eligible, key=lambda f: (int(ecnt[f]), f))[:24]
    if rare_caps is None:
        rare_caps = {6144} if nf == 4 else set()
    pools = [high, low] if cap in rare_caps else [low, high]
    for base in pools:
        for sel in itertools.combinations(base, nf):
            if cap_of(sel) == cap:
                return list(sel)
    rng = np.random.RandomState(1234 + int(sid))
    for _ in range(500000):
        sel = rng.randint(0, len(ecnt), size=nf).tolist()
        if len(set(sel)) != nf:
            continue  # the native sampler never repeats a frame inside one batch
        if cap_of(sel) == cap:
            return sel
    raise RuntimeError(f"g06 B1 prefill: no {nf}-frame combo for sid={sid} cap={cap}")


def _loss_ctx():
    p = Path("input.json")
    if p.is_file():
        return json.loads(p.read_text())["loss"]
    return {"type": "ener"}


def _tap_args(controller, inputs, labels, lr):
    """Official production_runtime tap mechanism: observe prepared lower args."""
    execution = controller.native.model[controller.task.key]._codex_compiled_execution
    original = execution._compiled_lower_by_mode[True]
    observed = {}

    def tap(*a, **kw):
        observed["args"] = a
        raise PR.Prepared()

    execution._compiled_lower_by_mode[True] = tap
    try:
        controller.t.optimizer.zero_grad(set_to_none=True)
        try:
            controller.native(**inputs, cur_lr=lr, label=labels,
                              task_key=controller.task.key)
        except PR.Prepared:
            pass
        else:
            raise RuntimeError("native preparation boundary missing")
    finally:
        execution._compiled_lower_by_mode[True] = original
    return observed["args"]


def _clone_pool_lanes(pool, nlanes, ledger, namespace, ctrl_big):
    # R2 single bundled H2D: lane i's InputPool control tensor is the shared
    # view ctrl_big[i:i+1]; ctrl_big[nlanes:2*nlanes+4] holds the nlanes+4
    # composition scalars (b4: ctrl_big[4:12], 12 int64; b8: ctrl_big[8:20],
    # 20 int64).  One upload per step replaces nlanes serial synchronous
    # stage_control copies plus the separate ctrl copy; official
    # gather_body/acknowledge_gather/finish remain unchanged.
    nlanes = int(nlanes)
    if int(ctrl_big.numel()) != 2 * nlanes + 4:
        raise RuntimeError(f"h1b control ABI: {nlanes} lanes need {2 * nlanes + 4} int64, "
                           f"got {int(ctrl_big.numel())}")
    for b in pool.buckets.values():
        b["control"] = ctrl_big[0:1]
    pool._refresh()
    lanes = [pool]
    for i in range(1, nlanes):
        lane = object.__new__(type(pool))
        lane.namespace = f"{namespace}-lane{i}"
        lane.device = pool.device
        lane.thread = pool.thread
        lane.stream = pool.stream
        lane.ledger = ledger
        lane.frames = pool.frames
        lane.generation = 0
        lane.active = None
        lane.filled = False
        lane.counts = Counter()
        lane._owner = f"{namespace}-lane{i}:packed"
        lane.buckets = {}
        tensors = []
        for k, b in pool.buckets.items():
            data = b["data"]
            specs = b["specs"]
            slot = tail_padding.hold(torch.empty(data.shape[1], dtype=torch.uint8, device=pool.device))
            control = ctrl_big[i:i + 1]
            views = MappingProxyType({
                s.name: slot[s.offset:s.offset + s.size].view(s.dtype).reshape(s.shape)
                for s in specs})
            lane.buckets[k] = dict(
                data=data, slot=slot, control=control, views=views, specs=specs,
                constants=b["constants"], context=b["context"],
                frame_names=b["frame_names"], stamp=None)
            tensors.extend((data, slot, control))
        ledger.reserve(lane._owner, tensors)
        lane._refresh()
        lanes.append(lane)
    return lanes


def _validate_duplicate_frame(controller, t, task, lr, raw, sid, setid, nf=4):
    """Compare one direct per-frame row against native duplicate [f]*nf args."""
    nf = int(nf)
    dup = ",".join([str(int(raw["fid"]))] * nf)
    tmpl = {"representative_frame":
            f"{CASE}/initial/training/train/{sid}/{setid}/{dup}"}
    inputs, labels = representative(t, task, tmpl)
    args = _tap_args(controller, inputs, labels, lr)
    nloc = int(raw["nloc"])
    e = int(raw["e"])
    a0 = args[0].detach().cpu()
    if not torch.equal(a0[:nloc], raw["atype"]):
        raise RuntimeError(f"h1b prefill atype mismatch fid={raw['fid']}")
    if not torch.equal(a0.reshape(nf, nloc)[0].expand(nf, nloc), a0.reshape(nf, nloc)):
        raise RuntimeError("h1b prefill duplicate atype rows differ")
    a1 = args[1].detach().cpu()
    a2 = args[2].detach().cpu()
    if not (torch.equal(a1, torch.full_like(a1, nloc)) and torch.equal(a2, torch.full_like(a2, nloc))):
        raise RuntimeError(f"h1b prefill n_node/n_local mismatch fid={raw['fid']}: {a1.tolist()} {a2.tolist()}")
    ei = args[3].detach().cpu()
    ev = args[4].detach().cpu()
    em = args[5].detach().cpu().to(torch.bool)
    nreal = int(em.sum().item())
    if nreal != nf * e:
        raise RuntimeError(f"h1b prefill edge count mismatch fid={raw['fid']}: native {nreal} vs {nf}*{e}")
    if not bool(em[:nf * e].all()) or bool(em[nf * e:].any()):
        raise RuntimeError(f"h1b prefill guard layout unexpected fid={raw['fid']}")
    for j in range(nf):
        if not torch.equal(ei[:, j * e:(j + 1) * e], raw["ei"] + j * nloc):
            raise RuntimeError(f"h1b prefill edge_index block mismatch fid={raw['fid']} frame {j}")
        if not torch.equal(ev[j * e:(j + 1) * e], raw["ev"]):
            raise RuntimeError(f"h1b prefill edge_vec block mismatch fid={raw['fid']} frame {j}")
    if ei.shape[1] - nreal != GUARD_EDGES:
        raise RuntimeError(f"h1b prefill guard edge count {ei.shape[1] - nreal} != {GUARD_EDGES}")
    if not torch.equal(labels["energy"].detach().cpu()[:1], raw["energy"]):
        raise RuntimeError(f"h1b prefill energy mismatch fid={raw['fid']}")
    if not torch.equal(labels["force"].detach().cpu()[:1], raw["force"]):
        raise RuntimeError(f"h1b prefill force mismatch fid={raw['fid']}")
    return True


def _validate_g06_bucket_combo(controller, t, task, lr, raws, W, ecnt, sid, setid, cap,
                               nf=4, rare_caps=None):
    """Fail-closed CPU compose parity probe for one G06 official bucket/sample."""
    nf = int(nf)
    nloc = int(raws[0]["nloc"])
    fids = _choose_g06_fids(ecnt, cap, sid, nf=nf, rare_caps=rare_caps)
    tmpl = {"representative_frame": _g06_tmpl(sid, setid, fids)}
    inputs_ref, labels_ref = representative(t, task, tmpl)
    args_ref = _tap_args(controller, inputs_ref, labels_ref, lr)
    views = [OPS.make_frame_fields(raws[f], W) for f in fids]
    metas = [OPS.frame_meta(raws[f]) for f in fids]
    ctrl = torch.tensor(OPS.ctrl_values(metas, cap), dtype=torch.int64)
    bufs = OPS.alloc_batch_buffers(cap, nloc, "cpu", nf=nf)
    OPS.compose_batch_into(bufs, views, ctrl, nloc, W, cap, nf * nloc)
    Etot = sum(int(raws[f]["e"]) for f in fids)
    exp_ei = args_ref[3].detach().cpu()
    exp_ev = args_ref[4].detach().cpu()
    exp_em = args_ref[5].detach().cpu().to(torch.bool)
    E = int(exp_em.sum().item())
    if E != Etot or not bool(exp_em[:E].all()) or bool(exp_em[E:].any()):
        raise RuntimeError(f"g06 B1 prefill probe cap={cap}: native mask layout E={E} Etot={Etot}")
    valid_ok = bool(
        torch.equal(bufs["edge_index"][:, :E], exp_ei[:, :E])
        and torch.equal(bufs["edge_vec"][:E], exp_ev[:E])
        and torch.equal(bufs["edge_mask"][:E], exp_em[:E]))
    mask_ok = bool(bufs["edge_mask"][:Etot].all()) and not bool(bufs["edge_mask"][Etot:].any())
    pad_ok = bool(
        (bufs["edge_vec"][Etot:] == 0).all()
        and (bufs["edge_index"][:, Etot:] >= 0).all()
        and (bufs["edge_index"][:, Etot:] < nf * nloc).all())
    labels_cpu = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in labels_ref.items()}
    e_ok = bool(torch.equal(bufs["energy"], labels_cpu["energy"]))
    f_ok = bool(torch.equal(bufs["force"], labels_cpu["force"]))
    # Other label/arg fields are cloned from the official bucket at init; require
    # they are constant across all representative frames for this bucket.
    b_off = controller.by_shape[(nf * nloc, cap)][0]
    const_errs = []
    for i in (0, 1, 2, 14, 15):
        a = args_ref[i]
        if torch.is_tensor(a):
            if not torch.equal(b_off.args[i].detach().cpu(), a.detach().cpu()):
                const_errs.append(f"arg{i}")
        elif b_off.args[i] != a:
            const_errs.append(f"arg{i}")
    for k, v in labels_cpu.items():
        if k in ("energy", "force"):
            continue
        if torch.is_tensor(v):
            if k not in b_off.labels or not torch.equal(b_off.labels[k].detach().cpu(), v):
                const_errs.append(f"label:{k}")
        else:
            if k not in b_off.labels or b_off.labels[k] != v:
                const_errs.append(f"label:{k}")
    ok = bool(valid_ok and mask_ok and pad_ok and e_ok and f_ok and not const_errs)
    if not ok:
        raise RuntimeError(
            f"g06 B1 prefill probe FAILED cap={cap} fids={fids} valid={valid_ok} "
            f"mask={mask_ok} pad={pad_ok} energy={e_ok} force={f_ok} const_errs={const_errs}")
    return {
        "bucket": f"{nf * nloc}x{cap}", "fids": [int(x) for x in fids], "nf": nf,
        "e_sum": int(Etot), "native_raw_width": int(args_ref[3].shape[1]),
        "valid_bitwise": valid_ok, "mask_ok": mask_ok, "pad_ok": pad_ok,
        "energy_bitwise": e_ok, "force_bitwise": f_ok,
        "constants_match": not const_errs,
    }


def _native_nf(ds):
    """Native training batch size N (one value for every training system)."""
    bs_attr = getattr(ds, "batch_size", None)
    if bs_attr is None:
        raise RuntimeError("h1b prefill: dataset has no batch_size")
    if isinstance(bs_attr, (int, np.integer)):
        bs_list = [int(bs_attr)] * len(ds.data_systems)
    else:
        bs_list = [int(x) for x in bs_attr]
    if len(bs_list) != len(ds.data_systems) or len(set(bs_list)) != 1:
        raise RuntimeError(f"h1b prefill: expected one training batch size, got {bs_list}")
    nf = int(bs_list[0])
    if nf < 1:
        raise RuntimeError(f"h1b prefill: pool path requires batch_size >= 1, got {nf}")
    return nf


def _plan_rare_caps(plan, nf, nloc):
    """Buckets searched high-edge pool first (observed share below 1%).

    b4 keeps the shipped constant (G06 n=256 cap 6144); other batch sizes use
    the plan's own observed counts so no hardcoded cap is carried over.
    """
    if int(nf) == 4:
        return {6144}
    buckets = [x for x in plan["buckets"]
               if int(x["n"]) == int(nf) * int(nloc) and x.get("selected", True)]
    total = sum(int(x.get("observed_full_sequence_count", 0)) for x in buckets)
    if total <= 0:
        return set()
    return {int(x["e_capacity"]) for x in buckets
            if int(x.get("observed_full_sequence_count", 0)) < 0.01 * total}


def _pg_precompose_fields(r, nloc, W, capf):
    """Build one frame's nf=1 composed batch fields on CPU via the exact
    reference compose path. checked_frame then adds bitwise-identical
    prepared.* fields over the same padded capacity."""
    raw = OPS.make_frame_fields(r, W)
    cpu = torch.device("cpu")
    bufs = OPS.alloc_batch_buffers(int(capf), int(nloc), device=cpu, nf=1)
    ctrl = torch.tensor(OPS.ctrl_values([OPS.frame_meta(r)], int(capf)), dtype=torch.int64)
    OPS._compose_batch_into_orig(bufs, [raw], ctrl, int(nloc), int(W), int(capf), int(nloc))
    ncap = int(capf)
    ids = torch.arange(ncap, dtype=torch.int64)
    for axis, side, key in ((0, "source", "src"), (1, "destination", "dst")):
        order = torch.argsort(bufs["edge_index"][axis].to(torch.int64) * (ncap + 1) + ids, stable=True)
        rowptr = torch.cat((torch.zeros(1, dtype=torch.int64),
                            torch.bincount(bufs["edge_index"][axis].long(), minlength=int(nloc)).cumsum(0)))
        ids_ok = torch.equal(bufs["edge_index"][axis][order].to(torch.int64).contiguous(), bufs[key + "_ids"])
        if not (torch.equal(order, bufs[key + "_order"]) and ids_ok
                and torch.equal(rowptr, bufs[key + "_rowptr"])):
            raise RuntimeError(f"pg precompose prepared mismatch side={side}")
    return {
        "graph.edge_index": bufs["edge_index"].clone(),
        "graph.edge_vec": bufs["edge_vec"].clone(),
        "graph.edge_mask": bufs["edge_mask"].clone(),
        "label.energy": bufs["energy"].clone(),
        "label.force": bufs["force"].clone(),
    }


def _pg_bufs_from_views(views):
    return {
        "edge_index": views["graph.edge_index"],
        "edge_vec": views["graph.edge_vec"],
        "edge_mask": views["graph.edge_mask"],
        "energy": views["label.energy"],
        "force": views["label.force"],
        "dst_order": views["prepared.destination_order"],
        "dst_ids": views["prepared.destination_ids"],
        "dst_rowptr": views["prepared.destination_row_ptr"],
        "src_order": views["prepared.source_order"],
        "src_ids": views["prepared.source_ids"],
        "src_rowptr": views["prepared.source_row_ptr"],
    }


def _h1b_prefill(controller, t, task):
    start = time.perf_counter()
    rs = rng_state()
    readers = {k: reader_state(unwrap(v)) for k, v in t.training_data_by_task.items()}
    weights = [p.detach().clone() for p in controller.native.parameters()]
    buffers = {n: b.clone() for n, b in controller.native.named_buffers()}
    ds = unwrap(t.training_data_by_task[task.key])
    nf = _native_nf(ds)
    lr = t.scheduler.get_last_lr()[0]
    raw_model = controller.native.model[task.key]
    rcut = float(raw_model.get_rcut())
    base_model = getattr(raw_model, "original_model", raw_model)
    am = getattr(base_model, "atomic_model", None)
    if am is None:
        am = getattr(raw_model, "atomic_model", None)
    pair_excl = getattr(am, "pair_excl", None)
    if pair_excl is not None and len(getattr(pair_excl, "get_exclude_types", lambda: [])()) > 0:
        raise RuntimeError("h1b prefill: pair_exclude_types unsupported")
    names = [n for n, _ in controller.native.named_parameters()]
    canonical = controller.pool["canonical"]
    ctx = {"model_generation": 0, "task": task.key, "phase": "initial",
           "mode": "train", "loss": _loss_ctx(),
           "participation": [n for n, g in zip(names, canonical) if g is not None]}
    device = next(controller.native.parameters()).device
    frames, frame_meta, sys_info = [], {}, {}
    pg_shape_to_bucket = {}
    sample_probes = []
    frame_plan = []
    try:
        for sid, sub in enumerate(ds.data_systems):
            dirs = list(sub.dirs)
            for setid, setdir in enumerate(dirs):
                pop = sub._load_set(setdir)
                nloc = int(pop["type"].shape[1])
                nframes = int(pop["coord"].shape[0])
                if int(pop["type"].shape[0]) != nframes:
                    raise RuntimeError("h1b prefill type/coord frame count mismatch")
                numb_copy = np.asarray(pop.get("numb_copy", np.ones((nframes, 1), dtype=np.int64)))
                if not np.all(numb_copy == 1):
                    raise RuntimeError("h1b prefill expects numb_copy==1")
                raws = OPS.extract_system_frames_gpu(pop, nloc, rcut, device, chunk=16, pair_excl=None)
                if len(raws) != nframes or [r["fid"] for r in raws] != list(range(nframes)):
                    raise RuntimeError("h1b prefill extraction frame order mismatch")
                W = max(int(r["e"]) for r in raws)
                min_e = min(int(r["e"]) for r in raws)
                max_e = W
                allowed = {int(x["e_capacity"]) for x in controller.pool["plan"]["buckets"]
                           if int(x["n"]) == nf * nloc and x.get("selected", True)}
                if not allowed:
                    raise RuntimeError(f"h1b prefill: no plan bucket for n={nf * nloc}")
                rare_caps = _plan_rare_caps(controller.pool["plan"], nf, nloc) if CASE == "G06" else set()
                ecnt = np.asarray([r["e"] for r in raws], dtype=np.int64)
                caps_seen = set()
                if CASE == "A01":
                    for s in range(nf * min_e, nf * max_e + 1):
                        capv = ((s + GUARD_EDGES + 1023) // 1024) * 1024
                        caps_seen.add(capv)
                        if capv not in allowed:
                            raise RuntimeError(f"h1b A01 prefill: possible cap {capv} not in plan {sorted(allowed)}")
                else:
                    for capv in sorted(allowed):
                        caps_seen.add(capv)
                probe_fids = sorted({0, int(np.argmin(ecnt)), int(np.argmax(ecnt)),
                                     nframes // 2, nframes - 1})
                for fid in probe_fids:
                    _validate_duplicate_frame(controller, t, task, lr, raws[fid], sid, setid, nf=nf)
                    sample_probes.append({"sid": sid, "setid": setid, "fid": fid,
                                          "e": int(raws[fid]["e"]),
                                          "duplicate_vs_direct_bitwise": True})
                rep_combos = {}
                bucket_probes = []
                if CASE == "G06":
                    for capv in sorted(allowed):
                        probe = _validate_g06_bucket_combo(
                            controller, t, task, lr, raws, W, ecnt, sid, setid, capv,
                            nf=nf, rare_caps=rare_caps)
                        bucket_probes.append(probe)
                        rep_combos[int(capv)] = [int(x) for x in probe["fids"]]
                else:
                    rngc = np.random.RandomState(1234 + sid)
                    order = np.argsort(ecnt, kind="stable")
                    cands = [order[:nf], order[-nf:],
                             np.concatenate([order[:nf // 2], order[-(nf - nf // 2):]])]
                    for capv in sorted(allowed):
                        found = None
                        for cand in cands:
                            cand = [int(x) for x in cand]
                            if len(set(cand)) != nf:
                                continue  # the native sampler never repeats a frame
                            if _cap_of_edges([int(ecnt[x]) for x in cand]) == capv:
                                found = cand
                                break
                        if found is None:
                            for _ in range(500000):
                                cand = rngc.randint(0, nframes, size=nf).tolist()
                                if len(set(cand)) != nf:
                                    continue
                                if _cap_of_edges([int(ecnt[x]) for x in cand]) == capv:
                                    found = cand
                                    break
                        if found is None:
                            raise RuntimeError(f"h1b prefill: no {nf}-frame combo found for sid={sid} cap={capv}")
                        rep_combos[int(capv)] = [int(x) for x in found]
                row_written = 0
                for r in raws:
                    nm = f"{sid}/{setid}/{r['fid']}"
                    if nf == 1:
                        capf = _cap_of_edges([int(r["e"])])
                        fields = _pg_precompose_fields(r, nloc, W, capf)
                        fr = checked_frame(nm, fields, ctx, n=r["nloc"], width=capf)
                        pg_shape_to_bucket[(nf * int(r["nloc"]), int(capf))] = fr.bucket
                    else:
                        fields = OPS.make_frame_fields(r, W)
                        fr = checked_frame(nm, fields, ctx, n=r["nloc"], width=W)
                    frames.append(fr)
                    frame_meta[nm] = OPS.frame_meta(r)
                    row_written += len(fr.payload)
                    frame_plan.append({"sid": int(sid), "setid": int(setid),
                                       "fid": int(r["fid"]), "e": int(r["e"]),
                                       "nloc": int(r["nloc"]), "row_bytes": len(fr.payload)})
                sys_info[sid] = dict(nloc=nloc, setid=setid, W=W, e_min=min_e, e_max=max_e,
                                     nf=nf, possible_caps=sorted(caps_seen),
                                     frames=nframes, allowed_caps=sorted(allowed),
                                     rep_combos=rep_combos, row_bytes=(row_written // max(nframes, 1)),
                                     bucket_probes=bucket_probes)
                del raws
        pool = InputPool(frames, device="musa", ledger=controller.ledger,
                         namespace="h1b")
        if nf == 1:
            # Repack the precomposed rows with 16-byte aligned field offsets so
            # every composed slot view (edge_index/vec/mask, labels, prepared
            # orders/ids/row_ptr) is 16B aligned for direct graph consumption.
            frame_by_name = {f.name: f for f in frames}
            new_tensors = []
            for key, b in pool.buckets.items():
                rows = b["frame_names"]
                f0 = frame_by_name[rows[0]]
                new_offsets = {}
                cursor = 0
                for s in f0.specs:
                    cursor = (cursor + 15) // 16 * 16
                    new_offsets[s.name] = cursor
                    cursor += s.size
                row_bytes_pg = (cursor + 15) // 16 * 16
                cpu = torch.zeros((len(rows), row_bytes_pg), dtype=torch.uint8)
                for ri, nm in enumerate(rows):
                    f = frame_by_name[nm]
                    arr = np.zeros(row_bytes_pg, dtype=np.uint8)
                    for s in f.specs:
                        off = new_offsets[s.name]
                        arr[off:off + s.size] = np.frombuffer(
                            f.payload[s.offset:s.offset + s.size], dtype=np.uint8)
                    cpu[ri] = torch.from_numpy(arr)
                data = tail_padding.hold(cpu.to(pool.device))
                slot = tail_padding.hold(torch.empty(row_bytes_pg, dtype=torch.uint8, device=pool.device))
                control = b["control"]
                specs = tuple(dataclasses.replace(s, offset=new_offsets[s.name]) for s in f0.specs)
                views = MappingProxyType({
                    s.name: slot[s.offset:s.offset + s.size].view(s.dtype).reshape(s.shape)
                    for s in specs})
                b["data"] = data
                b["slot"] = slot
                b["views"] = views
                b["specs"] = specs
                new_tensors.extend((data, slot, control))
            pool.ledger.release(pool._owner)
            pool.ledger.reserve(pool._owner, tensors=new_tensors)
            pool._refresh()
        # R2 single bundled H2D: lanes 0..nf-1 consume ctrl_big[0:nf] as their
        # InputPool control rows, ctrl_big[nf:2*nf+4] holds the nf+4 composition
        # scalars (b4: 4 + 8 = 12 int64; b8: 8 + 12 = 20 int64).
        ctrl_width = 2 * nf + 4
        ctrl_big = tail_padding.hold(torch.zeros(ctrl_width, dtype=torch.int64, device=pool.device))
        controller.ledger.reserve("h1b:shared-ctrl", tensors=[ctrl_big])
        orig_controls = [b["control"] for b in pool.buckets.values()]
        ctrl_async_env = _CTRL_ASYNC_RAW == "1"
        ctrl_ring = None
        if ctrl_async_env:
            try:
                ctrl_ring = torch.empty((1024, ctrl_width), dtype=torch.int64).pin_memory()
                ctrl_big.copy_(ctrl_ring[0], non_blocking=True)
                torch.musa.synchronize()
                ctrl_big.zero_()
            except Exception:
                ctrl_ring = None
        lanes = _clone_pool_lanes(pool, nf, controller.ledger, "h1b", ctrl_big)
        sys_bucket_key = {}
        for sid in sys_info:
            first_nm = next(nm for nm in pool.frames if nm.startswith(f"{sid}/0/"))
            sys_bucket_key[sid] = pool.frames[first_nm][0]
        if nf == 1:
            if len(pool.buckets) != len(pg_shape_to_bucket):
                raise RuntimeError(f"h1b prefill pg bucket count {len(pool.buckets)} != shape buckets {len(pg_shape_to_bucket)}")
        elif len(pool.buckets) != len(sys_info):
            raise RuntimeError(f"h1b prefill bucket count {len(pool.buckets)} != systems {len(sys_info)}")
        data_matrix_bytes = sum(int(b["data"].numel()) for b in pool.buckets.values())
        slots_all_lanes_bytes = nf * sum(int(b["slot"].numel()) for b in pool.buckets.values())
        # Logical (non-deduplicated) control accounting as reported by b4:
        # lanes x lanes x per-bucket control bytes; the authoritative number is
        # controls_unique_storage_bytes below.
        controls_logical_bytes = nf * nf * sum(int(b["control"].numel()) * 8 for b in pool.buckets.values())
        data_storage_bytes = sum(int(b["data"].untyped_storage().nbytes()) for b in pool.buckets.values())
        slots_storage_all_lanes_bytes = nf * sum(int(b["slot"].untyped_storage().nbytes()) for b in pool.buckets.values())
        unique_controls = {}
        for tensor in list(orig_controls) + [ctrl_big]:
            s = tensor.untyped_storage()
            unique_controls[(str(tensor.device), s._cdata)] = int(s.nbytes())
        controls_unique_storage_bytes = sum(unique_controls.values())
        pool_total_storage_bytes = (data_storage_bytes + slots_storage_all_lanes_bytes
                                    + controls_unique_storage_bytes)
        ceiling_owner = "W5:ceiling:GPU_resident_payload_ceiling"
        plan_obj = controller.pool["plan"]
        declared_ceiling_bytes = int(plan_obj.get("memory", {}).get("accounts", {}).get(
            "GPU_resident_payload_ceiling", 0))
        if ceiling_owner in controller.ledger.entries:
            controller.ledger.release(ceiling_owner)
            ceiling_released = True
        else:
            ceiling_released = False
        ledger_after = controller.ledger.report()
        plan = {
            "kind": f"{CASE.lower()}-b1-full-frame-pool-plan/1",
            "case": CASE, "frames": len(frames),
            "systems": {str(sid): {k: v for k, v in info.items()
                                    if k in ("nloc", "setid", "W", "e_min", "e_max", "nf",
                                             "frames", "row_bytes", "possible_caps",
                                             "allowed_caps", "bucket_probes")}
                        for sid, info in sys_info.items()},
            "frame_rows": frame_plan,
            "data_matrix_bytes": data_matrix_bytes,
            "data_matrix_mib": round(data_matrix_bytes / (1024 ** 2), 3),
            "slots_all_lanes_bytes": slots_all_lanes_bytes,
            "controls_logical_bytes": controls_logical_bytes,
            "pool_total_bytes": data_matrix_bytes + slots_all_lanes_bytes + controls_logical_bytes,
            "pool_total_mib": round((data_matrix_bytes + slots_all_lanes_bytes + controls_logical_bytes) / (1024 ** 2), 3),
            "data_storage_bytes": data_storage_bytes,
            "data_storage_mib": round(data_storage_bytes / (1024 ** 2), 3),
            "slots_storage_all_lanes_bytes": slots_storage_all_lanes_bytes,
            "controls_unique_storage_bytes": controls_unique_storage_bytes,
            "controls_unique_storage_mib": round(controls_unique_storage_bytes / (1024 ** 2), 3),
            "pool_total_storage_bytes": pool_total_storage_bytes,
            "pool_total_storage_mib": round(pool_total_storage_bytes / (1024 ** 2), 3),
            "input_pool_buckets": len(pool.buckets),
            "lanes": nf,
            "batch_size": nf,
            "official_plan_shapes": sorted((int(x["n"]), int(x["e_capacity"]))
                                           for x in controller.pool["plan"]["buckets"]
                                           if x.get("selected", True)),
            "payload_ceiling_owner": ceiling_owner,
            "payload_ceiling_declared_bytes": declared_ceiling_bytes,
            "payload_ceiling_released": bool(ceiling_released),
            "ledger_after_prefill": ledger_after,
        }
        plan_env = os.environ.get("B1_POOL_PLAN_OUT")
        if not plan_env and CASE == "G06":
            plan_env = os.environ.get("G06_POOL_PLAN_OUT")
        plan_path = Path(plan_env or f"{CASE.lower()}_full_frame_pool_plan.json")
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(plan, indent=2))
        print("B1_POOL_PLAN " + json.dumps({
            "path": str(plan_path), "case": CASE, "frames": len(frames),
            "data_matrix_bytes": data_matrix_bytes,
            "data_matrix_mib": plan["data_matrix_mib"],
            "pool_total_bytes": plan["pool_total_bytes"],
            "pool_total_mib": plan["pool_total_mib"],
            "data_storage_mib": plan["data_storage_mib"],
            "pool_total_storage_bytes": pool_total_storage_bytes,
            "pool_total_storage_mib": plan["pool_total_storage_mib"],
            "payload_ceiling_declared_bytes": declared_ceiling_bytes,
            "payload_ceiling_released": bool(ceiling_released),
            "input_pool_buckets": len(pool.buckets)}), flush=True)
        ledger_reconcile = {
            "owner": ceiling_owner,
            "declared_ceiling_bytes": declared_ceiling_bytes,
            "actual_pool_storage_bytes": pool_total_storage_bytes,
            "ceiling_released": bool(ceiling_released),
            "ledger_after_prefill": ledger_after,
        }
        summary = dict(pool=pool, lanes=lanes, ctx=ctx, frame_meta=frame_meta,
                       sys_info=sys_info, sys_bucket_key=sys_bucket_key, nf=nf,
                       pg_shape_to_bucket=pg_shape_to_bucket,
                       ctrl_big=ctrl_big, ctrl=ctrl_big[nf:2 * nf + 4],
                       ctrl_async=ctrl_ring is not None, ctrl_ring_rows=(int(ctrl_ring.shape[0]) if ctrl_ring is not None else 0), ctrl_ring=ctrl_ring,
                       frames=len(frames), probes=sample_probes,
                       pool_plan=plan, plan_path=str(plan_path), ledger_reconcile=ledger_reconcile,
                       prefill_seconds=time.perf_counter() - start)
    finally:
        restore_rng(rs)
        assert rng_digest(rng_state()) == rng_digest(rs), "prefill RNG drift"
        assert readers == {k: reader_state(unwrap(v))
                           for k, v in t.training_data_by_task.items()}, "reader drift"
        assert all(torch.equal(p, w) for p, w in
                   zip(controller.native.parameters(), weights)), "param drift"
        assert all(torch.equal(b, buffers[n]) for n, b in
                   controller.native.named_buffers()), "buffer drift"
    return summary

def _parse_rep_combo(plan_item, nf=None):
    parts = plan_item["representative_frame"].split("/")
    if len(parts) < 3:
        raise RuntimeError(f"bad representative_frame {plan_item['representative_frame']}")
    sid = int(parts[-3])
    setid = int(parts[-2])
    fids = [int(x) for x in parts[-1].split(",")]
    if nf is not None and len(fids) != int(nf):
        raise RuntimeError(f"representative_frame is not b{int(nf)}: {plan_item['representative_frame']}")
    return sid, setid, fids


def _stage_lanes_sync(lanes, names, ctx, ctrl_big, scalars):
    """Cold/eager bundled staging: select all lane tickets, one sync H2D
    into the shared (2*nf+4)-int64 control buffer, refresh all lane stamps."""
    tickets, rows = [], []
    for lane, nm in zip(lanes, names):
        tk = lane.select(nm, ctx)
        tickets.append(tk)
        rows.append(int(tk.row))
    vals = rows + [int(x) for x in scalars]
    if len(vals) != int(ctrl_big.numel()):
        raise RuntimeError(f"h1b control ABI: {len(rows)} lanes + {len(scalars)} scalars "
                           f"!= ctrl width {int(ctrl_big.numel())}")
    ctrl_big.copy_(torch.tensor(vals, dtype=torch.int64))
    for lane in lanes:
        lane._refresh()
    return tickets


def _build_h1b_capture(controller, t, task, s1, b):
    """Re-capture one official A01/G06 bucket with nf x pool.gather_body + composition."""
    from cold_admission import observe, snapshot, prove, seal, AuditRejected
    from generated_arena import Arena

    plan = controller.pool["plan"]
    lanes = s1["lanes"]
    frame_meta = s1["frame_meta"]
    cap = int(b.args[3].shape[1])
    n = int(b.n)
    nf, nloc = int(b.nf), int(b.nloc)
    want_nf = int(s1["nf"])
    if nf != want_nf or n != want_nf * nloc or len(lanes) != want_nf:
        raise RuntimeError(f"h1b expects b{want_nf} bucket, got nf={nf} nloc={nloc} lanes={len(lanes)}")
    plan_item = None
    for item in plan["buckets"]:
        if int(item["n"]) == n and int(item["e_capacity"]) == cap:
            plan_item = item
            break
    if plan_item is None:
        raise RuntimeError(f"h1b: no plan bucket for shape {(n, cap)}")
    nloc_to_sid = {int(v["nloc"]): sidx for sidx, v in s1["sys_info"].items()}
    if nloc not in nloc_to_sid:
        raise RuntimeError(f"h1b bucket nloc {nloc} not in prefill systems")
    sid = nloc_to_sid[nloc]
    si = s1["sys_info"][sid]
    if int(cap) not in si["rep_combos"]:
        raise RuntimeError(f"h1b no rep combo for bucket {(n, cap)}")
    fids = si["rep_combos"][int(cap)]
    setid = int(si["setid"])
    rep_names = [f"{sid}/{setid}/{fid}" for fid in fids]
    for nm in rep_names:
        if nm not in frame_meta:
            raise RuntimeError(f"h1b representative frame {nm} not prefill frames")
    rep_metas = [frame_meta[nm] for nm in rep_names]
    if any(int(m["nloc"]) != nloc for m in rep_metas):
        raise RuntimeError(f"h1b representative nloc mismatch bucket {(n, cap)}")
    Etot = sum(int(m["e"]) for m in rep_metas)
    if _cap_of_edges([int(m["e"]) for m in rep_metas]) != cap:
        raise RuntimeError(f"h1b representative edges {Etot} -> cap != {cap}")
    W = int(s1["sys_info"][sid]["W"])
    if nf == 1:
        frame_bucket_key = s1["pg_shape_to_bucket"][(n, cap)]
    else:
        frame_bucket_key = s1["sys_bucket_key"][sid]

    old_args = list(b.args)
    if len(old_args) != 16:
        raise RuntimeError(f"h1b expects official 16-arg lower ABI, got {len(old_args)}")
    if any(x is not None for x in old_args[6:14]):
        raise RuntimeError("h1b expects None optional args 6..13")
    if any(int(x) != nloc for x in old_args[1].detach().cpu().flatten().tolist()):
        raise RuntimeError("h1b official n_node arg unexpected")
    if any(int(x) != nloc for x in old_args[2].detach().cpu().flatten().tolist()):
        raise RuntimeError("h1b official n_local arg unexpected")

    if nf == 1:
        bufs = _pg_bufs_from_views(lanes[0].buckets[frame_bucket_key]["views"])
    else:
        bufs = OPS.alloc_batch_buffers(cap, nloc, device=old_args[3].device, nf=nf)
    bufs["edge_vec"].requires_grad_(True)
    bufs["edge_vec"].grad = tail_padding.zeros_like(bufs["edge_vec"])
    ctrl = s1["ctrl"]
    ctrl_big = s1["ctrl_big"]

    old_labels = dict(b.labels)
    if "energy" not in old_labels or "force" not in old_labels:
        raise RuntimeError("h1b official labels missing energy/force")
    if tuple(old_labels["energy"].shape) != (nf, 1) or tuple(old_labels["force"].shape) != (nf, 3 * nloc):
        raise RuntimeError("h1b official label shapes unexpected")
    labels = dict(old_labels)
    labels["energy"] = bufs["energy"]
    labels["force"] = bufs["force"]
    b.labels = labels
    b.args = [old_args[0], old_args[1], old_args[2],
              bufs["edge_index"], bufs["edge_vec"], bufs["edge_mask"]] + [None] * 8 + \
             [old_args[14], old_args[15]]
    b.edge_order = bufs["dst_order"]
    b.edge_ids = bufs["dst_ids"]
    b._h1b_bufs = bufs
    b._h1b_ctrl = ctrl
    b._h1b_lanes = lanes
    b._h1b_frame_bucket = frame_bucket_key
    b._h1b_sys_info = s1["sys_info"][sid]

    def h1b_body(mode, b=b, lanes=lanes, frame_bucket_key=frame_bucket_key,
                 ctrl=ctrl, bufs=bufs, nloc=nloc, W=W, cap=cap, n=n):
        if b.arena is not None:
            b.arena.begin(mode)
        for lane in lanes:
            InputPool.gather_body(lane, frame_bucket_key)
        if nf != 1:
            with torch.no_grad():
                views_nf = [lane.buckets[frame_bucket_key]["views"] for lane in lanes]
                OPS.compose_batch_into(bufs, views_nf, ctrl, nloc, W, cap, n)
        b.edge_stamp = stamp(b.args[3][1])
        b.edge_parent_stamp = stamp(b.args[3])
        for p, g in zip(b.params, b.canonical):
            p.grad = g
            if g is not None:
                g.zero_()
        for x in b.args:
            if isinstance(x, torch.Tensor) and x.requires_grad and x.grad is not None:
                x.grad.zero_()
        out = b.trainer.wrapper(**b.inputs, cur_lr=b.lr, label=b.labels, task_key=b.task.key)
        out[1].backward()
        if b.arena is not None:
            b.arena.end()
        return out

    b.body = h1b_body

    # Native representative inputs/labels for our actual nf-frame rep combo.
    t.wrapper = controller.native
    rep_template = (f"{CASE}/initial/training/train/{sid}/{setid}/"
                    + ",".join(str(x) for x in fids))
    nat_inputs, nat_labels = representative(t, task, {"representative_frame": rep_template})
    lr = t.scheduler.get_last_lr()[0]

    # Native prepared-args bitwise probe for this nf-frame combo.
    args_ref = _tap_args(controller, nat_inputs, nat_labels, lr)
    if len(args_ref) != 16 or any(x is not None for x in args_ref[6:14]):
        raise RuntimeError("h1b native tap ABI differs from official 16-arg ABI")
    if not torch.equal(args_ref[0].detach().cpu(), old_args[0].detach().cpu()):
        raise RuntimeError("h1b atype mismatch vs native tap")
    # Fill the nf lane slots eagerly and compose for bitwise comparison.
    rep_scalars = OPS.ctrl_values(rep_metas, cap)
    probe_tickets = _stage_lanes_sync(lanes, rep_names, s1["ctx"], ctrl_big, rep_scalars)
    for lane in lanes:
        InputPool.gather_body(lane, frame_bucket_key)
    if nf != 1:
        with torch.no_grad():
            OPS.compose_batch_into(bufs, [lane.buckets[frame_bucket_key]["views"] for lane in lanes],
                                   ctrl, nloc, W, cap, n)
    torch.musa.synchronize()
    real_native = int(args_ref[5].detach().to(torch.bool).sum().item())
    if real_native != Etot:
        raise RuntimeError(f"h1b native tap real edges {real_native} != {Etot}")
    if int(args_ref[3].shape[1]) - real_native != GUARD_EDGES:
        raise RuntimeError(f"h1b native tap guard edges {int(args_ref[3].shape[1]) - real_native} != {GUARD_EDGES}")
    exp_ei = torch.zeros((2, cap), dtype=torch.int64)
    exp_ev = torch.zeros((cap, 3), dtype=torch.float64)
    exp_em = torch.zeros((cap,), dtype=torch.bool)
    exp_ei[:, :Etot] = args_ref[3][:, :Etot].detach().cpu().to(torch.int64)
    exp_ev[:Etot] = args_ref[4][:Etot].detach().cpu().to(torch.float64)
    exp_em[:Etot] = args_ref[5][:Etot].detach().cpu().to(torch.bool)
    exp_en = nat_labels["energy"].detach().cpu().to(torch.float64)
    exp_fo = nat_labels["force"].detach().cpu().to(torch.float64)
    batch_fields_ok = bool(
        torch.equal(bufs["edge_index"].detach().cpu(), exp_ei)
        and torch.equal(bufs["edge_vec"].detach().cpu(), exp_ev)
        and torch.equal(bufs["edge_mask"].detach().cpu(), exp_em)
        and torch.equal(bufs["energy"].detach().cpu(), exp_en)
        and torch.equal(bufs["force"].detach().cpu(), exp_fo))
    if not batch_fields_ok:
        raise RuntimeError(f"h1b representative batch fields differ from native tap bucket {(n, cap)}")
    ids_g = torch.arange(cap, dtype=torch.int64)
    exp_dord = torch.argsort(exp_ei[1] * (cap + 1) + ids_g, stable=True)
    exp_dord_ids = exp_ei[1][exp_dord]
    exp_sord = torch.argsort(exp_ei[0] * (cap + 1) + ids_g, stable=True)
    exp_sord_ids = exp_ei[0][exp_sord]
    exp_drp = torch.cat([torch.zeros(1, dtype=torch.int64),
                         torch.cumsum(torch.bincount(exp_ei[1], minlength=n), 0)])
    exp_srp = torch.cat([torch.zeros(1, dtype=torch.int64),
                         torch.cumsum(torch.bincount(exp_ei[0], minlength=n), 0)])
    order_ok = bool(torch.equal(bufs["dst_order"].detach().cpu(), exp_dord)
                    and torch.equal(bufs["dst_ids"].detach().cpu(), exp_dord_ids)
                    and torch.equal(bufs["src_order"].detach().cpu(), exp_sord)
                    and torch.equal(bufs["src_ids"].detach().cpu(), exp_sord_ids)
                    and torch.equal(bufs["dst_rowptr"].detach().cpu(), exp_drp)
                    and torch.equal(bufs["src_rowptr"].detach().cpu(), exp_srp))
    if not order_ok:
        raise RuntimeError(f"h1b representative prepared orders differ bucket {(n, cap)}")
    for lane, tk in zip(lanes, probe_tickets):
        lane.acknowledge_gather(tk)
        lane.finish(tk)

    # Native reference snapshot.
    t.optimizer.zero_grad(set_to_none=True)
    out_ref = controller.native(**nat_inputs, cur_lr=lr, label=nat_labels, task_key=task.key)
    out_ref[1].backward()
    torch.musa.synchronize()
    reference = snapshot(out_ref, list(controller.native.parameters()))
    t.optimizer.zero_grad(set_to_none=True)

    # Capture body on the private train view.
    t.wrapper = controller.view
    b.maps._automatic_entry_admission = None
    old_arena = getattr(b, "arena", None)
    arena_limit = getattr(old_arena, "limit", 1024**3) if old_arena is not None else 1024**3
    fresh_arena = Arena(limit=arena_limit, maps=b.maps)
    b.arena = fresh_arena
    b.cold_stage = "h1b-activate"
    b.activate()
    admission = fresh_arena.entry_admission
    b.entry_admission = admission

    tickets = _stage_lanes_sync(lanes, rep_names, s1["ctx"], ctrl_big, rep_scalars)
    torch.musa.synchronize()
    try:
        with observe(admission):
            b.body("warm")
        torch.musa.synchronize()
        b.arena.activate()
        b.body("record")
        torch.musa.synchronize()
        temporary = {v.untyped_storage()._cdata for _, v in b.arena.slots}
        assert all(g is None or g.untyped_storage()._cdata not in temporary
                   for g in b.canonical), "canonical grad aliases arena temp"
        for _ in range(3):
            b.body("verify")
        immediate = snapshot(b.body("verify"), b.params)
        b.cold_stage = "h1b-static-slot-consumer-proof"
        b.cold_proof = prove(b)
        b.display.seal()
        torch.musa.synchronize()
        torch.musa.empty_cache()
        free_before_capture = torch.musa.mem_get_info()[0]
        stream = torch.musa.Stream()
        stream.wait_stream(torch.musa.current_stream())
        graph = torch.musa.MUSAGraph()
        before_alloc = torch.musa.memory_allocated()
        before_res = torch.musa.memory_reserved()
        with torch.musa.stream(stream):
            b.cold_stage = "h1b-capture"
            for _ in range(3):
                b.body("verify")
            stream.synchronize()
            with torch.musa.graph(graph, stream=stream, capture_error_mode="relaxed"):
                b.output = b.body("capture")
            b.entry_admission = b.arena.entry_admission.evidence()
            b.entry_admission["actual_binding_stamps"] = {
                n_: repr(tok._stamps[0]) for n_, tok in b.maps.tokens.items()}
        torch.musa.current_stream().wait_stream(stream)
        torch.musa.synchronize()
        free_after_capture = torch.musa.mem_get_info()[0]
        capture_alloc = torch.musa.memory_allocated() - before_alloc
        capture_res = torch.musa.memory_reserved() - before_res
        for _ in range(3):
            b.maps.guard(b.raw.atomic_model.descriptor)
            graph.replay()
        torch.musa.synchronize()
        free_after_three = torch.musa.mem_get_info()[0]
        b.graph = graph
        b.memory = dict(capture_allocated_delta=capture_alloc,
                        capture_reserved_delta=capture_res,
                        free_before_capture=free_before_capture,
                        free_after_capture=free_after_capture,
                        free_after_three_replays=free_after_three,
                        arena_bytes=b.arena.bytes)
        b.deactivate()
        b.cold_stage = "h1b-snapshot-immediate-8-32"
        if reference is None:
            raise AuditRejected("h1b original A snapshot required")
        receipt = seal(b, reference, immediate)
        b.arena.entry_admission.receipt = receipt
        b.entry_admission = b.arena.entry_admission.evidence()
        b.entry_admission["actual_binding_stamps"] = {
            n_: repr(tok._stamps[0]) for n_, tok in b.maps.tokens.items()}
        for lane, tk in zip(lanes, tickets):
            lane.acknowledge_gather(tk)
            lane.finish(tk)
    except BaseException:
        try:
            for lane, tk in zip(lanes, tickets):
                try:
                    lane.acknowledge_gather(tk)
                    lane.finish(tk)
                except Exception:
                    pass
        except Exception:
            pass
        raise

    def dynamic(b=b, lanes=lanes, frame_bucket_key=frame_bucket_key,
                ctrl=ctrl, bufs=bufs):
        d = {**{'arg:' + str(i): x for i, x in enumerate(b.args)
                if isinstance(x, torch.Tensor)},
             **{'label:' + k: x for k, x in b.labels.items()
                if isinstance(x, torch.Tensor)},
             **{'scratch:' + str(i): x for i, (_, x) in enumerate(b.arena.slots)},
             **{'loss:' + k: x for k, x in b.slots.slots.items()},
             'edge-order': b.edge_order, 'edge-ids': b.edge_ids,
             'h1b-ctrl': ctrl,
             'h1b-dst-rowptr': bufs['dst_rowptr'],
             'h1b-src-order': bufs['src_order'],
             'h1b-src-ids': bufs['src_ids'],
             'h1b-src-rowptr': bufs['src_rowptr']}
        for i, lane in enumerate(lanes):
            d[f'h1b-slot-{i}'] = lane.buckets[frame_bucket_key]['slot']
            d[f'h1b-control-{i}'] = lane.buckets[frame_bucket_key]['control']
        return d

    proof = b.entry_admission
    assert proof["validated_sources"]
    sources = {p: e["sha256"] for p, e in proof["sources"].items()
               if e["sha256"] in proof["validated_sources"]}
    from capture_lease import CaptureLease
    lease = CaptureLease(graph, b.maps, controller.view, b.raw, dynamic,
                         (b, b.lower, b.arena, b.output, proof),
                         sources)
    snapshots = b.cold_proof.get("snapshots", {})
    report = dict(
        bucket=b.owner[:12], frames=rep_names, n=n, nloc=nloc, capacity=cap,
        batch_size=nf,
        official_admission_ok=True,
        h1b_cold_status=b.cold_proof.get("status"),
        snapshots={k: dict(status=v.get("status"),
                           energy_per_atom=v.get("energy_per_atom"),
                           force_max=v.get("force_max"),
                           gradient_relative_l2=v.get("gradient_relative_l2"),
                           loss=v.get("loss"),
                           metrics=v.get("metrics"))
                   for k, v in snapshots.items()},
        consumer_count=b.cold_proof.get("consumer_count"),
        coverage=b.cold_proof.get("coverage"),
        canonical_grads=sum(1 for g in b.canonical if g is not None),
        leaf_grads=1,
        native_batch_fields_bitwise=batch_fields_ok,
        native_batch_orders_bitwise=order_ok,
        rep_edges=Etot,
        memory={k: b.memory[k] for k in ("capture_allocated_delta", "arena_bytes",
                                         "free_before_capture", "free_after_capture",
                                         "free_after_three_replays")},
    )
    return lease, report


def _h1b_init(self, t, task):
    _orig_init(self, t, task)
    if not (POOL_ON and CASE in ("A01", "G06")):
        return
    start = time.perf_counter()
    rs = rng_state()
    try:
        s1 = _h1b_prefill(self, t, task)
        lanes = s1["lanes"]
        pool = s1["pool"]
        # Close/detach old official capture leases before replacing graphs.
        old_leases = list(self.pool["leases"])
        for lease in old_leases:
            try:
                lease.revoke()
                lease.close()
                lease.parts = ()
            except Exception:
                pass
        self.pool["leases"] = []
        if getattr(self, "group", None) is not None:
            self.group.leases = []
        for b in self.pool["buckets"]:
            b.graph = None
            b.output = None
            b.arena = None
        new_leases, reports = [], []
        for b in self.pool["buckets"]:
            lease, rep = _build_h1b_capture(self, t, task, s1, b)
            new_leases.append(lease)
            reports.append(rep)
        t.wrapper = self.native
        self.pool["leases"] = new_leases
        self.by_shape = {(b.n, b.args[3].shape[1]): (b, l)
                         for b, l in zip(self.pool["buckets"], new_leases)}
        self._h1b_pool = pool
        self._h1b_lanes = lanes
        self._h1b_nf = int(s1["nf"])
        self._h1b_ctrl_big = s1["ctrl_big"]
        self._h1b_ctrl_ring = s1.get('ctrl_ring')
        self._h1b_ctrl_ring_idx = 0
        self._h1b_ctrl_ring_used = False
        self._h1b_ctx = s1["ctx"]
        self._h1b_frame_meta = s1["frame_meta"]
        self._h1b_sys_info = s1["sys_info"]
        self._h1b_entries = {}
        nloc_to_sid = {int(v["nloc"]): sid for sid, v in s1["sys_info"].items()}
        for b, l in zip(self.pool["buckets"], new_leases):
            sid = nloc_to_sid[int(b.nloc)]
            key = (int(b.n), int(b.args[3].shape[1]))
            self._h1b_entries[key] = dict(
                b=b, lease=l, ctrl=b._h1b_ctrl, bufs=b._h1b_bufs,
                lanes=lanes, frame_bucket_key=b._h1b_frame_bucket,
                W=int(s1["sys_info"][sid]["W"]), nloc=int(b.nloc),
                cap=int(b.args[3].shape[1]), n=int(b.n))
        ds = unwrap(t.training_data_by_task[task.key])
        sampler = FrameIdSampler(ds)
        for sid, sub in enumerate(ds.data_systems):
            for setid, setdir in enumerate(list(sub.dirs)):
                sampler.register_population(sid, setdir, sub._load_set(setdir))
        sampler.install()
        self._h1b_sampler = sampler
        if getattr(self, "group", None) is not None:
            for l in new_leases:
                self.group.add(l)
        expected_buckets = len(s1["sys_info"]) and len(self.pool["buckets"])
        summary = dict(
            kind=("h1b-g06-inject/1" if CASE == "G06" else "h1b-a01-inject/1"),
            frames=s1["frames"],
            buckets=len(self.pool["buckets"]),
            batch_size=int(s1["nf"]),
            lanes=len(lanes),
            prefill_seconds=round(s1["prefill_seconds"], 4),
            prefill_probes=s1["probes"],
            prefill_sys_info=s1["sys_info"],
            sampler_free_prefill=True,
            rng_restored=True,
            reader_restored=True,
            cold_seconds=round(time.perf_counter() - start, 4),
            bucket_reports=reports,
            all_snapshots_pass=all(
                all(v["status"] == "PASS" for v in r["snapshots"].values())
                for r in reports),
            consumers_24=all(r["consumer_count"] == 24 for r in reports),
            canonical_17=all(r["canonical_grads"] == 17 for r in reports),
            participation_active_17=all(r["canonical_grads"] == 17 and r["leaf_grads"] == 1 for r in reports),
            native_batch_bitwise=all(r["native_batch_fields_bitwise"] and r["native_batch_orders_bitwise"]
                                     for r in reports),
            ctrl_bundle=True,
            ctrl_async=bool(s1["ctrl_async"]),
            ctrl_ring_rows=int(s1["ctrl_ring_rows"]),
            duplicate_guard_removed=True,
            pool_plan_path=str(s1["plan_path"]),
            pool_storage_bytes=s1["pool_plan"]["pool_total_storage_bytes"],
            pool_storage_mib=s1["pool_plan"]["pool_total_storage_mib"],
            payload_ceiling_declared_bytes=s1["ledger_reconcile"]["declared_ceiling_bytes"],
            payload_ceiling_released=s1["ledger_reconcile"]["ceiling_released"],
            ledger_after_prefill=s1["ledger_reconcile"]["ledger_after_prefill"],
            adaptation=f"injection-layer {CASE} b{int(s1['nf'])} H1b re-capture: {int(s1['nf'])}-lane official pool.gather_body + in-graph gather/compose + official bucket lower/loss/backward + fresh Arena/Admission/prove/seal + R2 bundled single H2D control/ring",
        )
        summary["all"] = bool(summary["all_snapshots_pass"] and summary["consumers_24"]
                              and summary["canonical_17"] and summary["participation_active_17"]
                              and summary["native_batch_bitwise"]
                              and len(reports) == len(self.pool["buckets"]))
        self._h1b_summary = summary
        self.report["h1b"] = summary
        self.report["ledger"] = self.ledger.report()
        self.report["h1b"]["ledger_report_refreshed"] = True
        self.save()
        print("H1B_COLD_SUMMARY " + json.dumps({
            k: summary[k] for k in ("frames", "buckets", "prefill_seconds", "cold_seconds",
                                    "all_snapshots_pass", "consumers_24", "canonical_17",
                                    "participation_active_17", "native_batch_bitwise", "all")}), flush=True)
    finally:
        restore_rng(rs)
        assert rng_digest(rng_state()) == rng_digest(rs), "h1b init RNG drift"


def _step_h1b(self, step):
    t = self.t
    cur = {}
    t0 = time.perf_counter()
    if self.revoked or self.signature() != self.source_signature:
        raise PR.Rejected("native source generation changed; cold restart required")
    self.bindings.guard(self.values(), stream=torch.musa.current_stream(),
                        generation=self.generation, readers_finished=True)
    assert self.native.training and self.view.training and torch.is_grad_enabled() \
        and not torch.is_inference_mode_enabled()
    t.optimizer.zero_grad(set_to_none=True)
    lr = t.scheduler.get_last_lr()[0]
    gd = time.perf_counter()
    names, capinfo = self._h1b_sampler.next_frames()
    cur["get_data"] = time.perf_counter() - gd
    pf = time.perf_counter()
    nf = int(self._h1b_nf)
    if len(names) != nf:
        raise PR.Rejected(f"h1b {CASE} expected {nf} frames, got {names}")
    metas = []
    for nm in names:
        m = self._h1b_frame_meta.get(nm)
        if m is None:
            raise PR.Rejected(f"h1b frame miss: {nm}")
        metas.append(m)
    nloc = int(metas[0]["nloc"])
    if any(int(m["nloc"]) != nloc for m in metas):
        raise PR.Rejected(f"h1b mixed nloc in batch: {names}")
    n = nf * nloc
    Etot = sum(int(m["e"]) for m in metas)
    cap_needed = _cap_of_edges([int(m["e"]) for m in metas])
    entry = self._h1b_entries.get((n, cap_needed))
    if entry is None:
        raise PR.Rejected(f"h1b bucket miss shape {(n, cap_needed)} frames={names}")
    b = entry["b"]
    lease = entry["lease"]
    ctrl = entry["ctrl"]
    lanes = entry["lanes"]
    frame_bucket_key = entry["frame_bucket_key"]
    tickets = []
    row_ids = []
    for lane, nm in zip(lanes, names):
        tk = lane.select(nm, self._h1b_ctx)
        tickets.append((lane, tk))
        row_ids.append(int(tk.row))
    vals = torch.tensor(row_ids + OPS.ctrl_values(metas, cap_needed), dtype=torch.int64)
    if int(vals.numel()) != int(self._h1b_ctrl_big.numel()):
        raise PR.Rejected(f"h1b control ABI width {int(vals.numel())} != "
                          f"{int(self._h1b_ctrl_big.numel())}")
    ring = self._h1b_ctrl_ring
    if ring is not None:
        idx = self._h1b_ctrl_ring_idx
        if idx == 0 and self._h1b_ctrl_ring_used:
            torch.musa.synchronize()
        ring[idx].copy_(vals)
        self._h1b_ctrl_big.copy_(ring[idx], non_blocking=True)
        self._h1b_ctrl_ring_idx = (idx + 1) % ring.shape[0]
        self._h1b_ctrl_ring_used = True
    else:
        self._h1b_ctrl_big.copy_(vals)
    for lane in lanes:
        lane._refresh()
    for p, g in zip(self.native.parameters(), self.pool["canonical"]):
        p.grad = g
    b.lr = lr
    b.slots.update(lr)
    cur["pool_feed"] = time.perf_counter() - pf
    rp = time.perf_counter()
    lease.replay()
    cur["replay"] = time.perf_counter() - rp
    a0 = time.perf_counter()
    for lane, tk in tickets:
        lane.acknowledge_gather(tk)
        lane.finish(tk)
    cur["pool_feed"] += time.perf_counter() - a0
    out = b.output
    self.report["shape_hits"] += 1
    self.report["ready_hits"] += 1
    self.report["executed_hits"] += 1
    t._g2_current_output = out
    t._g2_current_loss = out[1]
    op = time.perf_counter()
    t._optimizer_step()
    cur["optimizer"] = time.perf_counter() - op
    if DISP_RNG_KEEP:
        _disp_step = int(step) + 1
        if _disp_step % 100 == 0 and _disp_step % 1000 != 0:
            try:
                # v9z: replicate display-step validation sampling RNG consumption
                # (no forward / no .item() sync / no lcurve write).
                t.get_data(is_train=False, task_key=self.task.key)
            except Exception as _disp_exc:
                print(f"DISP_RNG_KEEP_SKIPPED step={_disp_step} task={self.task.key} "
                      f"error={type(_disp_exc).__name__}: {_disp_exc}", flush=True)
    self.report["updates"] += 1
    total = time.perf_counter() - t0
    f6_inject.PHASE_ROWS.append({
        "step": step, "total": total,
        "get_data": cur.get("get_data", 0.0),
        "tap_forward": 0.0, "update": 0.0,
        "pool_feed": cur.get("pool_feed", 0.0),
        "replay": cur.get("replay", 0.0),
        "optimizer": cur.get("optimizer", 0.0)})
    return T.TrainStepResult(task_key=self.task.key, step=step,
                             payload=dict(loss=out[1], more_loss=out[2], cur_lr_sched=lr))



_orig_init = PR.Controller.__init__


def _h1b_init_wrapper(self, t, task):
    _h1b_init(self, t, task)


if POOL_ON and CASE in ("A01", "G06"):
    PR.Controller.__init__ = _h1b_init_wrapper
    PR.Controller.step = _step_h1b

print("B1_INJECT_LOADED " + json.dumps({
    "case": CASE, "adam_mode": ADAM_MODE, "pool_on": POOL_ON,
    "mode": f"{CASE} b4 H1b: in-graph gather/compose + official F6 bucket",
    "batch_size_generic": True}),
      flush=True)
