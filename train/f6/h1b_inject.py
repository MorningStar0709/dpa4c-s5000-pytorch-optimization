"""H1b A08 injection: end-to-end get_data elimination via captured gather.

Built on the v9b A08 Stage1 v1.2 chain (official F6 overlay byte-unchanged):
  * prefill: official sampler-free representative enumeration of all 562 A08
    frames -> tap observed r3 compiled-lower args + checked_frame/InputPool.
  * per-step: native DeepmdDataSystem sampler advances unchanged (same RNG and
    reader progression); a safe context-gated hook captures (sid,setid,fid)
    without materializing/normalizing/uploading the frame
    (h1b_frameid.FrameIdSampler).  pool.select -> stage_control (8B H2D) ->
    captured graph replay (gather_body + official bucket lower/fwd/loss/bwd) ->
    acknowledge_gather -> finish -> native Adam eager/foreach step.
  * captured graph: re-captures each officially cold-admitted bucket with
    pool.gather_body + the bucket's existing r3 compiled lower/maps/slots/
    arena primitives; runs the official D6 admission sequence again for the
    new capture domain (fresh entry Admission/Arena, 24 W1 consumers, 17 grad
    participation, immediate vs replay8/replay32 + metric_gate snapshots).

Official overlay files remain byte-exact; all changes are injection-layer
runtime adaptations (whitebox disclosure):
  - worker-side adapter monkeypatches F6 production_controller methods / uses
    existing official compiled lower, maps, slots and cold_admission checks;
  - pool slot gets tail_padding.hold storage (OPT7_G9_PAD_TAIL=1) and its
    views are rebuilt on the padded slot so compiled kernels keep storage tail;
  - optional H1B_CAP_PLAN=1 imports S5b capacity_patch.py (AST single-function
    runtime rewrite of official production_builder:61 + production_runtime:128
    to plan-driven per-n capacity; official files SHA-pinned and byte-unchanged);
    prefill uses plan caps for checked_frame width / padded / shape_by_name;
  - torch.autograd.graph.set_override_stale_capture_stream(True) if available
    (local CUDA prototype precedent; capture stream hygiene);
  - Adam foreach patch replicating official lowrisk_overlay mechanism.
"""
import dataclasses
import functools
import json
import os
import sys
import time
import types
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
from checked_plan import StepPlan
from preload_graphs import unwrap
from deepmd.pt_expt.train import training as T

# v9r per-step guard fast path: default ON (wrapper exports H1B_FAST_GUARD=1); fail-closed on invalid values.
import h1b_fast_guard as _FAST_GUARD  # noqa: E402
_fg_raw = os.environ.get("H1B_FAST_GUARD", "1")
if _fg_raw == "":
    _fg_raw = "1"
if _fg_raw not in ("0", "1"):
    print(f"[h1b_fast_guard] ERROR: H1B_FAST_GUARD must be 0 or 1, got {_fg_raw!r}",
          file=sys.stderr, flush=True)
    raise SystemExit(2)
os.environ["H1B_FAST_GUARD"] = _fg_raw
if _fg_raw == "1" and _FAST_GUARD.install():
    print("H1B_FAST_GUARD_INSTALLED", flush=True)


def _require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


CASE = os.environ["G2_CASE"]
ADAM_MODE = os.environ.get("H1B_ADAM", "foreach")
_POOL_RAW = os.environ.get("H1B_POOL", "1")
if ADAM_MODE not in ("native", "foreach", "fused"):
    print(f"[h1b_inject] ERROR: H1B_ADAM must be native|foreach|fused, got {ADAM_MODE!r}",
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
_CAP_RAW = os.environ.get("H1B_CAP_PLAN", "0")
if _CAP_RAW not in ("0", "1"):
    print(f"[h1b_inject] ERROR: H1B_CAP_PLAN must be 0|1, got {_CAP_RAW!r}",
          file=sys.stderr, flush=True)
    raise SystemExit(2)
CAP_PLAN = _CAP_RAW == "1"
_CAP_RECEIPT = None
_CAP_BY_N = None
if CAP_PLAN:
    if CASE != "A08":
        print(f"[h1b_inject] ERROR: H1B_CAP_PLAN=1 is A08-only, got {CASE}",
              file=sys.stderr, flush=True)
        raise SystemExit(2)
    import capacity_patch as _CP
    _CAP_RECEIPT = _CP.init()
    _CAP_BY_N = {int(k): int(v) for k, v in _CAP_RECEIPT["caps"].items()}

_P0_RAW = os.environ.get("H1B_P0", "0")
_P1_RAW = os.environ.get("H1B_P1", "0")
if _P0_RAW not in ("0", "1") or _P1_RAW not in ("0", "1"):
    print(f"[h1b_inject] ERROR: H1B_P0/H1B_P1 must be 0|1, got {_P0_RAW!r}/{_P1_RAW!r}",
          file=sys.stderr, flush=True)
    raise SystemExit(2)
P0_DEDUP = _P0_RAW == "1"
P1_PINNED = _P1_RAW == "1"


def _install_pinned_stage_control(pool):
    """Injection-layer P1: resident pinned host row source + async control H2D.

    Each bucket gets an immutable pinned CPU tensor [0..nrows) (row index only).
    stage_control enqueues a non_blocking copy from that never-overwritten source
    and keeps the official _refresh/counts contract. Official input_pool bytes
    are untouched.
    """
    host_info = {}
    for bucket, b in pool.buckets.items():
        nrows = len(b["frame_names"])
        host = torch.arange(nrows, dtype=torch.int64)
        pinned = False
        if pool.device.type != "cpu":
            host = host.pin_memory()
            try:
                pinned = bool(host.is_pinned())
            except Exception:
                pinned = False
        b["_h1b_control_host"] = host
        host_info[bucket[:12]] = {"rows": nrows, "dtype": str(host.dtype),
                                  "shape": list(host.shape), "pinned": pinned}

    def stage_control_pinned(self, ticket):
        b = self._ticket(ticket)
        host = b.get("_h1b_control_host")
        if host is None:
            raise RuntimeError("h1b pinned stage_control missing host source")
        src = host[ticket.row:ticket.row + 1]
        with torch.no_grad():
            b["control"].copy_(src, non_blocking=True)
        self._refresh(ticket.bucket)
        self.counts["control_h2d_bytes"] += 8 if self.device.type != "cpu" else 0

    pool.stage_control = types.MethodType(stage_control_pinned, pool)
    return host_info


def _validate_pinned_stage_control(pool, ctx):
    checks = []
    for bucket, b in pool.buckets.items():
        name = b["frame_names"][0]
        ticket = pool.select(name, ctx)
        pool.stage_control(ticket)
        torch.musa.synchronize()
        got = int(b["control"].item())
        row = int(ticket.row)
        pool.acknowledge_gather(ticket)
        pool.finish(ticket)
        ok = got == row
        checks.append({"bucket": bucket[:12], "frame": name, "row": row,
                       "control": got, "match": ok})
        if not ok:
            raise RuntimeError(f"h1b pinned control validation failed: {checks[-1]}")
    return checks


def _bucket_cap(n, e):
    """Plan-driven capacity in cap-plan mode; legacy 1024 rounding otherwise."""
    if CAP_PLAN:
        cap = _CAP_BY_N.get(int(n))
        if cap is None or int(e) > cap:
            raise RuntimeError(f"h1b cap plan violation n={n} e={e} cap={cap}")
        return cap
    return (int(e) + 1023) // 1024 * 1024


if CASE == "A08":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from h1b_frameid import FrameIdSampler

# --- Adam variant (same as v9b Stage1 v1.2; arm A uses foreach) ---
if ADAM_MODE == "foreach":
    _orig_adam_init = torch.optim.Adam.__init__

    @functools.wraps(_orig_adam_init)
    def _adam_foreach(self, *a, **kw):
        _require(kw.get("fused") in (None, False), "h1b foreach Adam refuses fused=True")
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


def _pack(name, args, labels, ctx, n, width=1024):
    fields = {}
    nones, constants = [], []
    for i, a in enumerate(args):
        if i in (3, 4, 5):
            continue
        if a is None:
            nones.append(i)
        elif isinstance(a, torch.Tensor):
            fields[f"arg.{i}"] = a.detach().cpu().clone()
        else:
            constants.append((i, repr(a)))
    fields["graph.edge_index"] = args[3].detach().cpu().clone()
    fields["graph.edge_vec"] = args[4].detach().cpu().clone()
    fields["graph.edge_mask"] = args[5].detach().cpu().clone()
    for k, v in labels.items():
        if isinstance(v, torch.Tensor):
            fields[f"label.{k}"] = v.detach().cpu().clone()
    frame = checked_frame(name, fields, ctx, n=n, width=width)
    return frame, fields, nones, constants


def _h1b_prefill(controller, t, task):
    start = time.perf_counter()
    rs = rng_state()
    readers = {k: reader_state(unwrap(v)) for k, v in t.training_data_by_task.items()}
    saved_params = list(controller.native.named_parameters())
    param_names = [n for n, _ in saved_params]
    weights = [p.detach().clone() for _, p in saved_params]
    buffers = {n: b.clone() for n, b in controller.native.named_buffers()}
    ds = unwrap(t.training_data_by_task[task.key])
    lr = t.scheduler.get_last_lr()[0]
    names = [n for n, _ in controller.native.named_parameters()]
    canonical = controller.pool["canonical"]
    ctx = {"model_generation": 0, "task": task.key, "phase": "initial",
           "mode": "train", "loss": _loss_ctx(),
           "participation": [n for n, g in zip(names, canonical) if g is not None]}
    frames, shape_by_name, meta = [], {}, {}
    bucket_first = {}
    populations = {}
    try:
        for sid, sub in enumerate(ds.data_systems):
            sub_dirs = list(sub.dirs)
            _require(len(sub_dirs) == 1,
                     f"h1b prefill requires single set per system (sid={sid}, n_dirs={len(sub_dirs)})")
            for setid, setdir in enumerate(sub_dirs):
                pop = sub._load_set(setdir)
                populations[(sid, str(setdir))] = pop
                for fid in range(len(pop["coord"])):
                    name = f"{sid}/{setid}/{fid}"
                    template = {"representative_frame":
                                f"{CASE}/initial/training/train/{sid}/{setid}/{fid}"}
                    inputs, labels = representative(t, task, template)
                    args = _tap_args(controller, inputs, labels, lr)
                    n = args[0].numel()
                    edges = int(args[3].shape[1])
                    cap = _bucket_cap(n, edges)
                    shape = (n, cap)
                    frame, fields, nones, constants = _pack(name, args, labels, ctx, n,
                                                            width=cap)
                    if frame.capacity != cap or frame.edges != edges or edges > cap:
                        raise RuntimeError(
                            f"h1b cap/frame mismatch {name}: n={n} e={edges} cap_frame="
                            f"{frame.capacity} plan_cap={cap}")
                    _require(nones == [i for i, a in enumerate(args) if a is None],
                             f"none-set drift {name}")
                    frames.append(frame)
                    shape_by_name[name] = shape
                    meta[name] = {"nones": nones, "constants": constants,
                                  "n": n, "cap": cap, "edges": edges}
                    bucket_first.setdefault(frame.bucket, (name, args, inputs, labels))
        pool = InputPool(frames, device="musa", ledger=controller.ledger,
                         namespace="h1b")
        # Injection-layer storage adaptation:
        #  * repack each bucket's rows with every field 16-byte aligned. Official
        #    checked_frame packs at 8-byte alignment; Inductor's input-alignment
        #    pass clones misaligned input tensors, which would break the
        #    identity-bound edge_order guard in g1_bucket.ordered.
        #  * allocate tail-padded device data/slot buffers (OPT7_G9_PAD_TAIL=1).
        # Official checked_frame/InputPool bytes and gather_body primitive are
        # unchanged; data matrix/slot carry identical field bytes.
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
            row_bytes = (cursor + 15) // 16 * 16
            cpu = torch.zeros((len(rows), row_bytes), dtype=torch.uint8)
            for ri, nm in enumerate(rows):
                f = frame_by_name[nm]
                arr = np.zeros(row_bytes, dtype=np.uint8)
                for s in f.specs:
                    off = new_offsets[s.name]
                    arr[off:off + s.size] = np.frombuffer(
                        f.payload[s.offset:s.offset + s.size], dtype=np.uint8)
                cpu[ri] = torch.from_numpy(arr)
            data = tail_padding.hold(cpu.to("musa"))
            slot = tail_padding.hold(torch.empty(row_bytes, dtype=torch.uint8, device="musa"))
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
        pinned_info, pinned_checks = None, None
        if P1_PINNED:
            pinned_info = _install_pinned_stage_control(pool)
            pinned_checks = _validate_pinned_stage_control(pool, ctx)
        # --- fail-closed parity probes (per bucket representative) ---
        probes = []
        for bucket, (name, args, inputs, labels) in bucket_first.items():
            cap = _bucket_cap(args[0].numel(), args[3].shape[1])
            pa = padded(args, cap)
            edge = pa[3][1]
            empty = torch.empty((edge.numel(), 0), device=edge.device, dtype=torch.float32)
            values = torch.empty((edge.numel(), 0), device=edge.device, dtype=torch.float32)
            token = StepPlan(0).prepare([(empty, 0, edge, values)])[0]
            ticket = pool.select(name, ctx)
            views = dict(pool.copy(ticket))
            pool.finish(ticket)
            order_ok = bool(torch.equal(views["prepared.destination_order"], token.order))
            ids_ok = bool(torch.equal(views["prepared.destination_ids"], token.sorted_ids))
            args_ok = True
            for i, dst in enumerate(pa):
                if not isinstance(dst, torch.Tensor):
                    continue
                src = (views["graph.edge_index"] if i == 3 else
                       views["graph.edge_vec"] if i == 4 else
                       views["graph.edge_mask"] if i == 5 else views[f"arg.{i}"])
                args_ok &= bool(torch.equal(src, dst))
            lab_ok = all(bool(torch.equal(views[f"label.{k}"], v))
                         for k, v in labels.items() if isinstance(v, torch.Tensor))
            probes.append({"bucket": bucket[:12], "frame": name,
                           "order_bitwise": order_ok, "ids_bitwise": ids_ok,
                           "args_bitwise": args_ok, "labels_bitwise": lab_ok})
            if not (order_ok and ids_ok and args_ok and lab_ok):
                raise RuntimeError(f"h1b prefill parity probe FAILED: {probes[-1]}")
        # constants invariant per bucket (baked into the captured graph)
        by_bucket = {}
        for frame in frames:
            by_bucket.setdefault(frame.bucket, []).append(meta[frame.name]["constants"])
        for bucket, consts in by_bucket.items():
            _require(all(c == consts[0] for c in consts), f"constants drift {bucket[:12]}")
        # Shape -> pool bucket key map (exact one per ABI shape)
        shape_to_bucket = {}
        for pkey, b in pool.buckets.items():
            f0 = b["frame_names"][0]
            sh = shape_by_name[f0]
            _require(sh not in shape_to_bucket, f"duplicate shape bucket {sh}")
            shape_to_bucket[sh] = pkey
        summary = dict(pool=pool, ctx=ctx, shape_to_bucket=shape_to_bucket,
                       shape_by_name=shape_by_name, meta=meta,
                       bucket_first=bucket_first, populations=populations,
                       probes=probes, prefill_seconds=time.perf_counter() - start,
                       frames=len(frames), pinned_control_info=pinned_info,
                       pinned_control_checks=pinned_checks)
    finally:
        restore_rng(rs)
        _require(rng_digest(rng_state()) == rng_digest(rs), "prefill RNG drift")
        _require(readers == {k: reader_state(unwrap(v))
                             for k, v in t.training_data_by_task.items()}, "reader drift")
        current_params = list(controller.native.named_parameters())
        _require(len(current_params) == len(weights)
                 and [n for n, _ in current_params] == param_names,
                 "param drift (count/name set changed)")
        _require(all(torch.equal(p, w) for (_, p), w in zip(current_params, weights)),
                 "param drift")
        current_buffers = dict(controller.native.named_buffers())
        _require(len(current_buffers) == len(buffers)
                 and set(current_buffers) == set(buffers),
                 "buffer drift (key set changed)")
        _require(all(torch.equal(current_buffers[n], buffers[n]) for n in buffers),
                 "buffer drift")
    return summary


def _frame_short(item):
    parts = item["representative_frame"].split("/")
    sid, setid, fid = int(parts[-3]), int(parts[-2]), int(parts[-1])
    return f"{sid}/{setid}/{fid}"


def _build_h1b_capture(controller, t, task, s1, b):
    """Re-capture one official bucket with pool.gather_body + bucket body.

    Uses the bucket's existing compiled lower/maps/slots/arena primitives,
    replaces args/labels/edge tokens with pool slot views, and re-runs the
    official cold admission sequence for the new capture domain.
    """
    from cold_admission import observe, snapshot, prove, seal, AuditRejected
    from generated_arena import Arena

    pool = s1["pool"]
    pkey = None
    plan_item = None
    plan = controller.pool["plan"]
    shape = (b.n, b.args[3].shape[1])
    pkey = s1["shape_to_bucket"].get(shape)
    if pkey is None:
        raise RuntimeError(f"h1b: no pool bucket for shape {shape}")
    for item in plan["buckets"]:
        if int(item["n"]) == int(b.n) and int(item["e_capacity"]) == int(shape[1]):
            plan_item = item
            break
    if plan_item is None:
        raise RuntimeError(f"h1b: no plan bucket for shape {shape}")
    rep_name = _frame_short(plan_item)
    if rep_name not in pool.frames or pool.frames[rep_name][0] != pkey:
        raise RuntimeError(f"h1b: representative frame {rep_name} not in pool bucket {pkey[:12]}")
    views = pool.buckets[pkey]["views"]
    old_args = list(b.args)
    old_labels = dict(b.labels)
    lr = t.scheduler.get_last_lr()[0]
    # Build pool-backed args preserving non-tensor/None positions and grad flags.
    new_args = []
    leaf_grads = {}
    for i, a in enumerate(old_args):
        if i in (3, 4, 5):
            fld = ("graph.edge_index", "graph.edge_vec", "graph.edge_mask")[i - 3]
        elif isinstance(a, torch.Tensor):
            fld = f"arg.{i}"
        else:
            new_args.append(None if a is None else a)
            continue
        if fld not in views:
            raise RuntimeError(f"h1b: pool field missing {fld} (arg {i})")
        v = views[fld]
        if tuple(v.shape) != tuple(a.shape) or v.dtype != a.dtype:
            raise RuntimeError(f"h1b: ABI mismatch {fld}: pool {tuple(v.shape)}/{v.dtype} vs bucket {tuple(a.shape)}/{a.dtype}")
        if not v.is_contiguous():
            raise RuntimeError(f"h1b: non-contiguous pool view {fld}")
        if tuple(v.stride()) != tuple(a.stride()):
            raise RuntimeError(f"h1b: stride mismatch {fld}: pool {v.stride()} vs bucket {a.stride()}")
        if int(v.data_ptr()) % 16 != 0:
            raise RuntimeError(f"h1b: 16-byte alignment required for {fld}: ptr={v.data_ptr()}")
        if a.requires_grad:
            v.requires_grad_(True)
            if not v.is_leaf:
                raise RuntimeError(f"h1b: grad view not leaf {fld}")
            v.grad = tail_padding.zeros_like(v)
            leaf_grads[i] = v.grad
        new_args.append(v)
    new_labels = {}
    for k, a in old_labels.items():
        if isinstance(a, torch.Tensor):
            fld = f"label.{k}"
            if fld not in views:
                raise RuntimeError(f"h1b: pool label field missing {fld}")
            v = views[fld]
            if tuple(v.shape) != tuple(a.shape) or v.dtype != a.dtype:
                raise RuntimeError(f"h1b: label ABI mismatch {fld}")
            if not v.is_contiguous() or tuple(v.stride()) != tuple(a.stride()):
                raise RuntimeError(f"h1b: label stride/contig mismatch {fld}")
            if int(v.data_ptr()) % 16 != 0:
                raise RuntimeError(f"h1b: 16-byte alignment required for {fld}")
            new_labels[k] = v
        else:
            new_labels[k] = a
    old_eo, old_ei = b.edge_order, b.edge_ids
    b.args = new_args
    b.labels = new_labels
    b.edge_order = views["prepared.destination_order"]
    b.edge_ids = views["prepared.destination_ids"]
    for fld, v, old in (("prepared.destination_order", b.edge_order, old_eo),
                        ("prepared.destination_ids", b.edge_ids, old_ei)):
        if tuple(v.shape) != tuple(old.shape) or v.dtype != old.dtype or not v.is_contiguous():
            raise RuntimeError(f"h1b: edge token mismatch {fld}: {tuple(v.shape)}/{v.dtype} vs {tuple(old.shape)}/{old.dtype}")
    b.edge_stamp = stamp(b.args[3][1])
    b.edge_parent_stamp = stamp(b.args[3])
    b.lr = lr
    b.slots.update(lr)
    b._h1b_pkey = pkey
    b._h1b_leaf_grads = leaf_grads

    def h1b_body(mode, b=b, pool=pool, pkey=pkey):
        if b.arena is not None:
            b.arena.begin(mode)
        pool.gather_body(pkey)
        # refresh Python-side stamps for Bucket.ordered after slot write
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

    # Native reference snapshot on the official representative_frame dataset
    # content (same frame content as the H1b pool slot; plan payload snapshots
    # are last_batch provenance and may belong to a different frame/order).
    t.wrapper = controller.native
    tmpl = {"representative_frame": f"{CASE}/initial/training/train/{rep_name}"}
    inputs_ref, labels_ref = representative(t, task, tmpl)
    t.optimizer.zero_grad(set_to_none=True)
    out_ref = controller.native(**inputs_ref, cur_lr=lr, label=labels_ref,
                                task_key=task.key)
    out_ref[1].backward()
    torch.musa.synchronize()
    reference = snapshot(out_ref, list(controller.native.parameters()))
    t.optimizer.zero_grad(set_to_none=True)

    # Capture body on the private train view (official build convention).
    t.wrapper = controller.view
    # Fresh entry Admission for the new capture domain: clear the maps cache
    # so entry_guard.activate(maps) creates a new admission for observe/prove.
    b.maps._automatic_entry_admission = None
    fresh_arena = Arena(limit=1024**3, maps=b.maps)
    b.arena = fresh_arena
    b.cold_stage = "h1b-activate"
    b.activate()  # patches view raw.forward/loss; arena.activate -> fresh entry admission
    admission = fresh_arena.entry_admission
    b.entry_admission = admission

    # Open a pool ticket for the representative frame; stage_control OUTSIDE
    # capture/replay; ticket kept active through cold checks and closed after.
    ticket = pool.select(rep_name, s1["ctx"])
    pool.stage_control(ticket)
    torch.musa.synchronize()
    ticket_acked = False
    ticket_finished = False
    try:
        with observe(admission):
            b.body("warm")
        torch.musa.synchronize()
        # re-activate arena for record phase (same admission)
        b.arena.activate()
        b.body("record")
        torch.musa.synchronize()
        temporary = {v.untyped_storage()._cdata for _, v in b.arena.slots}
        _require(all(g is None or g.untyped_storage()._cdata not in temporary
                     for g in b.canonical), "canonical grad aliases arena temp")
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
                n: repr(tok._stamps[0]) for n, tok in b.maps.tokens.items()}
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
            n: repr(tok._stamps[0]) for n, tok in b.maps.tokens.items()}
        pool.acknowledge_gather(ticket)
        ticket_acked = True
        pool.finish(ticket)
        ticket_finished = True
    except BaseException as exc:
        cleanup_errors = []
        if not ticket_acked:
            try:
                pool.acknowledge_gather(ticket)
                ticket_acked = True
            except Exception as cleanup_exc:
                cleanup_errors.append(
                    f"acknowledge_gather: {type(cleanup_exc).__name__}: {cleanup_exc}")
        if not ticket_finished:
            try:
                pool.finish(ticket)
                ticket_finished = True
            except Exception as cleanup_exc:
                cleanup_errors.append(
                    f"finish: {type(cleanup_exc).__name__}: {cleanup_exc}")
        if cleanup_errors:
            print(f"[h1b_inject] ERROR: ticket cleanup failed (ticket={ticket!r}); "
                  f"cleanup={' | '.join(cleanup_errors)}; "
                  f"original={type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
        raise
    # New capture lease (official CaptureLease guard over pool-backed dynamic slots)
    def dynamic(b=b):
        return {**{'arg:' + str(i): x for i, x in enumerate(b.args)
                   if isinstance(x, torch.Tensor)},
                **{'label:' + k: x for k, x in b.labels.items()
                   if isinstance(x, torch.Tensor)},
                **{'scratch:' + str(i): x for i, (_, x) in enumerate(b.arena.slots)},
                **{'loss:' + k: x for k, x in b.slots.slots.items()},
                'edge-order': b.edge_order, 'edge-ids': b.edge_ids,
                'pool-control': pool.buckets[pkey]['control']}

    proof = b.entry_admission
    _require(proof["validated_sources"], "h1b capture proof missing validated_sources")
    sources = {p: e["sha256"] for p, e in proof["sources"].items()
               if e["sha256"] in proof["validated_sources"]}
    from capture_lease import CaptureLease
    lease = CaptureLease(graph, b.maps, controller.view, b.raw, dynamic,
                         (b, b.lower, b.arena, b.output, proof, pool),
                         sources)
    snapshots = b.cold_proof.get("snapshots", {})
    report = dict(
        bucket=pkey[:12], frame=rep_name, n=int(b.n), capacity=int(shape[1]),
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
        leaf_grads=len(leaf_grads),
        memory={k: b.memory[k] for k in ("capture_allocated_delta", "arena_bytes",
                                         "free_before_capture", "free_after_capture",
                                         "free_after_three_replays")},
    )
    return lease, report


def _h1b_init(self, t, task):
    _orig_init(self, t, task)
    if not (POOL_ON and CASE == "A08"):
        return
    start = time.perf_counter()
    s1 = _h1b_prefill(self, t, task)
    pool = s1["pool"]
    # Close/detach old official capture leases before replacing graphs.
    old_leases = list(self.pool["leases"])
    for lease in old_leases:
        try:
            lease.revoke()
            lease.close()
            lease.parts = ()
        except Exception as exc:
            lease_id = getattr(lease, "id", None) or hex(id(lease))
            print(f"[h1b_inject] ERROR: old capture lease revoke failed "
                  f"(lease_id={lease_id}): {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            raise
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
    # Replace Controller bindings/leases/by_shape with H1b capture domain.
    self.pool["leases"] = new_leases
    self.by_shape = {(b.n, b.args[3].shape[1]): (b, l) for b, l in zip(self.pool["buckets"], new_leases)}
    self._h1b_pool = pool
    self._h1b_ctx = s1["ctx"]
    self._h1b_by_bucket = {b._h1b_pkey: (b, l) for b, l in zip(self.pool["buckets"], new_leases)}
    ds = unwrap(t.training_data_by_task[task.key])
    sampler = FrameIdSampler(ds)
    for (sid, setdir_str), pop in s1["populations"].items():
        sampler.register_population(sid, setdir_str, pop)
    sampler.install()
    self._h1b_sampler = sampler
    # Group captures under official Generations lifecycle (mode/load revoke).
    if getattr(self, "group", None) is not None:
        for l in new_leases:
            self.group.add(l)
    summary = dict(
        kind="h1b-inject/1",
        frames=s1["frames"],
        buckets=len(self.pool["buckets"]),
        prefill_seconds=round(s1["prefill_seconds"], 4),
        prefill_probes=s1["probes"],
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
        adaptation="injection-layer re-capture using official pool.gather_body + bucket lower/loss/backward + fresh Arena/Admission/prove/seal",
    )
    cap_plan = {"enabled": bool(CAP_PLAN)}
    if CAP_PLAN:
        cap_plan.update({
            "plan_sha256": _CAP_RECEIPT["plan_sha256"],
            "caps": {str(k): int(v) for k, v in sorted(_CAP_BY_N.items())},
            "patch": _CAP_RECEIPT,
            "frame_edges": {name: int(m["edges"]) for name, m in s1["meta"].items()},
            "frame_capacity": {name: int(m["cap"]) for name, m in s1["meta"].items()},
        })
    summary["cap_plan"] = cap_plan
    summary["p0_guard_dedup"] = bool(P0_DEDUP)
    summary["p1_pinned_stage_control"] = bool(P1_PINNED)
    if P1_PINNED:
        summary["pinned_stage_control"] = {
            "enabled": True, "non_blocking": True,
            "buckets": s1["pinned_control_info"],
            "checks": s1["pinned_control_checks"],
            "all_checks_pass": all(c["match"] for c in s1["pinned_control_checks"]),
        }
    summary["all"] = bool(summary["all_snapshots_pass"] and summary["consumers_24"]
                          and summary["canonical_17"] and summary["participation_active_17"]
                          and len(reports) == 9)
    self._h1b_summary = summary
    self.report["h1b"] = summary
    self.save()
    print("H1B_COLD_SUMMARY " + json.dumps({
        k: summary[k] for k in ("frames", "buckets", "prefill_seconds", "cold_seconds",
                                "all_snapshots_pass", "consumers_24", "canonical_17",
                                "participation_active_17", "all")}), flush=True)


def _step_h1b(self, step):
    t = self.t
    cur = {}
    t0 = time.perf_counter()
    if self.revoked or self.signature() != self.source_signature:
        raise PR.Rejected("native source generation changed; cold restart required")
    self.bindings.guard(self.values(), stream=torch.musa.current_stream(),
                        generation=self.generation, readers_finished=True)
    _require(self.native.training and self.view.training and torch.is_grad_enabled()
             and not torch.is_inference_mode_enabled(),
             "h1b step requires training mode with gradients enabled")
    t.optimizer.zero_grad(set_to_none=True)
    lr = t.scheduler.get_last_lr()[0]
    gd = time.perf_counter()
    name, _ = self._h1b_sampler.next_frame()
    cur["get_data"] = time.perf_counter() - gd
    pf = time.perf_counter()
    if name not in self._h1b_pool.frames:
        raise PR.Rejected(f"h1b frame cache miss: {name}")
    key = self._h1b_pool.frames[name][0]
    pair = self._h1b_by_bucket.get(key)
    if pair is None:
        raise PR.Rejected(f"h1b bucket missing for frame {name}")
    b, lease = pair
    ticket = None
    ticket_acked = False
    ticket_finished = False
    try:
        ticket = self._h1b_pool.select(name, self._h1b_ctx)
        self._h1b_pool.stage_control(ticket)
        for p, g in zip(self.native.parameters(), self.pool["canonical"]):
            p.grad = g
        b.lr = lr
        b.slots.update(lr)
        cur["pool_feed"] = time.perf_counter() - pf
        rp = time.perf_counter()
        # P0: CaptureLease.replay() calls self.guard() as its first statement;
        # keeping the outer lease.guard() was a pure duplicate (~2ms host).
        if not P0_DEDUP:
            lease.guard()
        lease.replay()
        cur["replay"] = time.perf_counter() - rp
        a0 = time.perf_counter()
        self._h1b_pool.acknowledge_gather(ticket)
        ticket_acked = True
        self._h1b_pool.finish(ticket)
        ticket_finished = True
        cur["pool_feed"] += time.perf_counter() - a0
    except BaseException as exc:
        cleanup_errors = []
        if ticket is not None:
            if not ticket_acked:
                try:
                    self._h1b_pool.acknowledge_gather(ticket)
                    ticket_acked = True
                except Exception as cleanup_exc:
                    cleanup_errors.append(
                        f"acknowledge_gather: {type(cleanup_exc).__name__}: {cleanup_exc}")
            if not ticket_finished:
                try:
                    self._h1b_pool.finish(ticket)
                    ticket_finished = True
                except Exception as cleanup_exc:
                    cleanup_errors.append(
                        f"finish: {type(cleanup_exc).__name__}: {cleanup_exc}")
        if cleanup_errors:
            print(f"[h1b_inject] ERROR: ticket cleanup failed (ticket={ticket!r}); "
                  f"cleanup={' | '.join(cleanup_errors)}; "
                  f"original={type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
        raise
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


def _init_h1b_wrapper(self, t, task):
    _h1b_init(self, t, task)


if POOL_ON and CASE == "A08":
    PR.Controller.__init__ = _init_h1b_wrapper
    PR.Controller.step = _step_h1b

print("H1B_INJECT_LOADED " + json.dumps({
    "case": CASE, "adam_mode": ADAM_MODE, "pool_on": POOL_ON,
    "cap_plan": CAP_PLAN,
    "caps": ({str(k): int(v) for k, v in sorted(_CAP_BY_N.items())} if CAP_PLAN else None),
    "p0_guard_dedup": P0_DEDUP, "p1_pinned_stage_control": P1_PINNED}),
      flush=True)
