"""A01 b4 per-frame prefill fields + static-shape batch composition ops.

Pure torch/numpy helpers shared by the local CUDA prototype and the S5000
injection layer (no runtime-overlay imports at module import time).

Composition semantics (verified bitwise against native 4-frame batches; the
same construction is batch-size generic for N frames, N = len(views)):
  * each frame's dense neighbor graph is frame-independent and stored as a
    fixed-width row (edge_index/edge_vec/edge_mask + local order/counts);
  * an N-frame batch is the ordered concatenation of the N frames' edges
    with node-index offsets frame*nloc, padded with zeros/mask=false to the
    official bucket capacity;
  * prepared destination/source permutation and row_ptr are assembled from the
    per-frame local orders/counts plus the padding edge block (dst/src=0,
    edge ids E_total..capacity-1), matching official checked_frame semantics
    over the full padded capacity.
All runtime-varying lengths (pad, e0..e{N-1}, E_total, c0d, c0s) live in a tiny
int64 control tensor so the captured graph shape is static.  The control ABI is
[pad, e_0..e_{N-1}, E_total, c0d, c0s] (N+4 int64); N=4 reproduces the shipped
b4 layout byte-for-byte.
"""
from __future__ import annotations

import numpy as np
import torch


def extract_frame_from_population(pop, fid, nloc, rcut, pair_excl=None):
    """Build one frame's graph fields on CPU with the native dense builder."""
    from deepmd.dpmodel.utils.neighbor_graph import build_neighbor_graph

    coord = torch.from_numpy(np.asarray(pop["coord"][fid], dtype=np.float64)).reshape(1, nloc, 3)
    atype = torch.from_numpy(np.asarray(pop["type"][fid], dtype=np.int64)).reshape(1, nloc)
    box_np = pop.get("box")
    box = None
    if box_np is not None:
        box = torch.from_numpy(np.asarray(box_np[fid], dtype=np.float64)).reshape(1, 9)
    ng = build_neighbor_graph(coord, atype, box, float(rcut), with_csr=False, pair_excl=pair_excl)
    mask = ng.edge_mask.to(bool)
    e = int(mask.sum().item())
    if e <= 0:
        raise RuntimeError(f"empty neighbor graph frame fid={fid}")
    if not bool(mask[:e].all()) or bool(mask[e:].any()):
        raise RuntimeError(f"dense builder guard layout unexpected fid={fid}")
    ei = ng.edge_index[:, :e].detach().to(torch.int64).cpu().clone()
    ev = ng.edge_vec[:e].detach().to(torch.float64).cpu().clone()
    if ei.shape != (2, e) or ev.shape != (e, 3):
        raise RuntimeError(f"neighbor graph shape mismatch fid={fid}: {tuple(ei.shape)} {tuple(ev.shape)}")
    if bool((ei < 0).any()) or bool((ei >= nloc).any()):
        raise RuntimeError(f"neighbor graph index out of local range fid={fid}")
    ids = torch.arange(e, dtype=torch.int64)
    dkey = ei[1] * (e + 1) + ids
    skey = ei[0] * (e + 1) + ids
    dord = torch.argsort(dkey, stable=True)
    sord = torch.argsort(skey, stable=True)
    dids = ei[1][dord]
    sids = ei[0][sord]
    dcnt = torch.bincount(ei[1], minlength=nloc).to(torch.int64)
    scnt = torch.bincount(ei[0], minlength=nloc).to(torch.int64)
    c0d = int((ei[1] == 0).sum().item())
    c0s = int((ei[0] == 0).sum().item())
    energy = torch.from_numpy(np.asarray(pop["energy"][fid], dtype=np.float64)).reshape(1, 1).clone()
    force = torch.from_numpy(np.asarray(pop["force"][fid], dtype=np.float64)).reshape(1, -1).clone()
    if force.shape[1] != nloc * 3:
        raise RuntimeError(f"force width mismatch fid={fid}: {tuple(force.shape)} vs {nloc*3}")
    return dict(
        fid=int(fid), nloc=int(nloc), e=e,
        ei=ei, ev=ev, em=torch.ones(e, dtype=torch.bool),
        atype=atype.reshape(nloc).clone(), energy=energy, force=force,
        dord=dord, dids=dids, dcnt=dcnt, c0d=c0d,
        sord=sord, sids=sids, scnt=scnt, c0s=c0s,
    )



def extract_system_frames_gpu(pop, nloc, rcut, device, chunk=16, pair_excl=None):
    """Batch-build all frames of one system on ``device`` with the dense builder.

    Runs the same native builder kernel used by model forward in ceil(chunk)
    device calls (instead of one per frame), then slices the frame-major real
    edges back into per-frame CPU dictionaries. Labels/types come from the raw
    population arrays (bitwise same as native normalize_batch).
    """
    from deepmd.dpmodel.utils.neighbor_graph import build_neighbor_graph
    nframes = int(pop["coord"].shape[0])
    type_arr = np.asarray(pop["type"])
    atype0 = type_arr[0].astype(np.int64)
    if not np.all(type_arr == type_arr[0:1]):
        raise RuntimeError("h1b-a01 requires constant atom types across frames")
    out = []
    dev = torch.device(device)
    for start in range(0, nframes, int(chunk)):
        end = min(nframes, start + int(chunk))
        cf = end - start
        coord = torch.from_numpy(np.ascontiguousarray(pop["coord"][start:end], dtype=np.float64)).reshape(cf, nloc, 3).to(dev)
        atype = torch.from_numpy(np.ascontiguousarray(type_arr[start:end], dtype=np.int64)).reshape(cf, nloc).to(dev)
        box_np = pop.get("box")
        box = None
        if box_np is not None:
            box = torch.from_numpy(np.ascontiguousarray(box_np[start:end], dtype=np.float64)).reshape(cf, 9).to(dev)
        ng = build_neighbor_graph(coord, atype, box, float(rcut), with_csr=False, pair_excl=pair_excl)
        mask = ng.edge_mask.detach().to("cpu").to(torch.bool)
        real = int(mask.sum().item())
        if real <= 0 or not bool(mask[:real].all()) or bool(mask[real:].any()):
            raise RuntimeError(f"dense builder guard layout unexpected chunk {start}:{end}")
        ei_all = ng.edge_index[:, :real].detach().to(torch.int64).cpu().clone()
        ev_all = ng.edge_vec[:real].detach().to(torch.float64).cpu().clone()
        fids_per_edge = ei_all[1] // int(nloc)
        counts = torch.bincount(fids_per_edge, minlength=cf).tolist()
        if sum(counts) != real:
            raise RuntimeError("edge frame split count mismatch")
        if any(int(c) <= 0 for c in counts):
            raise RuntimeError(f"empty frame neighbor graph in chunk {start}:{end}")
        # verify frame-major contiguous blocks
        cur = 0
        for j, c in enumerate(counts):
            if not bool((fids_per_edge[cur:cur + c] == j).all()):
                raise RuntimeError(f"non-frame-major edges in chunk {start}:{end} frame {j}")
            cur += c
        cur = 0
        for j, c in enumerate(counts):
            fid = start + j
            ei = ei_all[:, cur:cur + c] - j * int(nloc)
            ev = ev_all[cur:cur + c].clone()
            cur += c
            if bool((ei < 0).any()) or bool((ei >= int(nloc)).any()):
                raise RuntimeError(f"local neighbor index out of range fid={fid}")
            e = int(c)
            ids = torch.arange(e, dtype=torch.int64)
            dkey = ei[1] * (e + 1) + ids
            skey = ei[0] * (e + 1) + ids
            dord = torch.argsort(dkey, stable=True)
            sord = torch.argsort(skey, stable=True)
            dids = ei[1][dord]
            sids = ei[0][sord]
            dcnt = torch.bincount(ei[1], minlength=int(nloc)).to(torch.int64)
            scnt = torch.bincount(ei[0], minlength=int(nloc)).to(torch.int64)
            c0d = int((ei[1] == 0).sum().item())
            c0s = int((ei[0] == 0).sum().item())
            energy = torch.from_numpy(np.asarray(pop["energy"][fid], dtype=np.float64)).reshape(1, 1).clone()
            force = torch.from_numpy(np.asarray(pop["force"][fid], dtype=np.float64)).reshape(1, -1).clone()
            if force.shape[1] != int(nloc) * 3:
                raise RuntimeError(f"force width mismatch fid={fid}")
            out.append(dict(
                fid=int(fid), nloc=int(nloc), e=e,
                ei=ei, ev=ev, em=torch.ones(e, dtype=torch.bool),
                atype=torch.from_numpy(atype0.copy()),
                energy=energy, force=force,
                dord=dord, dids=dids, dcnt=dcnt, c0d=c0d,
                sord=sord, sids=sids, scnt=scnt, c0s=c0s,
            ))
    return out

def make_frame_fields(raw, W):
    """Pack one frame into fixed-width checked_frame fields (all CPU tensors)."""
    W = int(W)
    e = int(raw["e"])
    if e > W:
        raise RuntimeError(f"frame e={e} exceeds width W={W}")
    ei = torch.zeros((2, W), dtype=torch.int64)
    ev = torch.zeros((W, 3), dtype=torch.float64)
    em = torch.zeros((W,), dtype=torch.bool)
    ei[:, :e] = raw["ei"]
    ev[:e] = raw["ev"]
    em[:e] = True
    dord = torch.zeros((W,), dtype=torch.int64)
    dord[:e] = raw["dord"]
    sord = torch.zeros((W,), dtype=torch.int64)
    sord[:e] = raw["sord"]
    return {
        "graph.edge_index": ei,
        "graph.edge_vec": ev,
        "graph.edge_mask": em,
        "label.energy": raw["energy"].reshape(1, 1),
        "label.force": raw["force"].reshape(1, -1),
        "h1b.dst_order": dord,
        "h1b.src_order": sord,
        "h1b.dst_counts": raw["dcnt"].reshape(-1),
        "h1b.src_counts": raw["scnt"].reshape(-1),
    }


def frame_meta(raw):
    return dict(fid=int(raw["fid"]), nloc=int(raw["nloc"]), e=int(raw["e"]),
                c0d=int(raw["c0d"]), c0s=int(raw["c0s"]))


def ctrl_values(metas, cap):
    """Control scalars [pad, e_0..e_{N-1}, Etot, c0d, c0s] (N+4 int64)."""
    nf = len(metas)
    if nf < 1:
        raise RuntimeError("batch must have at least one frame")
    es = [int(m["e"]) for m in metas]
    Etot = sum(es)
    pad = int(cap) - Etot
    if pad < 0:
        raise RuntimeError(f"capacity {cap} below edge total {Etot}")
    return [pad] + es + [Etot, int(metas[0]["c0d"]), int(metas[0]["c0s"])]


def _compose_batch_into_orig(bufs, views, ctrl, nloc, W, cap, n):
    """Run the static-shape batch composition and write into fixed buffers.

    Batch-size generic: ``views`` holds the N per-frame row views (N = number of
    lanes) and ``ctrl`` the N+4 control scalars of :func:`ctrl_values`.  N=4
    reproduces the shipped b4 composition exactly; N=1 (b1) is the single-frame
    degenerate case (head / pad / frame-0 tail only).

    Must be called with torch.no_grad() by the caller (or wraps it itself).
    ``bufs`` must contain preallocated tensors:
      edge_index (2,cap) int64, edge_vec (cap,3) float64, edge_mask (cap,) bool,
      energy (N,1) float64, force (N,3*nloc) float64,
      dst_order/dst_ids (cap,) int64, dst_rowptr (n+1,) int64,
      src_order/src_ids (cap,) int64, src_rowptr (n+1,) int64,
      pos (cap,) int64 arange, and zero sentinels z_ei(2,1), z_ev(1,3),
      z_em(1,), z_ord(1,).
    """
    nloc = int(nloc)
    W = int(W)
    cap = int(cap)
    n = int(n)
    nf = len(views)
    if nf < 1:
        raise RuntimeError("compose requires at least one frame view")
    if n != nf * nloc:
        raise RuntimeError(f"compose expects n == {nf} * nloc, got n={n} nloc={nloc}")
    if not torch.is_tensor(ctrl):
        ctrl = torch.as_tensor(ctrl, dtype=torch.int64)
    if int(ctrl.numel()) != nf + 4:
        raise RuntimeError(f"ctrl must hold {nf + 4} scalars, got {int(ctrl.numel())}")
    dev = bufs["edge_index"].device
    pos = bufs["pos"]
    pad = ctrl[0]
    es = [ctrl[1 + i] for i in range(nf)]
    Etot = ctrl[1 + nf]
    c0d = ctrl[2 + nf]
    c0s = ctrl[3 + nf]
    zero_i = torch.zeros_like(pos)
    sentinel = nf * W

    # prefix[i] = e_0 + ... + e_{i-1} (device scalars, i = 1..nf-1): frame i
    # starts at prefix[i]; frame 0 starts at 0.
    prefix = []
    acc = None
    for i in range(nf - 1):
        acc = es[0] if acc is None else acc + es[i]
        prefix.append(acc)

    # --- edge fields ---
    real = pos < Etot
    frame = zero_i
    for i, s in enumerate(prefix, start=1):
        frame = frame + (pos >= s).to(torch.int64)
    start = zero_i
    for i, s in enumerate(prefix, start=1):
        start = start + (pos >= s).to(torch.int64) * es[i - 1]
    local = pos - start
    src = torch.where(real, frame * W + local, torch.full_like(pos, sentinel))
    ei_cat = torch.cat([views[i]["graph.edge_index"] for i in range(nf)] + [bufs["z_ei"]], dim=1)
    ev_cat = torch.cat([views[i]["graph.edge_vec"] for i in range(nf)] + [bufs["z_ev"]], dim=0)
    em_cat = torch.cat([views[i]["graph.edge_mask"] for i in range(nf)] + [bufs["z_em"]], dim=0)
    ei_sel = torch.index_select(ei_cat, 1, src)
    node_off = torch.where(real, frame * nloc, zero_i)
    ei_out = ei_sel + node_off.unsqueeze(0)
    ev_out = torch.index_select(ev_cat, 0, src)
    em_out = torch.index_select(em_cat, 0, src)

    # --- labels ---
    energy_out = torch.cat([views[i]["label.energy"] for i in range(nf)], dim=0)
    force_out = torch.cat([views[i]["label.force"] for i in range(nf)], dim=0)

    # --- prepared destination/source orders ---
    out_orders = {}
    for side, key, cntkey, c0 in (("dst", "h1b.dst_order", "h1b.dst_counts", c0d),
                                  ("src", "h1b.src_order", "h1b.src_counts", c0s)):
        # Segment thresholds (positions are consumed in this order):
        #   seg 0  [0, c0)            frame-0 rows whose endpoint is node 0
        #   seg 1  [c0, c0+pad)       padding edges (endpoint 0, ids Etot..cap-1)
        #   seg 2  [c0+pad, pad+e_0)  remaining frame-0 rows
        #   seg k  [pad+prefix[j], ..) frame j = k-2 rows (j = 1..nf-1)
        if nf == 1:
            # single frame (b1): head [0,c0) / pad [c0,c0+pad) / tail [c0+pad,cap)
            seg = (pos >= c0).to(torch.int64) + (pos >= (c0 + pad)).to(torch.int64)
            src_ord = torch.where(seg == 0, pos,
                      torch.where(seg == 1, torch.full_like(pos, sentinel),
                                  pos - pad))
            add = torch.where(seg == 0, zero_i,
                  torch.where(seg == 1, Etot + (pos - c0), zero_i))
        else:
            thresholds = [c0, c0 + pad]
            for i in range(1, nf):
                thresholds.append(pad + prefix[i - 1])
            seg = zero_i
            for t in thresholds:
                seg = seg + (pos >= t).to(torch.int64)
            j = nf - 1
            src_ord = j * W + (pos - thresholds[j + 1])
            add = prefix[j - 1]
            for j in range(nf - 2, 0, -1):
                src_ord = torch.where(seg == j + 2, j * W + (pos - thresholds[j + 1]), src_ord)
                add = torch.where(seg == j + 2, prefix[j - 1], add)
            src_ord = torch.where(seg == 2, pos - pad, src_ord)
            add = torch.where(seg == 2, zero_i, add)
            src_ord = torch.where(seg == 1, torch.full_like(pos, sentinel), src_ord)
            add = torch.where(seg == 1, Etot + (pos - c0), add)
            src_ord = torch.where(seg == 0, pos, src_ord)
            add = torch.where(seg == 0, zero_i, add)
        ord_cat = torch.cat([views[i][key] for i in range(nf)] + [bufs["z_ord"]], dim=0)
        order_out = torch.index_select(ord_cat, 0, src_ord) + add
        axis = 1 if side == "dst" else 0
        ids_out = torch.index_select(ei_out[axis], 0, order_out)
        out_orders[side] = (order_out, ids_out)
        cnt_cat = torch.cat([views[i][cntkey] for i in range(nf)], dim=0)
        cnt_cat = torch.cat([cnt_cat[:1] + pad, cnt_cat[1:]], dim=0)
        rowptr_out = torch.cat([torch.zeros((1,), dtype=torch.int64, device=dev),
                                torch.cumsum(cnt_cat, 0)], dim=0)
        out_orders[side] = (order_out, ids_out, rowptr_out)

    bufs["edge_index"].copy_(ei_out)
    bufs["edge_vec"].copy_(ev_out)
    bufs["edge_mask"].copy_(em_out)
    bufs["energy"].copy_(energy_out)
    bufs["force"].copy_(force_out)
    bufs["dst_order"].copy_(out_orders["dst"][0])
    bufs["dst_ids"].copy_(out_orders["dst"][1])
    bufs["dst_rowptr"].copy_(out_orders["dst"][2])
    bufs["src_order"].copy_(out_orders["src"][0])
    bufs["src_ids"].copy_(out_orders["src"][1])
    bufs["src_rowptr"].copy_(out_orders["src"][2])
    return bufs



def _pg_cache(bufs, nf, W, cap, dev):
    c = bufs.get("_pg_cache")
    key = (int(nf), int(W), int(cap), str(dev))
    if c is not None and c.get("key") == key:
        return c
    z0 = torch.zeros((), dtype=torch.int64, device=dev)
    c = {
        "key": key,
        "zero_scalar": z0,
        "zero_cap": torch.zeros(cap, dtype=torch.int64, device=dev),
        "sentinel_cap": torch.full((cap,), int(nf) * int(W), dtype=torch.int64, device=dev),
        "zeros1": torch.zeros(1, dtype=torch.int64, device=dev),
        "zeros2": torch.zeros(2, dtype=torch.int64, device=dev),
        "zeros3": torch.zeros(3, dtype=torch.int64, device=dev),
        "base_lookup": torch.tensor([0, 0, 0] + [i * int(W) for i in range(1, int(nf))],
                                    dtype=torch.int64, device=dev),
    }
    bufs["_pg_cache"] = c
    return c


def compose_fast(bufs, views, ctrl, nloc, W, cap, n):
    nf = len(views)
    nloc = int(nloc); W = int(W); cap = int(cap); n = int(n)
    dev = bufs["edge_index"].device
    c = _pg_cache(bufs, nf, W, cap, dev)
    pos = bufs["pos"]
    pad = ctrl[0]
    es = [ctrl[1 + i] for i in range(nf)]
    Etot = ctrl[1 + nf]
    c0d = ctrl[2 + nf]
    c0s = ctrl[3 + nf]
    zero = c["zero_scalar"]
    zero_cap = c["zero_cap"]
    sentinel_cap = c["sentinel_cap"]

    prefix = []
    acc = None
    for i in range(nf - 1):
        acc = es[0] if acc is None else acc + es[i]
        prefix.append(acc)
    if nf > 1:
        prefix_t = torch.cat([p.reshape(1) for p in prefix], dim=0)
        padp = prefix_t + pad
        bounds = torch.cat([prefix_t, Etot.reshape(1)], dim=0)
    else:
        prefix_t = None
        padp = None
        bounds = Etot.reshape(1)
    frame = torch.searchsorted(bounds, pos, right=True)
    if nf > 1:
        starts = torch.cat([c["zeros1"], prefix_t, c["zeros1"]], dim=0)
    else:
        starts = torch.cat([c["zeros1"], c["zeros1"]], dim=0)
    start = torch.index_select(starts, 0, frame)
    local = pos - start
    real = frame < nf
    src = torch.where(real, frame * W + local, sentinel_cap)
    ei_cat = torch.cat([views[i]["graph.edge_index"] for i in range(nf)] + [bufs["z_ei"]], dim=1)
    ev_cat = torch.cat([views[i]["graph.edge_vec"] for i in range(nf)] + [bufs["z_ev"]], dim=0)
    em_cat = torch.cat([views[i]["graph.edge_mask"] for i in range(nf)] + [bufs["z_em"]], dim=0)
    node_off = torch.where(real, frame * nloc, zero_cap)
    torch.index_select(ei_cat, 1, src, out=bufs["edge_index"])
    bufs["edge_index"].add_(node_off.unsqueeze(0))
    torch.index_select(ev_cat, 0, src, out=bufs["edge_vec"])
    torch.index_select(em_cat, 0, src, out=bufs["edge_mask"])
    bufs["energy"].copy_(torch.cat([views[i]["label.energy"] for i in range(nf)], dim=0))
    bufs["force"].copy_(torch.cat([views[i]["label.force"] for i in range(nf)], dim=0))
    for side, key, cntkey, c0 in (("dst", "h1b.dst_order", "h1b.dst_counts", c0d),
                                  ("src", "h1b.src_order", "h1b.src_counts", c0s)):
        if nf == 1:
            thresholds = torch.cat([c0.reshape(1), (c0 + pad).reshape(1)], dim=0)
            offsets = torch.cat([c["zeros2"], pad.reshape(1)], dim=0)
            add_lookup = c["zeros3"]
        else:
            thresholds = torch.cat([c0.reshape(1), (c0 + pad).reshape(1), padp], dim=0)
            offsets = torch.cat([c["zeros2"], pad.reshape(1), padp], dim=0)
            add_lookup = torch.cat([c["zeros3"], prefix_t], dim=0)
        seg = torch.searchsorted(thresholds, pos, right=True)
        off = torch.index_select(offsets, 0, seg)
        base = torch.index_select(c["base_lookup"], 0, seg)
        src_ord = (pos - off) + base
        is_pad = seg == 1
        src_ord = torch.where(is_pad, sentinel_cap, src_ord)
        addv = torch.index_select(add_lookup, 0, seg)
        addv = addv + torch.where(is_pad, pos + (Etot - c0), zero_cap)
        ord_cat = torch.cat([views[i][key] for i in range(nf)] + [bufs["z_ord"]], dim=0)
        torch.index_select(ord_cat, 0, src_ord, out=bufs[side + "_order"])
        bufs[side + "_order"].add_(addv)
        axis = 1 if side == "dst" else 0
        torch.index_select(bufs["edge_index"][axis], 0, bufs[side + "_order"],
                           out=bufs[side + "_ids"])
        cnt_cat = torch.cat([views[i][cntkey] for i in range(nf)], dim=0)
        cnt_cat = torch.cat([cnt_cat[:1] + pad, cnt_cat[1:]], dim=0)
        rp = torch.cat([c["zeros1"], torch.cumsum(cnt_cat, 0)], dim=0)
        bufs[side + "_rowptr"].copy_(rp)
    return bufs


def compose_batch_into(bufs, views, ctrl, nloc, W, cap, n):
    """Validate the batch composition ABI, then run the vectorized compose.

    ``_compose_batch_into_orig`` remains as the reference implementation used
    by the nf=1 prefill precomposition and parity tests; ``compose_fast``
    produces bitwise-identical output buffers with fewer kernel launches.
    """
    nloc = int(nloc)
    cap = int(cap)
    n = int(n)
    nf = len(views)
    if nf < 1:
        raise RuntimeError("compose requires at least one frame view")
    if n != nf * nloc:
        raise RuntimeError(f"compose expects n == {nf} * nloc, got n={n} nloc={nloc}")
    if not torch.is_tensor(ctrl):
        ctrl = torch.as_tensor(ctrl, dtype=torch.int64)
    if int(ctrl.numel()) != nf + 4:
        raise RuntimeError(f"ctrl must hold {nf + 4} scalars, got {int(ctrl.numel())}")
    return compose_fast(bufs, views, ctrl, nloc, W, cap, n)


def alloc_batch_buffers(cap, nloc, device, nf=4):
    """Allocate the fixed per-bucket composition buffers (16B-aligned tails)."""
    cap = int(cap)
    nloc = int(nloc)
    nf = int(nf)
    if nf < 1:
        raise RuntimeError("alloc_batch_buffers requires nf >= 1")
    n = nf * nloc
    try:
        import tail_padding
        hold = tail_padding.hold
    except Exception:
        hold = lambda x: x

    def t(shape, dtype):
        return hold(torch.zeros(shape, dtype=dtype, device=device))

    bufs = {
        "edge_index": t((2, cap), torch.int64),
        "edge_vec": t((cap, 3), torch.float64),
        "edge_mask": t((cap,), torch.bool),
        "energy": t((nf, 1), torch.float64),
        "force": t((nf, 3 * nloc), torch.float64),
        "dst_order": t((cap,), torch.int64),
        "dst_ids": t((cap,), torch.int64),
        "dst_rowptr": t((n + 1,), torch.int64),
        "src_order": t((cap,), torch.int64),
        "src_ids": t((cap,), torch.int64),
        "src_rowptr": t((n + 1,), torch.int64),
        "pos": torch.arange(cap, dtype=torch.int64, device=device),
        "z_ei": t((2, 1), torch.int64),
        "z_ev": t((1, 3), torch.float64),
        "z_em": t((1,), torch.bool),
        "z_ord": t((1,), torch.int64),
    }
    return bufs
