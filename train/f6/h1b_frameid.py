"""Safe host-side frame-ID interception for the native DeepMD sampler.

The native sampler remains the only source of RNG draws and reader progression:
this module only supplies a context-gated capture hook on ``_get_subdata`` and
an optional cached ``_load_set`` so ``DeepmdDataSystem.get_batch()`` can
advance exactly as in native ``Trainer.get_data`` without materializing,
normalizing, or uploading the frames.  Frame identity is captured inside the
hook from the authoritative ``idx`` argument plus the current reader
``set_count``/active set; the per-system hook binds ``sid`` in a factory
closure (no loop-late-binding).

Scopes:
  * ``bs == 1`` (A08 training single-frame path): ``fid = idx[0]``.
  * ``b4`` (A01 HOF12KA / G06 HOF12K): the hook accepts exactly
    ``batch_size[sid]`` indices and returns the ordered frame-ID tuple.
    Two native reader variants are supported:
      - index-shuffle readers pass original frame ids in ``idx`` (the local
        vendor master tree keeps ``_batch_indices`` and slices it);
      - physical-shuffle readers pass sequential row numbers into a shuffled
        ``batch_set`` (the S5000 /opt/dpa runtime); the original fids are
        recovered through ``_batch_set_idx``/the permutation recorded from
        the native ``dp_random.shuffle`` call inside ``_shuffle_data``.
Fails closed on unexpected shape, sid/active-set mismatch, missing/duplicate
hook call, unsupported reader variants, or pair_margin.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np


MARKER = "__h1b_frame_marker__"


class FrameIdSampler:
    def __init__(self, ds):
        self.ds = ds
        self.subs = list(ds.data_systems)
        self.active = False
        self.cap = {}
        self._orig_subdata = []
        self._orig_load_set = []
        self._orig_shuffle_data = []
        self._orig_dp_shuffle = None
        self._pop_cache = {}
        self._perm = {}
        self._perm_seal = {}
        self._fresh_batch = {}
        self._physical_seen = {}
        self._in_shuffle = None
        self._last_dp_shuffle = None
        self.calls = 0
        self._installed = False
        self._prime_info = {}
        self._validate_supported()

    def _validate_supported(self):
        if getattr(self.ds, "mixed_systems", False):
            raise RuntimeError("h1b frame-id sampler requires standard (non-mixed) reader")
        if len(self.subs) == 0:
            raise RuntimeError("h1b frame-id sampler requires data systems")
        bs_attr = getattr(self.ds, "batch_size", None)
        self.batch_size = []
        for sid, sub in enumerate(self.subs):
            if getattr(sub, "modifier", None) is not None:
                raise RuntimeError(f"h1b frame-id sampler requires modifier=None (sid={sid})")
            if not hasattr(sub, "_get_subdata") or not hasattr(sub, "_load_set"):
                raise RuntimeError(f"h1b frame-id sampler missing native reader hooks (sid={sid})")
            if "pair_margin" in getattr(sub, "data_dict", {}):
                raise RuntimeError(f"h1b frame-id sampler does not support pair_margin (sid={sid})")
            bs = int(bs_attr[sid]) if bs_attr is not None else None
            if bs is None or bs < 1:
                raise RuntimeError(f"h1b frame-id sampler requires batch_size>=1 (sid={sid})")
            self.batch_size.append(bs)

    def register_population(self, sid, set_dir, population):
        self._pop_cache[(int(sid), str(set_dir))] = population

    @staticmethod
    def _frame_row_key(data, row, keys):
        h = hashlib.sha256()
        for k in keys:
            sel = np.ascontiguousarray(data[k][row:row + 1])
            h.update(k.encode())
            h.update(str(sel.dtype).encode())
            h.update(str(sel.shape).encode())
            h.update(sel.tobytes())
        return h.digest()

    @staticmethod
    def _perm_digest(perm):
        h = hashlib.sha256()
        h.update(str(perm.dtype).encode())
        h.update(str(perm.shape).encode())
        h.update(np.ascontiguousarray(perm).tobytes())
        return h.digest()

    def _set_perm(self, sid, perm, reason):
        perm = np.asarray(perm, dtype=np.int64)
        if perm.ndim != 1 or perm.size <= 0:
            raise RuntimeError(
                f"h1b frame id: invalid shuffle permutation shape (sid={sid}, reason={reason})")
        if int(perm.min()) < 0 or int(perm.max()) >= perm.size:
            raise RuntimeError(
                f"h1b frame id: shuffle permutation outside reader rows "
                f"(sid={sid}, reason={reason})")
        if np.unique(perm).size != perm.size:
            raise RuntimeError(
                f"h1b frame id: shuffle permutation is not bijective "
                f"(sid={sid}, reason={reason})")
        perm = np.ascontiguousarray(perm, dtype=np.int64).copy()
        self._perm[int(sid)] = perm
        self._perm_seal[int(sid)] = self._perm_digest(perm)
        self._physical_seen[int(sid)] = True

    def _prime_from_current_batch_set(self):
        """Seed physical-row permutation from an already loaded/shuffled batch_set.

        The native Trainer statistics pass calls make_stat_input() before the
        B1 sampler is installed, so the training reader may already hold a
        physically shuffled batch_set at iterator>0.  Those shuffles were
        performed before our _shuffle_data hook existed.  Rebuild row->fid from
        the immutable file-order population registered for the active set by
        exact per-frame content identity (no RNG, no reader mutation).  Later
        epoch shuffles compose on this permutation through the normal hook.
        """
        for sid, sub in enumerate(self.subs):
            batch = getattr(sub, "batch_set", None)
            if not isinstance(batch, dict) or not isinstance(batch.get("coord"), np.ndarray):
                continue
            bnf = int(batch["coord"].shape[0])
            if bnf <= 0:
                continue
            dirs = list(getattr(sub, "dirs", []))
            if not dirs:
                continue
            numb_set = (int(sub.get_numb_set()) if hasattr(sub, "get_numb_set")
                        else len(dirs))
            if numb_set <= 0:
                continue
            set_count = int(getattr(sub, "set_count", 0) or 0)
            setid = (set_count - 1) % numb_set if set_count > 0 else 0
            if setid >= len(dirs):
                continue
            pop = self._pop_cache.get((int(sid), str(dirs[setid])))
            if not isinstance(pop, dict) or not isinstance(pop.get("coord"), np.ndarray):
                continue
            pnf = int(pop["coord"].shape[0])
            if pnf != bnf:
                raise RuntimeError(
                    f"h1b frame id prime: population/batch frame count differ "
                    f"(sid={sid}): {pnf} != {bnf}")
            nc = pop.get("numb_copy")
            if isinstance(nc, np.ndarray) and not np.all(np.asarray(nc) == 1):
                raise RuntimeError(f"h1b frame id prime: numb_copy != 1 unsupported (sid={sid})")
            common = []
            for k in ("coord", "box", "type", "energy", "force"):
                vb, vp = batch.get(k), pop.get(k)
                if (isinstance(vb, np.ndarray) and isinstance(vp, np.ndarray)
                        and vb.ndim >= 1 and vp.ndim >= 1
                        and int(vb.shape[0]) == bnf and int(vp.shape[0]) == pnf):
                    common.append(k)
            if "coord" not in common:
                continue
            lookup = {}
            for fid in range(pnf):
                key = self._frame_row_key(pop, fid, common)
                if key in lookup:
                    raise RuntimeError(
                        f"h1b frame id prime: duplicate population frame content "
                        f"(sid={sid}, fids={lookup[key]},{fid})")
                lookup[key] = int(fid)
            perm = np.empty(bnf, dtype=np.int64)
            for row in range(bnf):
                fid = lookup.get(self._frame_row_key(batch, row, common))
                if fid is None:
                    raise RuntimeError(
                        f"h1b frame id prime: batch row not found in population "
                        f"(sid={sid}, row={row})")
                perm[row] = int(fid)
            self._set_perm(int(sid), perm, "prime")
            self._prime_info[int(sid)] = dict(
                setid=int(setid), rows=bnf, keys=common,
                is_identity=bool(np.array_equal(perm, np.arange(bnf, dtype=np.int64))))

    def install(self):
        if self._installed:
            return
        # Record the native shuffle permutation for physical-shuffle readers.
        # Wrapping is passive: the original function performs the only RNG draw.
        try:
            import deepmd.utils.random as dp_random
            self._orig_dp_shuffle = dp_random.shuffle

            def rec_shuffle(x, *a, **kw):
                res = self._orig_dp_shuffle(x, *a, **kw)
                if self._in_shuffle is not None:
                    self._last_dp_shuffle = np.array(x, copy=True)
                return res

            dp_random.shuffle = rec_shuffle
        except Exception:
            self._orig_dp_shuffle = None

        for sid, sub in enumerate(self.subs):
            orig = sub._get_subdata
            self._orig_subdata.append(orig)

            def make_subdata_hook(sid_, sub_, orig_):
                def hook(data, idx=None):
                    if not self.active:
                        return orig_(data, idx)
                    self._capture(sid_, sub_, idx)
                    return {MARKER: True}
                return hook

            sub._get_subdata = make_subdata_hook(sid, sub, orig)

            orig_load = sub._load_set
            self._orig_load_set.append(orig_load)

            def make_load_hook(sid_, sub_, orig_load_):
                def load(set_name):
                    if self.active:
                        self._fresh_batch[int(sid_)] = True
                        key = (sid_, str(set_name))
                        if key in self._pop_cache:
                            return self._pop_cache[key]
                    return orig_load_(set_name)
                return load

            sub._load_set = make_load_hook(sid, sub, orig_load)

            orig_sh = getattr(sub, "_shuffle_data", None)
            self._orig_shuffle_data.append(orig_sh)
            if orig_sh is not None:
                def make_shuffle_hook(sid_, sub_, orig_sh_):
                    def sh(data, *a, **kw):
                        prev = self._in_shuffle
                        self._in_shuffle = sid_
                        self._last_dp_shuffle = None
                        try:
                            out = orig_sh_(data, *a, **kw)
                        finally:
                            self._in_shuffle = prev
                        step = None
                        if isinstance(out, tuple):
                            for item in reversed(out):
                                if isinstance(item, np.ndarray) and item.ndim == 1 and item.dtype.kind in "iu":
                                    step = np.asarray(item, dtype=np.int64).copy()
                                    break
                        if step is None and self._last_dp_shuffle is not None:
                            step = np.asarray(self._last_dp_shuffle, dtype=np.int64).copy()
                        if step is None:
                            raise RuntimeError(f"h1b frame id: cannot recover shuffle permutation (sid={sid_})")
                        fresh = self._fresh_batch.pop(int(sid_), False)
                        if fresh or int(sid_) not in self._perm:
                            prev = np.arange(step.size, dtype=np.int64)
                        else:
                            prev = self._perm[int(sid_)]
                            seal = self._perm_seal.get(int(sid_))
                            if seal is None or seal != self._perm_digest(prev):
                                raise RuntimeError(
                                    f"h1b frame id: shuffle permutation contaminated (sid={sid_})")
                        if int(step.min()) < 0 or int(step.max()) >= prev.size:
                            raise RuntimeError(f"h1b frame id: shuffle step outside reader rows (sid={sid_})")
                        if np.unique(step).size != step.size:
                            raise RuntimeError(f"h1b frame id: shuffle step is not bijective (sid={sid_})")
                        # physical-shuffle readers shuffle the current batch_set,
                        # so each epoch composes with the previous row->fid map.
                        self._set_perm(int(sid_), prev[step], "shuffle")
                        return out
                    return sh
                sub._shuffle_data = make_shuffle_hook(sid, sub, orig_sh)
        self._prime_from_current_batch_set()
        if self._prime_info:
            print("H1B_FRAMEID_PRIME " + json.dumps(
                {str(k): v for k, v in self._prime_info.items()}), flush=True)
        self._installed = True

    def uninstall(self):
        if not self._installed:
            return
        for sub, orig in zip(self.subs, self._orig_subdata):
            sub._get_subdata = orig
        for sub, orig in zip(self.subs, self._orig_load_set):
            sub._load_set = orig
        for sub, orig in zip(self.subs, self._orig_shuffle_data):
            if orig is not None:
                sub._shuffle_data = orig
        if self._orig_dp_shuffle is not None:
            try:
                import deepmd.utils.random as dp_random
                dp_random.shuffle = self._orig_dp_shuffle
            except Exception:
                pass
        self._installed = False

    def _resolve_fids(self, sid, sub, idx):
        arr = np.asarray(idx)
        bs = self.batch_size[sid]
        if arr.ndim != 1 or arr.shape[0] != bs:
            raise RuntimeError(
                f"h1b frame id: idx shape {arr.shape} != ({bs},) (sid={sid})")
        vals = arr.astype(np.int64)
        nframes = None
        setid = (int(sub.set_count) - 1) % int(sub.get_numb_set())
        dirs = list(sub.dirs)
        pop = self._pop_cache.get((int(sid), str(dirs[setid])))
        if pop is not None:
            nframes = int(pop["coord"].shape[0])
        # Variant detection: if the reader called _shuffle_data on the active
        # training set, idx is a row number into the physically shuffled
        # batch_set; otherwise idx carries the original frame ids directly.
        if self._physical_seen.get(int(sid)):
            mode = "physical_rows"
            if hasattr(sub, "_batch_set_idx"):
                perm = np.asarray(sub._batch_set_idx, dtype=np.int64).reshape(-1)
            else:
                perm = self._perm.get(int(sid))
        else:
            mode = "frame_ids"
            perm = None
        if mode == "physical_rows":
            if perm is None:
                raise RuntimeError(f"h1b frame id: missing shuffle permutation (sid={sid})")
            if not hasattr(sub, "_batch_set_idx"):
                seal = self._perm_seal.get(int(sid))
                if seal is None or seal != self._perm_digest(perm):
                    raise RuntimeError(
                        f"h1b frame id: shuffle permutation contaminated (sid={sid})")
            if perm.size < int(vals.max(initial=-1)) + 1 or int(vals.min(initial=0)) < 0:
                raise RuntimeError(f"h1b frame id: row index outside permutation (sid={sid})")
            fids = perm[vals]
            if nframes is None:
                nframes = int(perm.max()) + 1
        else:
            fids = vals
        if fids.shape != (bs,):
            raise RuntimeError(f"h1b frame id: fid shape {fids.shape} != ({bs},) (sid={sid})")
        if nframes is not None and (int(fids.min()) < 0 or int(fids.max()) >= nframes):
            raise RuntimeError(
                f"h1b frame id: fid outside population [0,{nframes}) (sid={sid}, fids={fids.tolist()})")
        return fids, mode

    def _capture(self, sid, sub, idx):
        if self.cap:
            raise RuntimeError("h1b frame id: multiple _get_subdata captures in one sampler call")
        if idx is None:
            raise RuntimeError("h1b frame id: _get_subdata called with idx=None")
        set_count = int(sub.set_count)
        if set_count <= 0:
            raise RuntimeError(f"h1b frame id: reader set_count={set_count} before active set (sid={sid})")
        numb_set = int(sub.get_numb_set())
        if numb_set <= 0:
            raise RuntimeError(f"h1b frame id: invalid numb_set={numb_set} (sid={sid})")
        setid = (set_count - 1) % numb_set
        dirs = list(sub.dirs)
        if setid >= len(dirs):
            raise RuntimeError(f"h1b frame id: setid {setid} outside dirs (sid={sid})")
        batch_set_name = getattr(sub, "_batch_set_name", None)
        if batch_set_name is not None and str(batch_set_name) != str(dirs[setid]):
            raise RuntimeError(
                f"h1b frame id: active set name {batch_set_name} != dirs[{setid}]={dirs[setid]} (sid={sid})")
        fids, mode = self._resolve_fids(sid, sub, idx)
        self.cap.update(
            sid=int(sid), setid=int(setid), fids=[int(x) for x in fids.tolist()],
            idx=np.asarray(idx).copy(), set_count=set_count,
            iterator=int(sub.iterator), sub_id=id(sub), set_dir=str(dirs[setid]),
            mode=mode, batch_size=len(fids))

    def _advance(self):
        self.cap.clear()
        self.active = True
        try:
            marker = self.ds.get_batch()
        finally:
            self.active = False
        if not isinstance(marker, dict) or not marker.get(MARKER):
            raise RuntimeError("h1b frame id: sampler did not hit capture hook")
        if not self.cap:
            raise RuntimeError("h1b frame id: missing capture record")
        sid = self.cap["sid"]
        pick = int(self.ds.pick_idx)
        if sid != pick:
            raise RuntimeError(f"h1b frame id: hooked sid {sid} != native pick_idx {pick}")
        if self.cap["sub_id"] != id(self.subs[sid]):
            raise RuntimeError("h1b frame id: hooked subsystem object mismatch")
        names = [f"{sid}/{self.cap['setid']}/{fid}" for fid in self.cap["fids"]]
        self.calls += 1
        return names, dict(self.cap)

    def next_frames(self):
        """Advance the native sampler exactly once; return (names, capture)."""
        return self._advance()

    def next_frame(self):
        """Backward-compatible b1 helper: advance once and return (name, capture)."""
        names, cap = self._advance()
        if len(names) != 1:
            raise RuntimeError(f"h1b frame id: next_frame requires batch_size==1, got {len(names)}")
        return names[0], cap
