"""Safe host-side frame-ID interception for the native DeepMD sampler.

The native sampler remains the only source of RNG draws and reader progression:
this module only supplies a context-gated capture hook on ``_get_subdata`` and
an optional cached ``_load_set`` so ``DeepmdDataSystem.get_batch()`` can
advance exactly as in native ``Trainer.get_data`` without materializing,
normalizing, or uploading the frame.  Frame identity is captured inside the
hook from the authoritative ``idx`` argument plus the current reader
``set_count``/active set; the per-system hook binds ``sid`` in a factory
closure (no loop-late-binding).

Scope: A08 training batch_size=1 single-frame path; fails closed on any
unexpected shape, sid mismatch, active-set mismatch, duplicate/missing hook
call, or pair_margin reader.
"""
from __future__ import annotations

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
        self._pop_cache = {}
        self.calls = 0
        self._installed = False
        self._validate_supported()

    def _validate_supported(self):
        if getattr(self.ds, "mixed_systems", False):
            raise RuntimeError("h1b frame-id sampler requires standard (non-mixed) reader")
        for sid, sub in enumerate(self.subs):
            if getattr(sub, "modifier", None) is not None:
                raise RuntimeError(f"h1b frame-id sampler requires modifier=None (sid={sid})")
            if not hasattr(sub, "_get_subdata") or not hasattr(sub, "_load_set"):
                raise RuntimeError(f"h1b frame-id sampler missing native reader hooks (sid={sid})")
            if "pair_margin" in getattr(sub, "data_dict", {}):
                raise RuntimeError(f"h1b frame-id sampler does not support pair_margin (sid={sid})")
            if int(self.ds.batch_size[sid]) != 1:
                raise RuntimeError(f"h1b frame-id sampler requires batch_size==1 (sid={sid})")
            n_dirs = len(list(sub.dirs))
            if n_dirs != 1 or int(sub.get_numb_set()) != 1:
                raise RuntimeError(
                    f"h1b frame-id sampler requires single set (sid={sid}, "
                    f"dirs={n_dirs}, numb_set={sub.get_numb_set()})")
        if len(self.subs) == 0:
            raise RuntimeError("h1b frame-id sampler requires data systems")

    def register_population(self, sid, set_dir, population):
        self._pop_cache[(int(sid), str(set_dir))] = population

    def install(self):
        if self._installed:
            return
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
                        key = (sid_, str(set_name))
                        if key in self._pop_cache:
                            return self._pop_cache[key]
                    return orig_load_(set_name)
                return load

            sub._load_set = make_load_hook(sid, sub, orig_load)
        self._installed = True

    def uninstall(self):
        if not self._installed:
            return
        for sub, orig in zip(self.subs, self._orig_subdata):
            sub._get_subdata = orig
        for sub, orig in zip(self.subs, self._orig_load_set):
            sub._load_set = orig
        self._installed = False

    def _capture(self, sid, sub, idx):
        if self.cap:
            raise RuntimeError("h1b frame id: multiple _get_subdata captures in one sampler call")
        if idx is None:
            raise RuntimeError("h1b frame id: _get_subdata called with idx=None")
        arr = np.asarray(idx)
        if arr.ndim != 1 or arr.shape[0] != 1:
            raise RuntimeError(f"h1b frame id: idx shape {arr.shape} != (1,) (sid={sid})")
        fid = int(arr[0])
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
        pop = self._pop_cache.get((int(sid), str(dirs[setid])))
        if pop is not None:
            nframes = int(pop["coord"].shape[0])
            if not 0 <= fid < nframes:
                raise RuntimeError(
                    f"h1b frame id: fid {fid} outside population [{nframes}) (sid={sid},setid={setid})")
        self.cap.update(
            sid=int(sid), setid=int(setid), fid=int(fid), idx=arr.copy(),
            set_count=set_count, iterator=int(sub.iterator), sub_id=id(sub),
            set_dir=str(dirs[setid]),
        )

    def next_frame(self):
        """Advance the native sampler exactly once and return (frame_name, capture)."""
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
        name = f"{sid}/{self.cap['setid']}/{self.cap['fid']}"
        self.calls += 1
        return name, dict(self.cap)
