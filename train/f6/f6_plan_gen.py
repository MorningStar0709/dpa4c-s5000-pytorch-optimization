"""Plan-generation recorder: wrap the NATIVE full training run (A arm).

Records the exact lower-boundary ABI (n, E) of every training step plus the
native reader frame picks, without changing any numerics: the lower wrapper
records then delegates to the original compiled lower; train_step delegates to
the original native train_step. Validation calls are excluded by the active
flag. This is the official F6 methodology input: complete native sampler replay
observation (here observed in-line with the real native run, same seed/stream).

Env: G2_CASE, F6_PLAN_OUT (observations json path). Imported inside the training
process AFTER musa_runtime.install + native_seed, BEFORE deepmd.main.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from deepmd.pt_expt.train import training as T

OUT = Path(os.environ['F6_PLAN_OUT'])
STATE = {'active': False, 'frames': None, 'rows': [], 'sigs': {},
         't0': time.perf_counter()}
CASE = os.environ['G2_CASE']


def sig(x):
    if isinstance(x, torch.Tensor):
        return {'dtype': str(x.dtype), 'shape': list(x.shape),
                'stride': list(x.stride()), 'requires_grad': bool(x.requires_grad)}
    return {'type': type(x).__name__, 'value': repr(x)}


def record(args):
    if not STATE['active']:
        return
    n = int(args[0].numel())
    e = int(args[3].shape[1])
    cap = (e + 1023) // 1024 * 1024
    key = f'{n}_{cap}'
    row = {'step': len(STATE['rows']), 'n': n, 'e': e, 'frames': STATE['frames']}
    if key not in STATE['sigs']:
        STATE['sigs'][key] = {'sig': [sig(x) for x in args],
                              'rep_step': row['step'], 'rep_frames': STATE['frames'],
                              'e_true': e}
        # Clone the referenced batch only on first bucket hit (tensors are live
        # during forward); steady-state per-step cost is a dict append only.
        ref = STATE.get('last_batch_ref')
        if ref is not None:
            STATE['last_batch'] = cpu_clone(ref)
            save_payload(key)
    STATE['rows'].append(row)


PAYLOAD_DIR = OUT.parent / f'{CASE}-payloads'


def cpu_clone(x):
    if isinstance(x, torch.Tensor):
        y = x.detach().cpu().clone()
        return y.requires_grad_(x.requires_grad)
    if isinstance(x, dict):
        return {k: cpu_clone(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(cpu_clone(v) for v in x)
    return x


def save_payload(key):
    batch = STATE.get('last_batch')
    if batch is None:
        return
    import numpy as np
    PAYLOAD_DIR.mkdir(parents=True, exist_ok=True)
    inputs, labels = batch
    flat = {}
    meta = {'inputs': {}, 'labels': {}, 'rg_in': {}, 'rg_lb': {}}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            flat['in.' + k] = v.detach().numpy()
            meta['rg_in'][k] = bool(v.requires_grad)
        else:
            meta['inputs'][k] = v
    for k, v in labels.items():
        if isinstance(v, torch.Tensor):
            flat['lb.' + k] = v.detach().numpy()
            meta['rg_lb'][k] = bool(v.requires_grad)
        else:
            meta['labels'][k] = v
    np.savez(PAYLOAD_DIR / f'{key}.npz', **flat)
    (PAYLOAD_DIR / f'{key}.json').write_text(json.dumps(meta, default=repr))
    STATE['sigs'][key]['payload'] = str(PAYLOAD_DIR / f'{key}.npz')


_orig_finalize = T._finalize_compiled_lower


def finalize(g, *a, **kw):
    lower = _orig_finalize(g, *a, **kw)

    def rec(*args, **kwargs):
        record(args)
        return lower(*args, **kwargs)

    return rec


T._finalize_compiled_lower = finalize

_orig_train_step = T.Trainer.train_step
_TOTAL = int(json.loads(Path('input.json').read_text())['training']['numb_steps'])


def train_step(self, task, step):
    STATE['active'] = True
    try:
        return _orig_train_step(self, task, step)
    finally:
        STATE['active'] = False
        if step + 1 >= _TOTAL or len(STATE['rows']) >= _TOTAL:
            dump()


T.Trainer.train_step = train_step

# Record native reader frame picks (diagnostic read-only wrap; restored values
# are the reader's own; no sampler state is altered by the wrapper itself).
_orig_get_data = T.Trainer.get_data


def get_data(self, *args, **kwargs):
    out = _orig_get_data(self, *args, **kwargs)
    if kwargs.get('is_train', args[0] if args else False):
        picks = getattr(self, '_f6_last_picks', None)
        STATE['frames'] = picks
        STATE['last_batch_ref'] = out
    return out


T.Trainer.get_data = get_data


def wrap_readers(trainer):
    """Wrap each native sub-reader._get_subdata to record (sid, setid, indices)."""
    for key, outer in trainer.training_data_by_task.items():
        ds = None
        todo = [outer]
        seen = set()
        while todo:
            x = todo.pop()
            if id(x) in seen:
                continue
            seen.add(id(x))
            if isinstance(getattr(x, 'data_systems', None), list):
                ds = x
                break
            for v in getattr(x, '__dict__', {}).values():
                if hasattr(v, '__dict__') and not isinstance(v, (torch.Tensor, torch.nn.Module)):
                    todo.append(v)
        if ds is None:
            continue
        for sid, sub in enumerate(ds.data_systems):
            if not hasattr(sub, '_get_subdata'):
                continue
            orig = sub._get_subdata
            dirs = list(sub.dirs)
            if hasattr(sub, '_load_set'):
                orig_load = sub._load_set

                def make_load(orig_load=orig_load, sub=sub, dirs=dirs):
                    def load_set(d, *a, **kw):
                        sub._f6_setid = dirs.index(d) if d in dirs else 0
                        return orig_load(d, *a, **kw)
                    return load_set

                sub._load_set = make_load()

            def make(orig=orig, sid=sid, dirs=dirs):
                def wrapped(population, indices, *a, **kw):
                    setid = getattr(sub, '_f6_setid', 0)
                    trainer_ref = getattr(sub, '_f6_trainer', None)
                    pick = {'sid': sid, 'setid': setid,
                            'fids': [int(i) for i in np.asarray(indices).reshape(-1)]}
                    if trainer_ref is not None:
                        trainer_ref._f6_last_picks = pick
                    return orig(population, indices, *a, **kw)
                return wrapped

            sub._f6_trainer = trainer
            sub._get_subdata = make()


_orig_init = T.Trainer.__init__


def initialize(self, *args, **kwargs):
    out = _orig_init(self, *args, **kwargs)
    try:
        wrap_readers(self)
    except Exception as e:  # noqa: BLE001
        print(f'[f6_plan_gen] reader wrap note: {e!r}', file=sys.stderr, flush=True)
    return out


T.Trainer.__init__ = initialize


def dump():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {'case': CASE, 'kind': 'f6-plan-observations/1',
               'steps': len(STATE['rows']),
               'wall_s': round(time.perf_counter() - STATE['t0'], 2),
               'rows': STATE['rows'], 'buckets': STATE['sigs']}
    OUT.write_text(json.dumps(payload))
    print(f'F6_PLAN_OBSERVATIONS {OUT} steps={len(STATE["rows"])}', flush=True)


import atexit  # noqa: E402
atexit.register(dump)
print('F6_PLAN_GEN_LOADED', flush=True)