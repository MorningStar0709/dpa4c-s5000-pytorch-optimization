"""F6 G-arm injection for the derived r3 starter (experiment copy, /dev/shm).

Replicates the official child_combo.py variant-A + child_g2.py G-arm install
order against the /dev/shm/f6 overlay copy (official overlay extracted read-only
from /opt/dpa4-delivery/f6/overlay.tar.gz, nine-manifest SHA verified). Imported
inside the training process AFTER musa_runtime.install + native_seed, BEFORE
deepmd.main. No /opt or submission mutation; core overlay modules unmodified.

Adaptation surface (this line): bucket plans regenerated for the HOF recipes,
population_samples b4 representative, this injection wrapper. Core modules
(production_runtime/production_builder/g1_bucket/capture_lease) stay byte-exact
so fast_guard W8 interval SHA attestation remains valid.
"""
import json
import os
import sys
from pathlib import Path

R = Path(__file__).resolve().parent
sys.path[:0] = [str(R), '/opt/dpa-training/bin', '/opt/dpa-training/norm_fma',
                '/opt/dpa-training/fp64_binary', '/opt/dpa-training/indexadd',
                '/opt/dpa-training/ordered_mm', '/opt/dpa-training/deps',
                '/opt/dpa/runtime', '/opt/dpa/extensions', '/opt/dpa/bin']

# child_combo disables the metadata census recorder before training work.
try:
    import metadata_census
    _configure = metadata_census.configure
    metadata_census.configure = lambda *, enabled, identity=None: _configure(
        enabled=False, identity=identity)
    metadata_census.configure(enabled=False)
except Exception as e:  # noqa: BLE001 - recorded, not silent
    print(f'[f6_inject] metadata_census note: {e!r}', file=sys.stderr, flush=True)

assert os.environ.get('DPA_FAST') == '1', 'F6 requires the official fast stack'
assert os.environ.get('G2_PRODUCTION') == '1', 'G-arm production mode required'
assert os.environ.get('G2_CASE'), 'G2_CASE required'

# MUSA capture contract (resident-step line, empirically proven on this image):
# the multi-thread autograd engine runs backward on worker threads' DEFAULT
# stream, pulling uncaptured work into the side-stream capture ('dependency
# created on uncaptured work in another stream'). Single-thread engine keeps
# backward on the calling thread = capture stream. Process-level execution
# config only; no core overlay module byte is changed.
import torch  # noqa: E402
torch.autograd.set_multithreading_enabled(False)

# W1 preload (official preload-graph-grid variant).
import preload_overlay  # noqa: E402
# T1 checks/sort reuse (official 'all' variant).
import t1_overlay  # noqa: E402
import joint_compaction  # noqa: E402
joint_compaction.INSTANCE = joint_compaction.install()
import edge_certificate  # noqa: E402
edge_certificate.INSTANCE = edge_certificate.install()

# G6 IEEE FP32 Triton GEMM while constructing the bound lower (official OPT7).
if os.environ.get('OPT7_G6_GEMM') == '1':
    sys.path[:0] = [str(R / 'v2'), str(R)]
    import g6_w2_scope  # noqa: E402,F401

# W8 native metadata guards + reviewed value-only interval (official G arm).
if os.environ.get('W8_GUARD') == '1':
    import fast_guard  # noqa: E402
    fast_guard.install_interval()

# Production graph training: patches T.Trainer.train_step (cold admission on
# first step; native sampler/Adam/scheduler; fail-closed PERMANENT_A per bucket).
import production_runtime  # noqa: E402,F401

# Official formal-window telemetry (G2_FORMAL=1): compile/capture counters +
# physical-free sampling thread. Counters only, no profiler, no numerics change.
if os.environ.get('G2_FORMAL') == '1':
    import formal_telemetry  # noqa: E402,F401

# --- Stage 0 embedded phase telemetry (perf_counter seams, NO profiler) ---
# Four host-mediation segments per production step: get_data / tap-forward /
# bucket-update+replay / _optimizer_step. Injection-layer runtime wraps only;
# core overlay file bytes are unchanged. Cold-admission calls are excluded via
# the in-step flag; steady p50 taken over step>200.
import time as _time  # noqa: E402
from deepmd.pt_expt.train import training as _T  # noqa: E402
import g1_bucket as _G  # noqa: E402
import capture_lease as _C  # noqa: E402

PHASE_ROWS = []
_CUR = {}
_IN_STEP = [False]


def _seam(owner, name, key):
    old = getattr(owner, name)

    def wrapped(*a, **kw):
        if not _IN_STEP[0]:
            return old(*a, **kw)
        t0 = _time.perf_counter()
        try:
            return old(*a, **kw)
        finally:
            _CUR[key] = _CUR.get(key, 0.0) + (_time.perf_counter() - t0)

    setattr(owner, name, wrapped)


_seam(_T.Trainer, 'get_data', 'get_data')
_seam(_T.Trainer, '_optimizer_step', 'optimizer')
_seam(_G.Bucket, 'update', 'update')
_seam(_C.CaptureLease, 'replay', 'replay')

_orig_step = production_runtime.Controller.step


def _step_timed(self, step):
    _CUR.clear()
    _IN_STEP[0] = True
    t0 = _time.perf_counter()
    try:
        return _orig_step(self, step)
    finally:
        _IN_STEP[0] = False
        total = _time.perf_counter() - t0
        gd = _CUR.get('get_data', 0.0)
        upd = _CUR.get('update', 0.0)
        rep = _CUR.get('replay', 0.0)
        opt = _CUR.get('optimizer', 0.0)
        PHASE_ROWS.append({'step': step, 'total': total, 'get_data': gd,
                           'tap_forward': max(0.0, total - gd - upd - rep - opt),
                           'update': upd, 'replay': rep, 'optimizer': opt})


production_runtime.Controller.step = _step_timed


def _p50(vals):
    if not vals:
        return None
    s = sorted(vals)
    return s[len(s) // 2]


def _flush_stage0(controller):
    """Terminal explicit dump (starter os._exit skips atexit)."""
    import statistics
    out = Path(os.environ.get('G2_RESULT', '.'))
    out.mkdir(parents=True, exist_ok=True)
    steady = [r for r in PHASE_ROWS if r['step'] > 200]
    keys = ('total', 'get_data', 'tap_forward', 'update', 'replay', 'optimizer')
    p50_ms = {k: round(_p50([r[k] for r in steady]) * 1000, 4) if steady else None
              for k in keys}
    mean_ms = {k: round(statistics.mean([r[k] for r in steady]) * 1000, 4) if steady else None
               for k in keys}
    receipt = {'kind': 'f6-stage0-telemetry/1', 'steps_recorded': len(PHASE_ROWS),
               'steady_steps': len(steady), 'phase_p50_ms': p50_ms, 'phase_mean_ms': mean_ms}
    try:
        import graph_preload_cache, batch_cache, frame_keys, t1_overlay
        receipt['cache_counts'] = {
            'graph_preload_cache': dict(graph_preload_cache.COUNTS),
            'batch_cache': dict(batch_cache.COUNTS),
            'frame_keys': dict(frame_keys.COUNTS),
            'sort_reuse': dict(t1_overlay.CACHES['sort'].counts),
            'compact_reuse': dict(t1_overlay.CACHES['compact'].counts),
        }
    except Exception as e:  # noqa: BLE001
        receipt['cache_counts_error'] = repr(e)
    if os.environ.get('G2_FORMAL') == '1':
        try:
            import formal_telemetry
            receipt['formal_telemetry'] = formal_telemetry.snapshot()
            formal_telemetry.finish()
        except Exception as e:  # noqa: BLE001
            receipt['formal_telemetry_error'] = repr(e)
    (out / 'stage0-telemetry.json').write_text(json.dumps(receipt, indent=2))
    (out / 'stage0-phase-rows.json').write_text(json.dumps(PHASE_ROWS))
    print('F6_STAGE0_TELEMETRY ' + json.dumps({'phase_p50_ms': p50_ms,
          'cache_counts': receipt.get('cache_counts')}), flush=True)


# The starter exits via os._exit (atexit skipped), so Controller.finish never
# runs. Flush the production report + Stage 0 telemetry at the end of the
# native training loop instead. Injection-layer only; core bytes unchanged.
_orig_run = _T.Trainer.run


def _run_with_state_flush(self, *a, **kw):
    try:
        return _orig_run(self, *a, **kw)
    finally:
        c = getattr(self, '_g2_production', None)
        if c is not None:
            try:
                c.save()
                _flush_stage0(c)
            except Exception as e:  # noqa: BLE001
                print(f'[f6_inject] state flush note: {e!r}', file=sys.stderr, flush=True)


_T.Trainer.run = _run_with_state_flush

print('F6_INJECT_LOADED ' + repr({
    'case': os.environ.get('G2_CASE'),
    'w1': os.environ.get('W1_VARIANT'), 't1': os.environ.get('T1_VARIANT'),
    'w8_guard': os.environ.get('W8_GUARD'), 'g6_gemm': os.environ.get('OPT7_G6_GEMM'),
    'result': os.environ.get('G2_RESULT'),
}), flush=True)
# --- loss-fusion experiment hook (experiment copy only; env-gated) ---
# DPA_LOSS_FUSION=1 installs the fused EnergyLoss forward/backward (Triton);
# DPA_LOSS_COUNT=1 installs the in-graph launch counter used by both arms.
# With neither variable set this block does not run and the payload behaves
# exactly like the v9v candidate bytes.
if os.environ.get('DPA_LOSS_FUSION') == '1' or os.environ.get('DPA_LOSS_COUNT') == '1':
    sys.path.insert(0, '/dev/shm/submission/train/f6')
    if os.environ.get('DPA_LOSS_FUSION') == '1':
        import loss_fusion  # noqa: E402
        from deepmd.pt_expt.train import training as _T2

        _orig_run2 = _T2.Trainer.run

        def _run_with_loss_stats(self, *a, **kw):
            try:
                return _orig_run2(self, *a, **kw)
            finally:
                print('[loss_fusion] STATS ' + repr(loss_fusion.STATS), flush=True)

        _T2.Trainer.run = _run_with_loss_stats
    if os.environ.get('DPA_LOSS_COUNT') == '1':
        import loss_launch_count  # noqa: E402,F401
    print('[loss_fusion] hooks loaded: fusion=%s count=%s' % (
        os.environ.get('DPA_LOSS_FUSION'), os.environ.get('DPA_LOSS_COUNT')), flush=True)
