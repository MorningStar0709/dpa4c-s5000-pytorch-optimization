"""Wiring-layer runtime patch: plan-driven edge capacity (official disk bytes untouched).

Official overlay files production_builder.py and production_runtime.py hardcode
1024-multiple edge capacity in two places:
  production_builder.py:61  assert (n,(e+1023)//1024*1024)==(item['n'],item['e_capacity'])
  production_runtime.py:128 shape=(args[0].numel(),(args[3].shape[1]+1023)//1024*1024)

This module loads the A08 plan (per-n e_capacity, 128-granularity) and replaces
those two functions' source in memory (compiled with the official SHA pinned),
rebinding them on the already-imported modules. Official files on disk are
never modified. Failure to match the pinned official SHA/anchors is fail-closed.

Whitebox disclosure: applied only when H1B_CAP_PLAN=1 (A08 arm C); h1b_inject.py
imports capacity_patch and calls capacity_patch.init() before prefill, so the
production_builder.py:61 patch is active on the prefill/build path. The
production_runtime.py:128 patch is installed but with H1B_POOL=1 _step_h1b
replaces Controller.step entirely (that path does not execute it); it remains
for the non-release H1B_POOL=0 capacity-only path. The official source text is
read from /dev/shm/f6 (extracted from the image overlay tar) and checked against
the pinned official SHA-256 values below.
"""
import ast
import hashlib
import json
import os
from pathlib import Path

R = Path(__file__).resolve().parent
OFFICIAL_SHA = {
    'production_builder.py': '212971a9f14dce72739d07a4354d880f73650eab4db023e0f843c3d45b7f677c',
    'production_runtime.py': 'bf36c82a95330e31b703b13cd8fc1dffd36efa61f4a3925c4391c5cf118002f2',
}
CAP_GRANULARITY = 128

_CAP_BY_N = None
_PATCH_RECEIPT = {}


def _require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def _extract_method(src, filename, class_name, method_name):
    """Compile only one method function from source (no module-level side effects)."""
    tree = ast.parse(src, filename=filename)
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == class_name)
    fn = next(n for n in cls.body
              if isinstance(n, ast.FunctionDef) and n.name == method_name)
    fn.decorator_list = []
    fn.name = method_name
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    return compile(mod, f'<runtime-patch {filename}:{class_name}.{method_name}>', 'exec')


def _extract_func(src, filename, func_name):
    tree = ast.parse(src, filename=filename)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == func_name)
    fn.decorator_list = []
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    return compile(mod, f'<runtime-patch {filename}:{func_name}>', 'exec')


def _load_plan():
    case = os.environ['G2_CASE']
    _require(case == 'A08', f'capacity patch is A08-only, got {case}')
    path = R / (case + '-bucket-plan.json')
    plan = json.loads(path.read_text())
    by_n = {}
    for b in plan['buckets']:
        if not b.get('selected'):
            continue
        n, cap = int(b['n']), int(b['e_capacity'])
        _require(cap > 0 and cap % CAP_GRANULARITY == 0, f'invalid cap n={n} cap={cap}')
        by_n.setdefault(n, set()).add(cap)
    caps = {}
    for n, vals in by_n.items():
        _require(len(vals) == 1, f'ambiguous caps for n={n}: {sorted(vals)}')
        caps[n] = vals.pop()
    _require(bool(caps), 'empty capacity map')
    return plan, caps, hashlib.sha256(path.read_bytes()).hexdigest()


def capacity_for(n, e):
    """Plan-driven capacity: unique plan cap for n when e <= cap, else None."""
    global _CAP_BY_N
    if _CAP_BY_N is None:
        init()
    cap = _CAP_BY_N.get(int(n))
    if cap is None or int(e) > cap or int(e) < 1:
        return None
    return cap


def strict_capacity_for(n, e):
    """Strict runtime-patch helper: plan violation raises instead of None shape."""
    cap = capacity_for(n, e)
    if cap is None:
        raise RuntimeError(f"capacity plan violation n={n} e={e}")
    return cap


def init():
    global _CAP_BY_N, _PATCH_RECEIPT
    if _CAP_BY_N is not None:
        return _PATCH_RECEIPT
    _, caps, plan_sha = _load_plan()
    import production_builder as PB
    import production_runtime as PR

    receipts = {'plan_sha256': plan_sha, 'caps': {str(k): v for k, v in sorted(caps.items())},
                'official_files': {}}
    # --- production_builder.py:61 ---
    pb_path = Path(PB.__file__).resolve()
    pb_bytes = pb_path.read_bytes()
    pb_sha = hashlib.sha256(pb_bytes).hexdigest()
    _require(pb_sha == OFFICIAL_SHA['production_builder.py'],
             f'production_builder.py official SHA mismatch {pb_sha}')
    pb_src = pb_bytes.decode()
    old_pb = "assert (n,(e+1023)//1024*1024)==(item['n'],item['e_capacity'])"
    new_pb = "if (n, capacity_for(n,e))!=(item['n'],item['e_capacity']) or e > item['e_capacity']: raise RuntimeError('capacity plan mismatch')"
    _require(pb_src.count(old_pb) == 1, 'production_builder anchor drift')
    pb_src2 = pb_src.replace(old_pb, new_pb, 1)
    pb_fn = _extract_func(pb_src2, 'production_builder.py', '_build')
    PB.__dict__['capacity_for'] = capacity_for
    exec(pb_fn, PB.__dict__)
    PB._build = PB.__dict__['_build']  # original PB.build resolves _build via module globals
    receipts['official_files']['production_builder.py'] = {
        'path': str(pb_path), 'sha256_before': pb_sha,
        'sha256_after': hashlib.sha256(pb_path.read_bytes()).hexdigest(),
        'patch_anchor_line': 61}

    # --- production_runtime.py:128 ---
    pr_path = Path(PR.__file__).resolve()
    pr_bytes = pr_path.read_bytes()
    pr_sha = hashlib.sha256(pr_bytes).hexdigest()
    _require(pr_sha == OFFICIAL_SHA['production_runtime.py'],
             f'production_runtime.py official SHA mismatch {pr_sha}')
    pr_src = pr_bytes.decode()
    old_pr = "shape=(args[0].numel(),(args[3].shape[1]+1023)//1024*1024)"
    new_pr = "shape=(args[0].numel(), strict_capacity_for(args[0].numel(), args[3].shape[1]))"
    _require(pr_src.count(old_pr) == 1, 'production_runtime anchor drift')
    pr_src2 = pr_src.replace(old_pr, new_pr, 1)
    step_fn = _extract_method(pr_src2, 'production_runtime.py', 'Controller', 'step')
    PR.__dict__['capacity_for'] = capacity_for
    PR.__dict__['strict_capacity_for'] = strict_capacity_for
    exec(step_fn, PR.__dict__)
    patched_step = PR.__dict__.pop('step')
    PR.Controller.step = patched_step
    receipts['official_files']['production_runtime.py'] = {
        'path': str(pr_path), 'sha256_before': pr_sha,
        'sha256_after': hashlib.sha256(pr_path.read_bytes()).hexdigest(),
        'patch_anchor_line': 128}
    for name, rec in receipts['official_files'].items():
        _require(rec['sha256_before'] == rec['sha256_after'],
                 f'official file mutated: {name}')
    _CAP_BY_N = caps
    _PATCH_RECEIPT = receipts
    print('CAPACITY_PATCH_LOADED ' + json.dumps(receipts, sort_keys=True), flush=True)
    return receipts


def receipt():
    return _PATCH_RECEIPT
