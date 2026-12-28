"""Install preseeded Inductor autotune best-config files (G06 X1 candidate).

Data-only payload: the files under autotune_seed/ are coordinate-descent
tuning results (Triton launch geometry: XBLOCK/YBLOCK/R0_BLOCK/num_warps/
num_stages plus cache bookkeeping hashes) generated on the official image
from the PUBLIC G06 training graphs and public dev data. No model weights,
no training data, no precision change, no engine/audit-path change. See
autotune_seed/manifest.json for the per-file sha256 list and provenance.

Mechanism: with DPA_X1_AT=1 (G06), torch 2.9's native AutotuneCache reads
these .best_config files at kernel load (check_autotune_cache); a hit pins
the tuned launch config and skips runtime re-tuning. Files are copied to the
production cache root BEFORE any compile happens (f6_inject import time).

Env gates: DPA_AUTOTUNE_SEED=0 disables (byte-transparent no-op); only G06.
Rollback: DPA_X1_AT=0 + DPA_AUTOTUNE_SEED=0 restores v9ad behavior exactly.
"""
import os
import shutil


def install():
    if os.environ.get("DPA_AUTOTUNE_SEED", "1") != "1":
        print("[autotune_seed] disabled: DPA_AUTOTUNE_SEED=0", flush=True)
        return
    if os.environ.get("G2_CASE") != "G06":
        return
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "autotune_seed")
    dst = "/tmp/dpa-fast-cache-0"
    if not os.path.isdir(src):
        raise RuntimeError(f"[autotune_seed] seed directory missing: {src}")
    n = 0
    for dp, _, fns in os.walk(src):
        for fn in fns:
            if not fn.endswith(".best_config"):
                continue
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, src)
            target = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(p, target)
            n += 1
    print(f"[autotune_seed] installed {n} best_config files to {dst}", flush=True)


install()
