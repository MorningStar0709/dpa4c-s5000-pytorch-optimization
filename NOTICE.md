# Notices and Third-Party / Official Provenance

Copyright (c) 2026 Yixiang Zhang, except where noted below. This file records the provenance and licensing boundaries of code and materials referenced by or included in this repository.

## 1. Official contest starter scripts

The DPA4C on MTT S5000 competition (`dpa-submission/v1`, task package starter `ga-20261211-r3` / RC5.3 line) is organized by its contest organizers. Rights in the official starter templates and official delivery packages belong to the competition organizers.

- `train/run_train.sh` is derived from the official starter `run_train.sh`. Compared with the official starter it adds: precision-lock redline guards (`TORCH_ALLOW_TF32_MUBLAS_OVERRIDE`, `TF32_OVERRIDE_ENABLE`, `NVIDIA_TF32_OVERRIDE`, `TORCH_USE_MUSA_DOUBLE_CAST`, `DP_ACT_INFER`) executed before delegation; delegation handoff to `train/opt/run_train_opt.sh` with `DPA_TRAIN_F6` defaulting to `1` only when truly unset; and starter body logic (input materialization, MUSA environment, training, fail-closed freeze) retained from the official script. Official template portions remain under the organizer's rights; our modifications are licensed under MIT as stated in `LICENSE`.
- `infer/predict.sh` is derived from the official starter `predict.sh` (starter SHA-256 `989f9849853c11e4fe7765f6d1b2602633e7220beb7a9e65716c5b7d722e3c69`). Its only changes relative to that starter are two added blocks: shell exports `DP_TRITON_INFER` (default `0`, opt-in only) and `DPA_INFER_REPO_ROOT`, and an optional side-channel `PREDICT_TELEMETRY` stderr log block that tries `tools.dpa.infer_opt` and falls back to an inline dictionary on any failure. Protocol stdout format (`dpa4-predict-stream/1.0`) is unchanged. Official template portions remain under the organizer's rights; our modifications are licensed under MIT.
- `train/opt/run_train_opt.sh` and `train/f6/` are self-authored injection/operator/wrapper layers developed by the author (with the official F6 modules imported from the image overlay at runtime, never copied into these files).

## 2. Official materials NOT redistributed in this repository

The following official materials are **not** included in this repository and are **not** relicensed by us:

1. Official pristine `run_train_base.sh` (`ga-20261211-r3` starter `run_train.sh` copy, SHA-256 `0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c`). `train/opt/run_train_opt.sh` verifies this exact SHA-256 at runtime before deriving a temporary copy and refuses any other bytes with exit code `2`. Users with access to the official contest package must supply their own copy locally (`train/opt/run_train_base.sh` is listed in `.gitignore`).
2. Official `asset/starter/md.sh` (MD/LAMMPS inference entry script, SHA-256 `caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219`). v9af used this official script byte-unchanged. It is not shipped here (`infer/md.sh` is listed in `.gitignore`).
3. Official locked baseline container image `registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208` and the official F6 whole-machine delivery baked into it (`/opt/dpa4-delivery/f6/overlay.tar.gz`, SHA-256 `8ecbaf9b5be9a1ff0f1b02c68a51f5e0ec5c90849b21b532129c7d55195842ca`, 126 files including `production_runtime.py`, `production_builder.py`, `capture_lease.py`, `execution_contract.py`, `frozen_maps.py`, `map_plan.py`, `input_pool.py`, etc.). `train/opt/run_train_opt.sh` unpacks that official tarball read-only to `/dev/shm/f6` at runtime and overlays our `train/f6/` adaptations. No official overlay Python module is vendored in this repository, including under `tests/`.
4. Official competition task specification, timing configuration, leaderboard snapshots, and final B-board report PDF/JPG files (referenced by title and digest in `report/references.bib` and `data/source_hashes.csv`, not bundled).

## 3. External upstream reference (not vendored)

The post-contest public repository `lhhhappy/dpa4c-mtt-s5000` at `https://github.com/lhhhappy/dpa4c-mtt-s5000` (commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0`, MIT license, published 2026-12-24) is cited in the report and README strictly as an external comparison engine (Section 8 of the report). It is **referenced, not vendored**: no `.mu` MUSA device-kernel source files and no third-party Python modules from that repository are included in this repository.

## 4. Byte-identical copied scope

All files under `train/` (except the non-redistributed `train/opt/run_train_base.sh`) and `infer/predict.sh` are copied byte-for-byte from the v9af submission payload (attempt `173827`). Per-file SHA-256 verification against the submission source and original `manifest.sha256` is recorded in `provenance/PROVENANCE.md`. Early pre-F6 experimental modules (`train_opt` / `train_opt_exp` fixed-build, fused-adam, sync-elim, and capture-shim artifacts) are deliberately excluded because v9af does not use them.
