# Optimizing DPA4C on MTT S5000 within PyTorch/torch_musa: v9af Implementation Code and Technical Report

[![Code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25712439-blue)](https://doi.org/10.5281/zenodo.25712439) [![Report DOI](https://img.shields.io/badge/report%20DOI-10.5281%2Fzenodo.25711200-blue)](https://doi.org/10.5281/zenodo.25711200)

English | [Chinese (Simplified)](README.zh.md)  
**Author:** Yixiang Zhang  
**License:** Python scripts, shell scripts, the Makefile, Dockerfile build script, and machine-generated training configuration/plan payloads are under the MIT License; report text, LaTeX/TikZ sources, figures, curated data, and documentation/metadata are under CC BY 4.0. Full texts: [LICENSE-MIT](LICENSE-MIT) and [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0); exact non-overlapping file map in [LICENSE](LICENSE).

This repository contains **both** the **v9af implementation code (submission attempt `173827`)** for DPA4C on Moore Threads MTT S5000 GPUs and the accompanying technical report (`report.pdf`, LaTeX sources, figures, curated CSVs, and audit ledgers). It is not a report-only archive: the training bundle payload (`train/run_train.sh`, `train/opt/run_train_opt.sh`, `train/f6/`, recipes, bucket plans, plan arrays, and AutotuneCache tuning seeds), the inference script `infer/predict.sh`, a self-contained fallback image layer (`image/`), provenance ledgers (`provenance/`), and CPU-runnable unit tests (`tests/`) are first-class contents.

## Overview

This work studies **framework-level** optimization of DPA4C on Moore Threads MTT S5000 GPUs within the standard **PyTorch 2.9 / `torch_musa`** training stack, without hand-written MUSA C++ device kernels (`.mu` files) and without rewriting the engine. The only custom kernels in the integrated stack are **two Triton FP64 kernels** used for `EnergyLoss` fusion (forward and backward inside a custom `autograd.Function`), which are Python/Triton operator-layer components.

The training stack builds on the official locked baseline image and its bundled official F6 whole-machine graph-training overlay (`/opt/dpa4-delivery/f6/overlay.tar.gz`), layered with our self-authored injection, operator, and compiler-configuration modules under `train/f6/`. The official F6 overlay modules (`production_runtime.py`, `production_builder.py`, `capture_lease.py`, etc.) come from the **official image delivery, not from this repository**. Inference largely stays on the official path: MD/LAMMPS inference uses the official starter `md.sh` byte-for-byte unchanged (not redistributed here), and `infer/predict.sh` adds only an opt-in `DP_TRITON_INFER` switch (default `0`, off) and an optional stderr telemetry block. Our speedup therefore comes from **training** (`S_train=8.4757`), not inference (`S_infer=0.9964`).

Scope boundaries of the report remain unchanged: levers L1–L8 operate inside PyTorch/`torch_musa` graph capture, Inductor configuration, static pool residency, Triton operator fusion, and Python orchestration. The report formalizes the **operator–graph ceiling** as an **engineering soft ceiling** of the standard operator/capture stack on this hardware/software stack, **not** a physical hardware limit.

### Headline official results and boundary

| Metric / board | v9af (`attempt 173827`) | Reference / note |
|---|---|---|
| `S_total` | `2.9060` | Geometric composite $\sqrt{S_{\mathrm{train}} S_{\mathrm{infer}}}$ (rounded receipt value `2.9060`) |
| `S_train` | `8.4757` | A01 `8.0144`, A08 `9.6935`, G06 `7.8374` (G06 `+17.68%` over v9ad `6.6600` from L8 seed + X1) |
| `S_infer` | `0.9964` | Near parity; all nine inference cells lie in `0.9721`–`1.0097` |
| Application score | `95.2102` | A01 `95.5339` / A08 `90.0967` / G06 `100.0000` exact mean (gates $\geq 93 / 86 / 98$) |
| Public A-board rank | `95/142` (total), `40/142` (application) | `eligible=true`; 142 eligible A-board entries; 35.2% of entries score $<3\times$ |
| Revised hidden B-board (50 cards) | Outside the 19 compliant finalists | Official final report (2026-12-24): 19 compliant entries after organizer disqualification of two accounts for cross-account submission reuse; v9af is not among the 19 |
| B-board top entries (context) | `164.31` (rank 1), `158.30` (rank 2) | Rank 1 `train 732.64 / infer 36.85`; rank 2 `train 695.71 / infer 36.02` (50-card GM, not subtractable from A-board) |

Why is there a two-order-of-magnitude gap between our `S_total=2.9060` and the top custom-kernel entries (`164.31` / `158.30` on the B-board)? Report Section 8 compares our stack against the post-contest public repository `lhhhappy/dpa4c-mtt-s5000` at commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0` (MIT license, published 2026-12-24), which our report verifies statically as **20,972 lines of MUSA C++** across 30 `.mu` files plus **12,799 lines of Python** across 35 `.py` files (compiled at runtime via `libmtrtc`). That engine bypasses muBLAS and operator-graph assumptions with in-kernel FP16 WMMA (`FP32` master weights/moments), multi-step graph replay entered only every 500–1000 steps, and precomputed geometry. Its A-board submission reached `S_total=162.4367` (rank 1/142, `S_train=706.1315`, `S_infer=37.3665`, application score `95.4931` — only `0.28` application points above our `95.2102`) and B-board rank 2 (`158.30`). No `.mu` source code from that repository is vendored here. Full derivation and launch-count bridges are in [report.pdf](report.pdf) ([Report DOI `10.5281/zenodo.25711200`](https://doi.org/10.5281/zenodo.25711200)) and `report/sections/08-beyond-operator-graph.tex`.

## Repository layout

| Path | Contents |
|---|---|
| `train/` | v9af training payload: `run_train.sh` entry, `opt/run_train_opt.sh` F6 wrapper, `recipes/` (7 JSON recipes), and `f6/` (16 Python modules: 14 self-authored plus 2 official-overlay adaptations, 3 bucket plan JSONs, `f6-plans/`, and `autotune_seed/`). Official pristine `train/opt/run_train_base.sh` is **not** shipped. |
| `infer/` | `infer/predict.sh` (`dpa4-predict-stream/1.0` streaming entry with optional telemetry and `DP_TRITON_INFER=0` default). Official starter `infer/md.sh` is **not** shipped (byte-identical to official starter). |
| `image/` | `image/Dockerfile` (COPY-only fallback layer mirroring bundle `train/` layout under `/opt/dpa-opt/train/` plus `/opt/dpa-opt/LICENSE-MIT`, on official `t4-r4` baseline) and `image/README.md` (submitted `opt:v8` image identity, overlay origin, exact fallback path formulas, historical payload record). |
| `provenance/` | `provenance/PROVENANCE.md` (attempt/image/starter provenance and 686-file SHA-256 verification table) and `provenance/submission-173827.manifest.sha256` (historical submission manifest, for reference only). |
| `report/` | Report LaTeX sources (`main.tex`, `preamble.tex`, `references.bib`, `sections/01`–`10`, `appendix.tex`). |
| `report.pdf` | Compiled report PDF (tracked in git; also uploaded on Zenodo with each record). |
| `diagrams/our_stack.tex` | Native TikZ architecture diagram source. |
| `figures/` | Three 6.3-inch vector PDF figures, 300 dpi PNGs, and Python plotting scripts under `figures/scripts/`. |
| `data/` | 28 curated CSV tables plus `data/provenance.md` (units, sample sizes, uncertainty types, evidence tiers, and source experiments). |
| `number_audit.md` | Human-readable number reconciliation policy, exhibit mapping, and machine-checked JSON manifest. |
| `scripts/` | `audit_numbers.py`, `check_public_safety.py`, `check_image_redlines.py`, `build_code_package.py` (code Software ZIP), and `build_zenodo_package.py` (report source archive). |
| `tests/` | Standard-library `unittest` suites plus self-written minimal stubs under `tests/stubs/`. No official source files are vendored. |
| `metadata/` | `zenodo-metadata.json` (report record metadata), `software-zenodo-metadata.json` (code Software draft metadata), and `metadata/README.md`. |
| `Makefile`, `requirements.txt` | Build/test/audit/package targets and the `matplotlib>=3.7` dependency (required for `scripts/audit_numbers.py` and `tests/test_audit_numbers.py`, which load figure scripts, and for regenerating figures). |
| `LICENSE`, `LICENSE-MIT`, `LICENSE-CC-BY-4.0`, `NOTICE.md`, `.gitignore`, `.dockerignore` | Dual-license declaration and texts, provenance notices, ignore rules for official local files. |

## Levers and module map

Final adoption statement from report Section 4 (`report/sections/04-levers.tex`): **L1 pool+X7** (L2 overlaps L1 and is not stacked), an **A08-only guard fast path** from L3 (`h1b_fast_guard`, default on A08; A01 and G06 keep the official guard), **L6** loss fusion on all tasks, **L7** Inductor tiling on A01/G06, and **L8** offline tuning seeds on G06; **L4**, **L5**, and L3's early pre-stamp `slim_guard` variant were not adopted as standalone arms. In v9af specifically, the wrapper also turns on X1 coordinate-descent compiler tuning by default for **G06** formal recipes (in addition to A01) alongside the G06 AutotuneCache seed, raising official G06 training ratio from `6.6600` (v9ad) to `7.8374` (`+17.68%`, report Table 1).

### Report levers and final adoption

| Lever | Mechanism | Status in v9af |
|---|---|---|
| Official F6 whole-machine overlay (external base) | Official bucketed graph capture (`CaptureLease` replay, compiled lower graphs, cold admission) from `/opt/dpa4-delivery/f6/overlay.tar.gz` inside official `t4-r4` baseline image | **Official image dependency, not shipped in this repo**; unpacked read-only to `/dev/shm/f6` by wrapper |
| L1 (static pool residency family) | Resident `InputPool` holding static per-frame neighbor graph (`edge_index`/`edge_vec`/`edge_mask`) and labels; native sampler advances unchanged; sampled frames composed as fixed-shape batches | **Adopted** (`DPA_B1_POOL=1` default for A01/G06 via `b1_inject.py` + `h1b_a01_ops.py` + `h1b_frameid.py`) |
| X7 (split-K weight-gradient reduction) | During graph capture only, target radial-embedding weight-grad GEMMs (`(M,N)` in `{(16,48),(24,8)}`, `K>=1024` divisible by `S`) become `bmm` over `S` chunks plus sum; `S=32` default | **Adopted** on A01/G06 (`X7_SPLIT_S=32` default; `0` turns off to v9i-equivalent baseline; A08 shapes do not trigger) |
| L2 (preload overlap / consecutive-window prewarm) | Prewarm `graph_preload_cache` over native consecutive-frame windows during cold start/warmup without touching sampler state | **Overlaps L1; not stacked with L1** (`preload_graphs.py` b4 adaptation retained in payload and F6 install list) |
| L3 (guard fast paths) | Per-step stamp checks (device, storage, offset, ptr, shape, stride, dtype, immutable version) in process; fallback to official guard on structural anomalies | **A08-only `h1b_fast_guard` adopted** (`H1B_FAST_GUARD=1` default, installed only by A08 `h1b_inject.py`); `slim_guard` not adopted; A01/G06 official guard |
| L4 (standalone in-graph compose arm) | Historical L4 experiment arm recapturing F6 graph with `gather_body`/`compose_batch_into` | **Not adopted as the report's standalone L4 arm** (see note below on H1b code wiring vs. report L1/L4 labels) |
| L5 (inference graph capture) | Inference capture/shim stack (`infer/capture/`, `b12_layer`) | **Not integrated**; removed in v9ad, and v9af `infer/md.sh` is byte-identical to official starter |
| L6 (`EnergyLoss` fusion) | Two Triton FP64 kernels inside `autograd.Function` replace ~45 eager forward + ~18 backward launches for supported rectangular `mse` energy+force loss | **Adopted on A01, A08, G06** (`DPA_LOSS_FUSION=1` default; fail-closed fallback to original loss on unsupported configs) |
| L7 (Inductor tiling configuration) | Re-apply `max_fusion_size=64`, `triton.max_tiles=2`, `prefer_nd_tiling`, `tile_reductions`, `persistent_reductions=True` at `torch.compile`, `compile_fx`, and `Scheduler.__init__` | **Adopted on A01 and G06; off on A08** (`DPA_INDUCTOR_TILING_TASKS=A01,G06` default) |
| L8 / X1 (offline coordinate-descent tuning and cache seeds) | Offline CD produces launch-geometry `.best_config` caches; runtime `AutotuneCache` hits skip online re-tuning; X1 enables Inductor `coordinate_descent_tuning` for online cold tuning where budget permits | **L8 G06 seed adopted (615 `.best_config` files)**; **X1 ON by default for A01 and G06** formal recipes (`numb_steps>=2000`) and **OFF for A08** (cold tuning would exceed 1800 s timeout) |

Note on code vs. report L1/L4 labels: report Section 4's prose and diagram describe L1 pool residency using the out-of-graph compose illustration, and Section 6's standalone L4 arm describes an earlier unaligned in-graph experiment. The shipped v9af `train/f6/b1_inject.py` and `run_train_opt.sh` injection block default (`DPA_B1_POOL=1`) to the later v9g+ **H1b in-graph gather/compose** wiring: native `FrameIdSampler` frame IDs, pool gather and static-shape composition inside a freshly re-admitted captured bucket graph, and native Adam eager/foreach outside. `DPA_B1_POOL=0` disables B1 injection and runs the official F6-only chain. This repository reports the code's real wiring as written and points to both the code docstrings and report sections for full context.

### File-level module map

All 16 `train/f6/*.py` files plus wrapper, entry, and data-only payload directories are mapped below (14 `.py` files are self-authored; `population_samples.py` and `preload_graphs.py` are `f6-adapt` adaptations of official same-named overlay modules — see `NOTICE.md`). Official overlay core modules belong to the image F6 delivery (`/opt/dpa4-delivery/f6/overlay.tar.gz`) and their on-disk bytes are never modified. Exact existence-check scope (BL3): after unpacking and copying payload into `/dev/shm/f6`, the wrapper's `for _m in ...; do` loop (`run_train_opt.sh` lines 157–166) checks presence of **29 module `.py` files**, namely `production_runtime`, `production_builder`, `g1_bucket`, `capture_lease`, `cold_admission`, `preload_overlay`, `t1_overlay`, `joint_compaction`, `edge_certificate`, `f6_inject`, `population_samples`, `preload_graphs`, `formal_telemetry`, `h1b_inject`, `h1b_frameid`, `capacity_patch`, `h1b_frameid_a08`, `b1_inject`, `h1b_a01_ops`, `x7_splitk`, `x1_at`, `h1b_fast_guard`, `inductor_tiling`, `autotune_seed_install`, `tail_padding`, `input_pool`, `sampler_state`, `map_plan`, `checked_plan`. Official modules **not** in that 29-name loop include `graph_preload_cache` (imported at runtime by `preload_graphs.py` from image paths), `fast_guard` (official overlay guard; our separate `h1b_fast_guard` IS in the loop), and `metadata_census` (imported under `try/except` by `f6_inject.py`); `loss_fusion` is likewise copied to `/dev/shm/f6` but loaded via the `f6_inject` hook rather than listed in `for _m`.

| File / directory | Responsibility in v9af (verified from source docstrings and code) |
|---|---|
| `train/run_train.sh` | Official starter training entry plus front precision redline guards (`TF32` overrides, `DP_ACT_INFER`) and delegation prelude: defaults `DPA_TRAIN_F6=1` when truly unset and execs bundle `train/opt/run_train_opt.sh`. Without delegation, materializes `input.json` from recipe + `pretrained-dev.pt` model params, runs `deepmd.main` training, and freezes `frozen.pt2` fail-closed. |
| `train/opt/run_train_opt.sh` | F6 bundle wrapper: resolves and SHA-256-pins pristine official `run_train_base.sh` (`0ac0cef...`), enforces precision and switch gates (exit 2 usage/validation, exit 3 composition/precision refusals), unpacks official `overlay.tar.gz` to `/dev/shm/f6`, overlays our `train/f6/` modules and plans, validates required module presence, and derives a temporary base copy with F6 env and injection block before exec. |
| `train/f6/f6_inject.py` | F6 G-arm installation wrapper for derived base (`/dev/shm/f6`): replicates official `child_combo` variant-A + `child_g2` G-arm install order, disables metadata census recorder, and appends env-gated loss-fusion hook (`DPA_LOSS_FUSION=1`) wrapping `Trainer.run` for stats. |
| `train/f6/f6_plan_gen.py` | Offline plan-generation recorder (native run, no numeric change): records exact lower-boundary ABI `(n, E)` and reader frame picks per training step to `F6_PLAN_OUT` JSON (`numb_steps` plan input generation, `G2_CASE` scoped). |
| `train/f6/population_samples.py` | f6-adapt adaptation of official `population_samples.py`: cold-only representative frame selection from immutable reader populations supporting `batch_size>1` comma-separated frame lists; `batch_size=1` behavior identical to official module. Shadows official overlay copy in `/dev/shm/f6` by wrapper copy order. |
| `train/f6/preload_graphs.py` | f6-adapt adaptation of official `preload_graphs.py`: precomputes native GPU preload graphs from reader populations (consecutive-frame windows for `batch_size>1` readers); never calls `get_batch`, shuffle, forward/backward, or optimizer; sampler state protected. Also shadows official overlay module. |
| `train/f6/h1b_inject.py` | A08 H1b injection (end-to-end `get_data` elimination via captured gather): enumerates 562 A08 frames in prefill, captures `(sid,setid,fid)` via `FrameIdSampler`, runs pool gather + official bucket lower/loss/backward in graph with re-run D6 cold admission, patches `LossSlots` Adam foreach, validates `H1B_ADAM`/`H1B_POOL`/`H1B_CAP_PLAN`/`H1B_P0`/`H1B_P1`/`DPA_DISP_RNG_KEEP`/`H1B_FAST_GUARD` env gates fail-closed, and installs A08 `h1b_fast_guard`. |
| `train/f6/h1b_frameid_a08.py` | A08 single-frame (`batch_size==1`, single set) host-side `FrameIdSampler`: context-gated `_get_subdata`/`_load_set` hooks capturing authoritative `idx` and `set_count` without materializing/uploading frames; fails closed on wrong shape, `pair_margin`, modifier, `batch_size != 1`, sid/active-set mismatch, or missing/duplicate hook call. Bound to `sys.modules["h1b_frameid"]` for A08 by wrapper. |
| `train/f6/h1b_frameid.py` | Aligned N-frame `FrameIdSampler` for A01/G06 (`b1` and `b4` supported): binds `sid` in closure, supports both index-shuffle and physical-shuffle reader variants (recovering original frame IDs via recorded permutation and content hash), fails closed on shape/set/margin/reader-variant anomalies. |
| `train/f6/b1_inject.py` | A01/G06 full-frame pool + H1b injection (`DPA_B1_POOL=1` default): prefill dense neighbor graph + label resident pool, per-step native sampler advancing only frame IDs, in-graph gather/compose (with v9v `nf=1` pre-compose for A01 and `compose_fast` for G06 `b4`), cold re-admission with bitwise native prepared-args probes, and `DPA_DISP_RNG_KEEP` validation RNG-keep hook (`disp_freq=1000` alignment). Validates `B1_ADAM`, `H1B_POOL`/`STAGE1_POOL`, `H1B_CAP_PLAN` (must be 0 on A01/G06) fail-closed. |
| `train/f6/h1b_a01_ops.py` | Pure torch/numpy per-frame prefill field helpers and N-frame static-shape batch composition ops (no overlay imports at module import): builds fixed-width neighbor rows and composes ordered N-frame edges, padding, destination/source permutation and `row_ptr` matching official `checked_frame` semantics, with N+4 int64 control tensor ABI (`[pad, e_0..e_{N-1}, E_total, c0d, c0s]`). |
| `train/f6/capacity_patch.py` | A08 plan-driven edge capacity patch (`H1B_CAP_PLAN=1`): loads `A08-bucket-plan.json` (128-granularity caps), verifies official `production_builder.py` / `production_runtime.py` SHA-256 pins and unique AST/source anchors in memory, replaces 1024-rounding with plan-driven capacity checks (`capacity_for` / `strict_capacity_for`), and verifies on-disk bytes unchanged (`sha256_before == sha256_after`). Fails closed on any drift. |
| `train/f6/h1b_fast_guard.py` | Semantically-equivalent per-step fast path for `CaptureLease.guard()` (`H1B_FAST_GUARD=1`): inlines lease/maps/token stamp checks and parameter/buffer/grad/slot comparisons, delegates structural anomalies (key reorder, extra/missing keys, token object change, grad-presence change) to original official guard without changing accept/reject outcome, and revokes on any true violation. Installed only when A08 `h1b_inject` calls `install()`. |
| `train/f6/x7_splitk.py` | X7 split-K runtime patch (`X7_SPLIT_S`, wrapper default `32`): wraps Inductor `extern_kernels.mm`/`addmm` and graph-capture context `__enter__`/`__exit__` so only during capture and only for target 2D `float32` GEMM shapes `(M,N)` in `{(16,48),(24,8)}` with `K>=1024` and `K%S==0` it executes `bmm` split-K + sum. Outside capture or with `S=0` (off) every call goes to the original kernel. |
| `train/f6/x1_at.py` | X1 compiler-level coordinate-descent tuning switch (`DPA_X1_AT`, `X1_AT_NO_AUTO_INSTALL=1` test override): sets `torch._inductor.config.coordinate_descent_tuning=True` and re-applies it at `compile_fx` and `Scheduler.__init__` entry points idempotently. |
| `train/f6/loss_fusion.py` | L6 fused `EnergyLoss` (`loss_fusion`): Triton FP64 `_loss_fwd_kernel` and `_loss_bwd_kernel` inside `_FusedEnergyForceMSE` (`torch.autograd.Function`), preserving external 0-D `pref_e`/`pref_f` slots and display metrics; `_prepare` enforces strict fail-closed eligibility (returns fallback reason to original `LossSlots.call` and updates `STATS['fallback']` for unsupported flags, dtypes, shapes, ragged `n_node`, `frame_mask`, etc.). |
| `train/f6/inductor_tiling.py` | L7 Inductor tiling config: applies `TILING_CONFIG` (`max_fusion_size=64`, `max_tiles=2`, `prefer_nd_tiling`, `tile_reductions`, `persistent_reductions`) at `torch.compile`, `compile_fx`, and `Scheduler.__init__` (process-local). Imported only when wrapper sets `DPA_INDUCTOR_TILING=1`. |
| `train/f6/autotune_seed_install.py` | G06 offline tuning seed installer (`DPA_AUTOTUNE_SEED`, default `"1"`): on G06 only, copies shipped `autotune_seed/**/*.best_config` files into production cache root `/tmp/dpa-fast-cache-0` before compile so torch's native `AutotuneCache` hits skip online tuning. `DPA_AUTOTUNE_SEED=0` is a byte-transparent no-op. |
| `train/recipes/` (7 JSON) | Active recipes: `A01.json` (bs=1, 48k steps, V4 lr/force settings, `disp_freq=1000`), `A08.json` (bs=1, 30k steps, `disp_freq=1000`), `G06.json` (bs=4, 12k steps HOF12K, `disp_freq=1000`), plus historical `A01_V1.json`–`A01_V4.json` variants (`A01_V4.json` and active `A01.json` differ in **only one key**, `training.disp_freq`: `100` vs `1000` — verified by recursive JSON diff; `start_pref_f` is `100.0` in both). Non-DeepMD metadata keys (`schema_version`, `task`, `notes`, `description`) are stripped at runtime by `run_train.sh`. |
| `train/f6/*-bucket-plan.json` (3 files) | Regenerated official-method F6 bucket plans for our HOF recipes (`A01` b1 K4, `G06` b4 K4, `A08` K9 plan with 128-granularity `e_capacity` values used by `capacity_patch.py`). Copied to `/dev/shm/f6` by wrapper. |
| `train/f6/f6-plans/` | Machine-generated plan observations: 3 top-level `*-observations.json` files plus 3 subdirectories (`A01-payloads/`, `A08-payloads/`, `G06-payloads/`) holding 19 per-payload signature `.json` files and 19 matching `.npz` plan arrays; copied to `/dev/shm/f6-plans` by wrapper. Contains only plan tensors/geometry indices and input/label flags — no model weights. |
| `train/f6/autotune_seed/` | 615 `.best_config` scalar Triton tuning files (XBLOCK/YBLOCK/R0_BLOCK/`num_warps`/`num_stages` and cache bookkeeping hashes, `found_by_coordesc=True`, ~132 KB total) plus `manifest.json` with per-file size, SHA-256, image, recipe, and rebuild provenance. |

## Running on MTT S5000 (official environment)

Training requires access to the official contest environment and Moore Threads S5000 GPUs (Bohrium pods or equivalent official evaluation image). External readers without Bohrium/official image permissions **cannot** reproduce S5000 GPU training on a local workstation; they can still run all CPU offline checks in the next section.

### Step 1: official image and F6 overlay check

- Official locked baseline image: `registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208`.
- Submitted container image (`image.ref`): `registry.dp.tech/dptech/dp/native/prod-4864231/4784063/dpa4-s5000-opt:v8`, OCI digest `sha256:96a03ba14906b211b3366a69ce5606be56d217dda7c8af7e8d7408fd5e9e49b7`. v9af did not rebuild the image for its training payload: the bundle `train/` directory supplies the active wrapper and payload (see `image/README.md`).
- The official F6 delivery tarball `/opt/dpa4-delivery/f6/overlay.tar.gz` is **already included in the official `t4-r4-20261208` baseline image** (verified on pods launched directly from that baseline; SHA-256 `8ecbaf9b5be9a1ff0f1b02c68a51f5e0ec5c90849b21b532129c7d55195842ca`). Confirm it is present inside the container:

```bash
test -f /opt/dpa4-delivery/f6/overlay.tar.gz && ls -l /opt/dpa4-delivery/f6/overlay.tar.gz
sha256sum /opt/dpa4-delivery/f6/overlay.tar.gz
# Expected SHA-256: 8ecbaf9b5be9a1ff0f1b02c68a51f5e0ec5c90849b21b532129c7d55195842ca
```

### Step 2: official pristine run_train_base.sh placement

`train/opt/run_train_opt.sh` never modifies official `/opt` files. Instead it makes a temporary derived copy of the **pristine official `run_train_base.sh`** (the `ga-20261211-r3` starter `run_train.sh` copy, SHA-256 `0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c`), checks its SHA-256 **before and after** derivation, checks anchor strings, and refuses any mismatch with **exit code 2**.

Because that script is official starter material, this repository **does not redistribute it**. Obtain it from your official `ga-20261211-r3` starter package and verify:

```bash
# Set this to your local official starter copy (outside this repo or inside train/opt/):
OFFICIAL_BASE=/path/to/official/run_train_base.sh
sha256sum "$OFFICIAL_BASE"
# Expected: 0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c
```

There are two supported ways to place it, and their precedence follows `run_train_opt.sh` lines 38–49 exactly:

- **Method A — `DPA_TRAIN_BASE_SCRIPT` environment variable (no copy into `train/opt/`):**

  ```bash
  export DPA_TRAIN_BASE_SCRIPT="$OFFICIAL_BASE"
  ```

  This works through `bash train/run_train.sh ...` **provided `train/opt/run_train_base.sh` does not exist** (and also works when invoking `bash train/opt/run_train_opt.sh ...` directly). Here is why: `run_train.sh` sets `DPA_OPT_DELEGATED=1` and `DPA_OPT_TRAIN_DIR=<bundle>/train/opt` when it delegates. `run_train_opt.sh` line 38 checks `DPA_OPT_DELEGATED == 1 && -f "${_OPT_TRAIN_DIR}/run_train_base.sh"`; if that file is absent, the condition is false and the script falls into the `else` branch which reads `DPA_TRAIN_BASE_SCRIPT` (lines 43–48). Conversely, if both `train/opt/run_train_base.sh` exists and you run via `run_train.sh`, the sibling file under `_OPT_TRAIN_DIR` wins over `DPA_TRAIN_BASE_SCRIPT`. An explicit `DPA_TRAIN_BASE_SCRIPT` pointing to a nonexistent file also fails closed with exit 2 rather than silently picking another script when it is non-empty.

- **Method B — copy next to the wrapper as `train/opt/run_train_base.sh`:**

  ```bash
  cp "$OFFICIAL_BASE" train/opt/run_train_base.sh
  # Optional local sanity check of placement:
  sha256sum train/opt/run_train_base.sh
  ```

  `train/opt/run_train_base.sh` is listed in `.gitignore` and `.dockerignore`, so git and `image/Dockerfile` builds never pick it up. When you run `bash train/run_train.sh ...`, `_OPT_TRAIN_DIR` is `train/opt` and `DPA_OPT_DELEGATED=1`, so line 38 selects `train/opt/run_train_base.sh` and verifies its SHA-256. Both methods reach the exact same wrapper derivation path; never run `sha256sum -c` against official non-redistributed scripts expecting the scanner to allow them on disk (`check_public_safety.py` rejects official base script bytes by design — remove them or run the scanner in a clean checkout).

### Step 3: official md.sh placement and inference entrypoints

v9af's MD/LAMMPS MD inference (`infer/md.sh`) is **byte-identical** to the official starter `asset/starter/md.sh` (SHA-256 `caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219`). The earlier v9p capture shim in `md.sh` was removed in v9ad (lever L5 left unintegrated). Copy the official file from your task package (it is gitignored and `.dockerignore`d, and `check_public_safety.py` refuses its exact official bytes inside the tree if you run a pre-publication scan — for public redistribution omit it):

```bash
cp /path/to/official/asset/starter/md.sh infer/md.sh
sha256sum infer/md.sh
# Expected: caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219
```

`infer/predict.sh` (shipped, byte-identical to v9af's submission) runs the streaming `dpa4-predict-stream/1.0` entrypoint (`bash infer/predict.sh --serve --model <MODEL_PT>`). Relative to official starter `predict.sh` (SHA-256 `989f9849853c11e4fe7765f6d1b2602633e7220beb7a9e65716c5b7d722e3c69`) it differs only by two added blocks (+36 lines total): shell exports `DP_TRITON_INFER="${DP_TRITON_INFER:-0}"` and `DPA_INFER_REPO_ROOT`, and a Python block logging `PREDICT_TELEMETRY` to stderr. That telemetry block tries `from tools.dpa.infer_opt import collect_predict_telemetry` (also checking `<repo>/tools/dpa/infer_opt` directory) — because this repository intentionally contains no `tools/` directory, that import raises `ImportError` and the `try/except Exception` handler **automatically uses the built-in fallback dictionary** containing device/backend and env values. The stdout JSON protocol is untouched, and default `DP_TRITON_INFER=0` keeps the official eager inference path.

### Step 4: training command and recipes

Run from the repository/bundle root with `--task`, `--recipe`, `--data`, and `--output` (`run_train.sh` also accepts optional `--pretrained-model <MODEL_PT>` or `DPA_PRETRAINED_MODEL`; otherwise it searches `<DATA_DIR>/pretrained-dev.pt`, `<DATA_DIR>/models/pretrained-dev.pt`, `<dirname DATA_DIR>/pretrained-dev.pt`, and `/dev/shm/dpa-data/models/pretrained-dev.pt`). `<DATA_DIR>` must contain DeepMD systems with `type.raw` under `train/` or `validation/` (or `data/train` / `data/validation`). Use output directories **outside** this git tree (for example `/tmp/...`) so run artifacts never trigger repository public-safety path checks:

```bash
TASK=A01   # one of A01, A08, G06
DATA_DIR=/tmp/dpa-official-data/$TASK
OUT_DIR=/tmp/dpa-v9af-out/$TASK

bash train/run_train.sh --task "$TASK" --recipe "train/recipes/${TASK}.json" --data "$DATA_DIR" --output "$OUT_DIR"
```

Expected outputs in `$OUT_DIR` include `input.json` (materialized runtime DeepMD config with 118-element `model_params` extracted from the checkpoint and bound dataset systems), `train.log`, `model.ckpt.pt` (normalized to a regular non-symlink file with matching SHA-256 by the v9j hardening block in the derived wrapper), and `frozen.pt2` (freeze errors are never swallowed by `|| true`).

### Environment switches and fail-closed behavior

Only environment switches read by shipped v9af code are listed. Exit codes from the shell wrapper: `2` = usage, missing/SHA-drifted base script, missing overlay/module, or invalid switch value; `3` = precision redline or unverified composition refusal; otherwise the base script's exit code is propagated via `exec`.

| Variable | Default in v9af (through `train/run_train.sh`) | Allowed values and fail-closed behavior |
|---|---|---|
| `DPA_TRAIN_F6` | `1` (set by `run_train.sh` only when truly unset; wrapper itself defaults `_F6` to `0` if called directly) | `1` runs F6 chain; `0` or empty string `""` takes the pristine official base branch (`exec bash "$BASE_SCRIPT"`, wrapper lines 89–95) **provided** base SHA/anchors pass and the pre-branch redlines below are clean; other `DPA_TRAIN_F6` values exit `2` |
| `DPA_TRAIN_BASE_SCRIPT` | Unset | Path to pristine official base script; used when `_OPT_TRAIN_DIR/run_train_base.sh` is not selected (see Step 2). Must exist and match SHA-256 `0ac0cef...` or exit `2` |
| `DPA_OPT_TRAIN_DIR` / `DPA_OPT_DELEGATED` | `DPA_OPT_TRAIN_DIR` unset (bundle `<train>/opt` preferred); `DPA_OPT_DELEGATED` unset (`run_train.sh` sets to `1` on handoff) | `DPA_OPT_TRAIN_DIR` overrides opt wrapper lookup directory; pre-setting `DPA_OPT_DELEGATED=1` skips wrapper delegation and runs base path |
| `DPA_PRETRAINED_MODEL` | Unset (auto-search under `--data` and `/dev/shm/dpa-data/models/`) | Path to pretrained `.pt` model; `--pretrained-model` flag overrides it |
| `H1B_FAST_GUARD` | `1` (wrapper exports `1` when unset or empty) | `0` or `1`, otherwise exit `2`. `1` installs fast guard **only on A08** (`h1b_inject.py` calls `install()`); A01/G06 keep official `CaptureLease.guard` |
| `X7_SPLIT_S` | `32` | Non-negative integer digits (`0` disables split-K and leaves baseline GEMMs untouched); non-digit values (`abc`, `-1`, `1.5`) exit `2` |
| `DPA_X1_AT` | `1` for `A01` and `G06`, `0` for `A08` (derived env block) | `0` or `1` (empty string falls back to task default via `${DPA_X1_AT:-...}`), otherwise exit `2`. Independently forced to `0` whenever effective `training.numb_steps < 2000` (smoke recipes); missing, non-int, boolean, negative, or unreadable `numb_steps` exits `2` |
| `DPA_LOSS_FUSION` | `1` for A01, A08, G06 | `0` or `1`, otherwise exit `2` in derived env block. Even when `1`, unsupported loss/tensor configurations fall back per step to original `LossSlots.call` (counted in `STATS['fallback']`) |
| `DPA_INDUCTOR_TILING` | `auto` (with `DPA_INDUCTOR_TILING_TASKS` defaulting to `A01,G06`, so A01 and G06 `1`, A08 `0`) | `auto`, `0`, or `1`, otherwise exit `2` in derived env block. `DPA_INDUCTOR_TILING_TASKS` customizes the comma list in `auto` mode, **but line 276 is `export DPA_INDUCTOR_TILING_TASKS="${DPA_INDUCTOR_TILING_TASKS:-A01,G06}"`, so unset OR explicit empty string `""` is reset by `:-` to `A01,G06`** (the older line-278 comment about empty disabling all is stale). The reliable global OFF switch is `export DPA_INDUCTOR_TILING=0` (and `1` forces ON globally) |
| `DPA_AUTOTUNE_SEED` | `1` (read in Python injection block via `os.environ.get("DPA_AUTOTUNE_SEED", "1") == "1"`) | Only exact string `"1"` enables on `G2_CASE == "G06"`; any other value disables (no-op). Combined rollback `DPA_X1_AT=0` + `DPA_AUTOTUNE_SEED=0` restores v9ad-equivalent G06 behavior |
| `DPA_B1_POOL` | `1` for A01/G06 in injection block | `0` or `1` for A01/G06; `0` skips `b1_inject` (F6-only chain), any other value exits `2` (Python `SystemExit(2)`). A08 does not read `DPA_B1_POOL` |
| `DPA_DISP_RNG_KEEP` | `1` (in both `b1_inject.py` and `h1b_inject.py`; empty string also defaults to `1`) | `0` or `1`, otherwise `SystemExit(2)`. `1` consumes the native validation draw at non-display multiples of 100 when `disp_freq=1000` so frame sequences stay aligned with the 100-step cadence |
| `H1B_ADAM` / `B1_ADAM` / `H1B_POOL` | A08: `H1B_ADAM=foreach` (wrapper default), `H1B_POOL=1`; A01/G06: `B1_ADAM=native`, `H1B_POOL` (`STAGE1_POOL` legacy fallback) `1` | `H1B_ADAM` / `B1_ADAM` must be `native`, `foreach`, or `fused`; `H1B_POOL` must be `0` or `1`; invalid values exit `2` in module headers |
| `H1B_CAP_PLAN` / `H1B_P0` / `H1B_P1` | Wrapper sets `H1B_CAP_PLAN=1`, `H1B_P0=1`, `H1B_P1=1` for A08 only; for A01/G06 `H1B_CAP_PLAN` must remain unset/`0` | A08 refuses inherited `H1B_CAP_PLAN=0` with exit `2` (128-granularity plan requirement); `H1B_CAP_PLAN=1` on A01/G06 refuses with exit `2` (A08-only). `H1B_P0`/`H1B_P1` must be `0` or `1` |
| Precision / composition redlines | All unset or `0` | **Prechecked in `run_train.sh` before delegation (lines 35–45) and again in `run_train_opt.sh` (lines 64–74): only 5 variables** — `TORCH_ALLOW_TF32_MUBLAS_OVERRIDE`, `TF32_OVERRIDE_ENABLE`, `NVIDIA_TF32_OVERRIDE`, `TORCH_USE_MUSA_DOUBLE_CAST`, and `DP_ACT_INFER` (`run_train.sh` does NOT precheck the next two). Each refuses non-empty `!=0` with **exit `3`** (`DP_ACT_INFER=1` risks torch_musa #150 stale RNG). **`DPA_TRAIN_SYNC_ELIM` and `DPA_TRAIN_FIXED_BUILD` are checked only in `run_train_opt.sh` lines 81–87, before the `DPA_TRAIN_F6` branch:** non-empty and `!=0` exits **`3` even when `DPA_TRAIN_F6=0`** (so pristine `DPA_TRAIN_F6=0` execution still requires both unset or `0`, clean precision gates, and base SHA match). Legacy `train_opt`/`train_opt_exp` modules are not shipped |
| `DPA_LOSS_COUNT` (internal diagnostic) | Unset (off) | **Leave unset**: optional in-repo diagnostic module `loss_launch_count` was never part of v9af candidate payload and is not distributed here |

## CPU-only verification and tests

CPU offline checks split into **two dependency tiers** (use `-B` / `PYTHONDONTWRITEBYTECODE=1` in both so no `.pyc` files are written):

- **Tier A — report number audit and its tests (need `matplotlib>=3.7`):** `scripts/audit_numbers.py` imports `figures/scripts/fig1`–`fig3` scripts (around lines 364–366), which `import matplotlib` at module top. Therefore running `scripts/audit_numbers.py`, `tests/test_audit_numbers.py`, full discovery `python3 -B -m unittest discover -s tests -t .` (`make test`), or `make audit` on a full git clone (or report source archive) **requires `matplotlib>=3.7`** (`python3 -m pip install -r requirements.txt`). On a machine without `matplotlib`, `audit_numbers.py` fails with `ModuleNotFoundError: No module named 'matplotlib'` (exit `2`) — `matplotlib` is not only needed for redrawing figures.
- **Tier B — pure standard-library code/shell/safety tests (no `matplotlib`, no `torch`, no `numpy`, no third-party packages):** the 11 test modules listed explicitly in the command below (all test modules except `tests.test_audit_numbers`) use only the Python standard library and self-written stubs under `tests/stubs/`. This subset has been verified to exit `0` in a clean `python3 -m venv --without-pip` environment with zero site-packages.

### Offline verification commands

On a full `git clone` (or report source archive), run the full verification tier (requires installing `requirements.txt` first):

```bash
python3 -m pip install -r requirements.txt

python3 -B scripts/audit_numbers.py
python3 -B scripts/check_public_safety.py
python3 -B -m unittest discover -s tests -t .
python3 -B scripts/check_image_redlines.py image/Dockerfile
```

To run only the pure-standard-library code/shell/safety subset (works without `matplotlib`, and also works inside an unpacked code ZIP root by replacing `-m unittest mod1 ...` with `python3 -B -m unittest discover -s tests -t .`):

```bash
python3 -B -m unittest tests.test_v9j_x7_splitk tests.test_v9l_x1_at tests.test_wrapper_and_switches tests.test_h1b_inject_and_capacity tests.test_h1b_fast_guard tests.test_h1b_frameid_a08 tests.test_compiler_and_loss_fusion tests.test_public_safety_extended tests.test_image_redlines tests.test_build_code_package tests.test_provenance_and_metadata
```

Expected results and tree differences (all counts verified by real runs):

- `scripts/audit_numbers.py` (**needs `matplotlib>=3.7`**, `data/`, `report/`): exits `0` with `total checks: 967` on a full git checkout or report source archive (with `requirements.txt` installed). It audits `data/` and `report/` report literals and algebra — **not** runnable inside a standalone code Software ZIP because `data/` is not shipped there.
- `scripts/check_public_safety.py` (stdlib only): exits `0` with `PUBLIC SAFETY PASS: 0 issues ...` in full checkout and inside unpacked code ZIP. It enforces internal path/token/secret/CJK rules (CJK only in `README.zh.md`), official `run_train_base.sh` (`0ac0cef...`) and `md.sh` (`caa84ac...`) SHA-256 blacklists, forbidden directories/binaries, and `.npz` size/path rules (exact-SHA upstream exemptions documented in `provenance/PROVENANCE.md` §4).
- Full `unittest discover` (`python3 -B -m unittest discover -s tests -t .` or `make test`, **needs `matplotlib>=3.7`** on full checkout): on a full `git clone` with `requirements.txt` installed runs **118 tests** (10 report audit tests + 108 code tests) with **0 failures, 0 errors, 0 skips**. Inside an **unpacked code Software ZIP** (`DPA4C_S5000_v9af_Code/`, unpacked with `unzip` or `external_attr` chmod so `.sh` stay executable), `python3 -B -m unittest discover -s tests -t .` and `make test` are **stdlib-only** (no `matplotlib` needed, because `tests/test_audit_numbers.py` is not in the code ZIP) and run **108 tests** directly with **0 failures, 0 errors, 0 skips**.
- Pure stdlib subset command above (without `test_audit_numbers`): runs **108 tests** with **0 failures, 0 errors, 0 skips** on any CPU with Python 3.10+, even with no `matplotlib` installed (and also works inside an unpacked code ZIP with the exact module names).
- `make audit` and `make safety`/`make check-image`: `make audit` runs `safety` plus `check-image` **only when `image/Dockerfile` exists** (`Makefile` uses `$(wildcard image/Dockerfile)`), then `audit_numbers.py`. Therefore `make audit` exits `0` both in a full git checkout (with `matplotlib>=3.7` installed) and in an unpacked report source ZIP (which has `data/`/`report/` but no `image/`, also with `matplotlib>=3.7` installed). Standalone `make safety` and `make check-image` work inside code ZIP (and `make check-image` runs only when `image/Dockerfile` is present; code ZIP ships `image/Dockerfile`).

### Test coverage and intentionally excluded tests

| Test file(s) | Real behavior verified (all 11 modules except `test_audit_numbers` are stdlib-only) |
|---|---|
| `tests/test_audit_numbers.py` (10 tests, unchanged; full git/report source only, needs `matplotlib>=3.7`) | Full number audit + public safety pass; temp-copy positive cases; CSV value, `.tex` literal, internal path, CJK tamper negatives; hashed-token rules; GitHub noreply email allowed; `metadata/README.md` 4 text blocks byte-equal `zenodo-metadata.json` fields |
| `tests/test_v9j_x7_splitk.py` | Wrapper copies/checks/imports `x7_splitk`; derived import ordering after F6/B1; derived checkpoint symlink-to-regular-file normalization before freeze (and broken-symlink fail-closed); `X7_SPLIT_S` non-integer refusal via wrapper validation block; X7 module patch ON/OFF and target-shape-only replacement inside graph capture using stub torch modules |
| `tests/test_v9l_x1_at.py` | Wrapper X1 wiring; task-conditioned defaults (A01/G06 on, A08 off) and `DPA_X1_AT` override semantics including empty string vs. invalid values; `numb_steps` 2000-step gate (40/1999 off, 2000/48000 on, explicit `1` overridden for short recipes, invalid JSON/`numb_steps` exit 2); conditional import block; `x1_at.py` `compile_fx`/`Scheduler` config re-application on stub Inductor modules |
| `tests/test_wrapper_and_switches.py` | Wrapper missing-base and wrong-SHA exit 2 on real `run_train_opt.sh`; precision (`exit 3`), `DPA_TRAIN_F6`, sync-elim/fixed-build (`exit 3`), `H1B_FAST_GUARD` switch block validation; derived loss-fusion and tiling env logic; `run_train.sh` usage/arg errors, pre-delegation redlines even with `DPA_OPT_DELEGATED=1`, and delegation routing against an isolated temp bundle echo script |
| `tests/test_h1b_inject_and_capacity.py` | Derived injection imports per task (A08 H1b vs A01/G06 B1), wrapper module copy/check lists, refusal of inherited A08 `H1B_CAP_PLAN=0`; `h1b_inject.py` header env gates (`H1B_ADAM`, `H1B_POOL`, `H1B_CAP_PLAN` A08-only, `H1B_P0/P1`, `DPA_DISP_RNG_KEEP`, `H1B_FAST_GUARD`); `b1_inject.py` header env refusals; `capacity_patch.py` plan loading, 128-granularity cap checks, `strict_capacity_for`, invalid/ambiguous/empty caps fail-closed, official SHA/anchor/mutation checks and patched `_build`/`Controller.step` behavior on synthetic toy sources written by the test |
| `tests/test_h1b_fast_guard.py` + `tests/stubs/` | `h1b_fast_guard.py` `install()` env gate and idempotence; unchanged-state pass on cold/warm caches with zero fallbacks; storage/pointer/offset/shape/stride/dtype/version/mode/thread/stream/generation/`p.grad` identity violations raising and revoking; structural anomalies and token replacement falling back to original guard/maps guard without raising or revoking |
| `tests/test_h1b_frameid_a08.py` | `h1b_frameid_a08.py` `FrameIdSampler` constructor validation refusals (mixed systems, modifier, `pair_margin`, batch size != 1, multi-set, missing hooks, empty systems), install/uninstall and inactive passthrough, `next_frame` happy path and frame naming, duplicate capture / missing marker / `pick_idx` mismatch / bad `idx` / `set_count` / set-name / population bounds fail-closed branches |
| `tests/test_compiler_and_loss_fusion.py` | `inductor_tiling.py` disabled/enabled config application and re-application at all three Inductor entry points; `loss_fusion.py` `_block` power-of-2 clamp, `_view` semantics, and `_prepare` happy path plus every fail-closed fallback reason string (`mae`, `loss_func`, `huber`, `relative_f`, `flags`, `terms`, `extra_terms`, `ragged`, `frame_mask`, `no_mask`, `labels`, `mask`, `dtype`, `shape`); `autotune_seed` `manifest.json` size/SHA-256 verification for all 615 files and `install()` gate/mocking behavior |
| `tests/test_public_safety_extended.py`, `tests/test_image_redlines.py`, `tests/test_build_code_package.py` | New public-safety redlines positive/negative cases and exact-SHA exemption enforcement; `image/Dockerfile` redline positive and 15+ negative Dockerfiles; code ZIP byte-identical determinism, `SHA256SUMS` (never lists itself; verified with external `sha256sum -c SHA256SUMS` from ZIP root), contents/permissions/forbidden-entry checks, and pure-stdlib `external_attr` chmod unpack running full `unittest discover` inside the unpacked code ZIP (nested inner run skips only this self-referential wrapper once; direct user run has 0 skips) |
| `tests/test_provenance_and_metadata.py` | Provenance SHA-256 table cross-checked against all 686 shipped files on disk and historical manifest hash; `LICENSE` Group A / Group B exact non-overlapping partition of every repo file including `LICENSE` and `README.zh.md`; EN/ZH README table/heading/bash-block/badge parity and links; report/software metadata schemas and links; `NOTICE.md` |

What is intentionally **not** included from the project's development test suite, and why:

- **Official-equivalence tests that needed vendored official sources (`tests/vendor/official/`)**: the original `test_h1b_fast_guard.py` 11-mutation equivalence runner imported official `capture_lease.py`, `execution_contract.py`, `frozen_maps.py`, and `map_plan.py` from `tests/vendor/official` to compare exception types, messages, and closed states side by side. Redistributing official delivery modules is prohibited, so this repository **never ships `tests/vendor/`**. Those equivalence runs belong inside the official competition container (which has `/opt/dpa4-delivery/f6/overlay.tar.gz` and official sources at `/dev/shm/f6`) — they are not claimed to run offline here. Our public `tests/test_h1b_fast_guard.py` tests `fast_guard` branches against **self-written minimal doubles** instead.
- **Native compose bitwise equivalence suites requiring `deepmd` + torch + official `InputPool`/`checked_frame`**: the original `test_h1b_nframe_compose.py` cases (`TestB4Regression`, `TestSyntheticStress`, `TestComposeFastParity`, `TestPrecomposeNf1`, `TestRealFrames`, and lane pool tests) depend on DeepMD's real `build_neighbor_graph` (`deepmd.dpmodel.utils.neighbor_graph`), torch tensor kernels, real `InputPool`/`checked_frame` overlay classes, and frozen reference module bytes. They are not stubbed with fake math because a stubbed tensor library cannot prove bitwise numeric equivalence — claiming so would be a fake test. Run them in the official S5000 image environment; pure control ABI and helper assertions that do not need real numeric kernels are covered indirectly through `capacity_patch`/`h1b_a01_ops` source/wiring checks and shell gates.
- **Tests importing third-party packages or retired `train_opt` code**: `test_fused_conventions.py` (hard imports `torch` and tests Triton kernel layout conventions on device), `test_fixed_build*.py`/`test_static_build.py`/`test_recipe.py` (test retired `train_opt` fixed-build/static-build paths explicitly rejected by v9af `run_train_opt.sh`), and `test_presubmit-gate`/`test_presubmit_gate.py` (internal submission gate scripts intentionally excluded from public release) are omitted. Nothing is skipped silently at runtime for `torch`/`numpy` absence: public tests avoid importing them at all.

Inference `predict.sh` argument handling and `train/` byte hashes are additionally checked by our provenance and packaging tests; `predict.sh`'s embedded inference loop itself imports `torch`, `deepmd.infer.DeepPot`, `ase`, and `numpy` and therefore runs only in the official inference environment.

## Building release packages

Two separate deterministic packaging scripts serve the two Zenodo records:

```bash
# 1. Code Software ZIP (code, self-contained tests, metadata, scripts, docs, provenance; no data/ or report/ LaTeX):
python3 -B scripts/build_code_package.py --out /tmp/dpa-code-release/DPA4C_S5000_v9af_Code.zip

# Unpack preserving Unix exec bits (unzip restores ZipInfo.external_attr modes), verify SHA256SUMS, and run self-contained tests:
unzip -q -o /tmp/dpa-code-release/DPA4C_S5000_v9af_Code.zip -d /tmp/dpa-code-release/extract
(cd /tmp/dpa-code-release/extract/DPA4C_S5000_v9af_Code && sha256sum -c SHA256SUMS && python3 -B -m unittest discover -s tests -t .)

# 2. Report record artifacts (report PDF copy + report LaTeX/figure/data source ZIP) into dist/ (gitignored):
python3 -B scripts/build_zenodo_package.py --out dist/report-zenodo
```

- `scripts/build_code_package.py` builds a deterministic ZIP (fixed mtime `2026-12-28`, sorted member order, explicit Unix permission bits, `ZIP_DEFLATED` level 9): two runs on identical inputs produce byte-identical SHA-256. All members live under `DPA4C_S5000_v9af_Code/`. It includes `train/` (without `run_train_base.sh`), `infer/` (`predict.sh`), `image/`, `tests/` (`.py` only, excluding `tests/test_audit_numbers.py`, no `.pyc`), `scripts/*.py`, `provenance/`, `metadata/` (Zenodo metadata JSONs and `metadata/README.md`), `README.md`, `README.zh.md`, `LICENSE*`, `NOTICE.md`, and `Makefile`, plus an in-archive `SHA256SUMS` manifest verified by the script after writing. `SHA256SUMS` sits in `DPA4C_S5000_v9af_Code/` and lists every other member with paths relative to that directory (never itself), so `cd DPA4C_S5000_v9af_Code && sha256sum -c SHA256SUMS` works directly. It refuses to build if any candidate file fails `check_public_safety` rules, and still requires `tests/test_audit_numbers.py` to exist in the source repository input before building. It excludes `.git*`, `data/`, `report/` LaTeX sources, `report.pdf`, `number_audit.md`, `application/`, and `tools/`. Inside a standalone unpacked code ZIP, `make test` (or `python3 -B -m unittest discover -s tests -t .`), `make safety`, and `make check-image` all work; `make audit` (and `scripts/audit_numbers.py`) requires report `data/` and works in a full git checkout or the report source archive.
- `scripts/build_zenodo_package.py` keeps its original responsibility for the **report record**: it writes `Zhang_DPA4C_S5000_PyTorch_Report.pdf` (copy of root `report.pdf`) and `DPA4C_S5000_PyTorch_Source.zip` under one top directory `DPA4C_S5000_PyTorch_Source/` containing report LaTeX/bib, TikZ diagram, figures + plotting scripts, `data/` CSVs + provenance, `metadata/`, report scripts, `tests/__init__.py` + `tests/test_audit_numbers.py` (so tests inside the report source archive still run self-consistently without `train/`), `number_audit.md`, `Makefile`, `requirements.txt`, `README*`, and licenses.
- `Makefile` targets: `make test` (full checkout: 118 unit tests needing `matplotlib>=3.7`; code ZIP: 108 stdlib-only packaged tests), `make safety` (public safety), `make check-image` (Dockerfile redlines), `make audit` (safety + image check if `image/Dockerfile` present + 967 number checks; needs `matplotlib>=3.7` and `data/`), `make package-code` (writes `dist/DPA4C_S5000_v9af_Code.zip`), `make package-report` (writes `dist/report-zenodo/`). Full report targets `make figures`, `make report` (needs TeX Live with `latexmk`, `biber`, `lmodern`, `biblatex`, `siunitx`, `tikz`, `booktabs`, `tabularx`), and `make clean` also remain.

## Links, DOIs, and citation

| Resource | Identifier / URL |
|---|---|
| Public GitHub repository | `https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization` |
| Code Software concept DOI (Zenodo Software record, all versions) | `10.5281/zenodo.25712439` (`https://doi.org/10.5281/zenodo.25712439`) |
| Code Software version DOI (reserved draft version DOI, active on publication) | `10.5281/zenodo.25712440` (`https://doi.org/10.5281/zenodo.25712440`) |
| Report version DOI (pinned report release `25711200`) | `10.5281/zenodo.25711200` (`https://doi.org/10.5281/zenodo.25711200`) |
| Report concept DOI (Zenodo report record, all versions) | `10.5281/zenodo.25711199` (`https://doi.org/10.5281/zenodo.25711199`) |
| Compiled report PDF in this repository | [`report.pdf`](report.pdf) |
| LaTeX report source in this repository | [`report/main.tex`](report/main.tex) (sections in `report/sections/`) |
| External upstream comparison repository (referenced, not vendored) | `https://github.com/lhhhappy/dpa4c-mtt-s5000` at commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0` (MIT) |
| Provenance and per-file SHA-256 ledger | [`provenance/PROVENANCE.md`](provenance/PROVENANCE.md) |

Suggested citation:

- Code (software): Zhang, Yixiang. *DPA4C on MTT S5000 PyTorch Optimization: v9af Implementation Code (Attempt 173827)* (version `v9af`, 2026-12-28). Zenodo. Concept DOI `10.5281/zenodo.25712439`; version DOI `10.5281/zenodo.25712440` (once published). GitHub: `https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization`.
- Technical report: Zhang, Yixiang. *Optimizing DPA4C on MTT S5000 within PyTorch/torch_musa: Measured Levers, Host-Device Decomposition, and the Operator-Graph Ceiling* (2026). Zenodo report DOI `10.5281/zenodo.25711200` (concept DOI `10.5281/zenodo.25711199`).

## Code, report, and data availability

Three distribution channels carry complementary slices of the same work, and they link to one another by DOI and URL:

| Channel | Contents |
|---|---|
| GitHub repository (`MorningStar0709/dpa4c-s5000-pytorch-optimization`) | Complete source tree: v9af implementation code (`train/`, `infer/predict.sh`, `image/`), tests and scripts, provenance and license notices, plus `report.pdf`, `report/` LaTeX, `figures/`, `diagrams/`, `data/` (28 CSVs + `provenance.md`), and `number_audit.md` |
| Zenodo code Software record (concept `10.5281/zenodo.25712439`; version `10.5281/zenodo.25712440` on publication) | Two uploaded files: the code Software ZIP built by `scripts/build_code_package.py` (code + self-contained tests + `metadata/` + scripts + docs + provenance + `SHA256SUMS`; no `data/`, `report/` LaTeX, or `test_audit_numbers.py`, so full discovery inside it runs green standalone) **and** the compiled report PDF as an independent second file |
| Zenodo report record (version `10.5281/zenodo.25711200`; concept `10.5281/zenodo.25711199`) | Two uploaded files: `Zhang_DPA4C_S5000_PyTorch_Report.pdf` and the report source archive `DPA4C_S5000_PyTorch_Source.zip` built by `scripts/build_zenodo_package.py` (LaTeX/TikZ, figures and plotting scripts, 28 curated CSVs, `number_audit.md`, report scripts and report tests, licenses) |

Report archive notes preserved from the original companion release:

- `report.pdf` and `figures/*.pdf` are committed on purpose so readers and `scripts/audit_numbers.py` can inspect the exact compiled artifacts without running LaTeX first. Figure scripts set no LaTeX `width=` scaling: each PDF MediaBox is already `6.3` inches wide, and the number audit verifies MediaBox dimensions directly.
- Two levels of reproducibility are separated strictly. **Offline redraw and numerical reconciliation** run on any CPU machine without a GPU or network: `figures/scripts/make_all_figures.py` (needs `matplotlib>=3.7` from `requirements.txt`, installable via `python3 -m pip install -r requirements.txt`) reads only `data/` and redraws all three figures with no embedded measurement arrays; `scripts/audit_numbers.py` performs the 967 checks described above (also requires `matplotlib>=3.7` because it imports the figure scripts). **GPU measurement re-execution** requires an official MTT S5000 environment under the official protocol (training window `(6000, 12000]`, paired AB/BA rounds, pre-registered four-layer inference gates, and official calibration constants); CPU scripts here cannot re-measure GPU numbers.
- Evidence tiers in `data/` are labeled per row in `data/provenance.md` and never conflated: **primary** values come from retained run JSON or retained primary experiment/archived reports; **secondary compilation** values (`Sec.` in tables and `*` in Fig. 2) are as archived in the project tuning handbook where original per-run worktree directories were later cleaned up. Implied step times (starter constant divided by official ratio) are labeled as ratio-derived estimates, not measured wall times.
- Official materials referenced but not redistributed here: official `run_train_base.sh`, official `asset/starter/md.sh`, official F6 overlay modules in `/opt/dpa4-delivery/f6/overlay.tar.gz` inside the official baseline image, official competition task specification / timing configuration / final report PDF and JPG files (referenced by title and SHA-256 in `report/references.bib` and `data/source_hashes.csv`), model weights (`pretrained-dev.pt`), `application/` trained checkpoints and trajectories, and third-party `.mu` kernel sources.

## Licensing

Canonical rule (authoritative for this repository and the code Software ZIP; see `LICENSE` and `NOTICE.md`): Python scripts, shell scripts, the Makefile, ignore files, requirements files, Dockerfile build script, and machine-generated training configuration/plan payloads (recipes, bucket plans, plan observations, `.best_config` tuning caches, and `f6-plans` `.npz` arrays) are under the **MIT License**; report text, LaTeX/TikZ sources, figures, curated report data, and documentation/metadata prose are under **CC BY 4.0**. Every file — including `LICENSE`, `LICENSE-MIT`, `LICENSE-CC-BY-4.0`, and `README.zh.md` — belongs to exactly one group in `LICENSE`, verified by `tests/test_provenance_and_metadata.py`. Official starter template portions in `train/run_train.sh` and `infer/predict.sh` and official overlay original portions in `train/f6/population_samples.py` and `train/f6/preload_graphs.py` remain subject to the competition organizers' / respective rights holders' rights (see `NOTICE.md`); the other 14 `train/f6/*.py` modules and `run_train_opt.sh` are self-authored.

| License | Files covered | Full text |
|---|---|---|
| **MIT License** (Group A) | Python scripts (`scripts/`, `figures/scripts/`, `tests/` including `tests/stubs/`), shell scripts (`train/run_train.sh`, `train/opt/run_train_opt.sh`, `infer/predict.sh`), `Makefile`, `.gitignore`, `.dockerignore`, `requirements.txt`, `image/Dockerfile`, and all `train/recipes/` and `train/f6/` code and machine-generated configuration/plan files (`.json`, `.npz`, `.best_config`, `manifest.json`) | [`LICENSE-MIT`](LICENSE-MIT) |
| **CC BY 4.0** (Group B) | `README.md`, `README.zh.md`, `NOTICE.md`, `LICENSE` (dual-license declaration itself), `image/README.md`, `provenance/` records, `metadata/`, `report/` LaTeX and bibliography, `report.pdf`, `diagrams/`, six `figures/*.pdf` and `figures/*.png` figure files, `data/` CSVs and `data/provenance.md`, `number_audit.md`, and `LICENSE-CC-BY-4.0` | [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) |

## Acknowledgments

The author gratefully acknowledges sustained technical collaboration with Mia, an AI software engineering agent based on Kimi models (Moonshot AI) and operating in the OpenCode/OpenChamber environment, in both the underlying engineering investigation and the preparation of this report and code release. Mia's contributions included performance bottleneck diagnosis, code and measurement auditing, data extraction and numerical reconciliation, figure pipeline construction, and LaTeX drafting. The human author reviewed and verified all measurements, claims, and interpretations, and takes full responsibility for the content and conclusions of this work. We also acknowledge the DPA competition organizers for the official starter scripts, baseline image, and F6 delivery overlay on which the runtime stack builds, and the upstream author of `lhhhappy/dpa4c-mtt-s5000` for publishing their engine openly after the contest.
