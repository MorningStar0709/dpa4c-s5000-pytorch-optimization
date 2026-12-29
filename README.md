# DPA4C on MTT S5000 within PyTorch/torch_musa: v9af Code and Report

[![Code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25712439-blue)](https://doi.org/10.5281/zenodo.25712439) [![Report DOI](https://img.shields.io/badge/report%20DOI-10.5281%2Fzenodo.25711200-blue)](https://doi.org/10.5281/zenodo.25711200) [![CI](https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization/actions/workflows/ci.yml)

English | [Chinese (Simplified)](README.zh.md)  
License: code and build payloads under MIT, report/data/docs under CC BY 4.0; see [LICENSE](LICENSE), [LICENSE-MIT](LICENSE-MIT), [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0), and [NOTICE.md](NOTICE.md).

## What this is

A **case study and official submission implementation** (attempt `173827`, v9af) of DPA4C Nano on Moore Threads MTT S5000 within the standard PyTorch 2.9 / `torch_musa` training stack. It is **not** a general model-training acceleration library: optimization stays at the framework/operator layer (no hand-written `.mu` device kernels, no engine rewrite), built on the official locked baseline image `t4-r4-20261208` and its bundled official F6 whole-machine graph-training overlay.

Official A-board result: `S_train = 8.4757`, `S_infer = 0.9964` (near parity; inference stays on the official path), `S_total = 2.9060`, application score `95.2102`, total rank `95/142`. The report explains mechanisms, full ablation, negative results, and the operator–graph engineering soft ceiling; this README is a short entry point.

## Baseline and protocol in brief

- **Baseline:** official locked baseline image `registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208` (with official F6 overlay `/opt/dpa4-delivery/f6/overlay.tar.gz`, SHA-256 `8ecbaf9b…`); Run2/Run3 use the official read-only baseline script, not `run_train.sh`.
- **Same recipe both sides:** Run2/Run3 run the contestant's submitted recipe on the baseline image, so official `S_train = 8.4757` measures the **combined effect of the training stack and recipe** versus the baseline image running that same recipe. Single-lever isolation is in the ablation rows below, [report.pdf](report.pdf) §4, and `data/lever_effects.csv`.
- **Pairing/window:** Run1/Run4 candidate, Run2/Run3 baseline; bidirectional AB/BA pairs; standard recipes use 6000 warmup steps and the `(6000, 12000]` wall-clock window. Compilation and graph capture count toward the hard time gates but not the timed window.
- **Precision:** same unmodified-structure DPA4C Nano model (6 Å cutoff, 118-element type map), full-parameter forward/backward, TF32 off and double-cast off; official timing and precision gates apply (RMSE is the official error metric, and Run1 runs all N steps for hidden-set model testing), while `ratio <= 1.01` is the project's internal fidelity band.
- **Constants vs variance:** starter calibration constants are 43.709 / 39.215 / 40.24 ms (A01/A08/G06; `data/official_scores.csv`), while measured baseline anchors differ (A08 `-10.59%`, G06 `-8.07%`; `data/baseline_anchor_drift.csv`). Details and round variance are in [report.pdf](report.pdf) §2–§3.

## Representative ablation (primary rows)

| row_id | Comparison (baseline → opt) | Task / batch / statistic | base_ms | opt_ms | Speedup | 3-seed SD | Gate / adoption |
|---|---|---|---|---|---|---|---|
| `L1X7_G06_stack_vs_f6` | F6-only → pool + X7 S=32 | G06 / b4 / window mean of 60 blocks | 24.5728 | 6.6550 | 3.692 | 0.0220 | PASS; yes (combined stack) |
| `X7_A01_over_pool_b1` | pool without X7 → pool + X7 S=32 | A01 / b1 / window mean of 60 blocks | 8.7911 | 6.4206 | 1.369 | 0.0029 | PASS; yes |
| `L6_A01_r1` | v9z base (X1 ON) → + loss fusion | A01 / prod / window mean (6 x 1000-step blocks) | 4.8450 | 4.6033 | 1.052 | — | PASS; yes |
| `L6_A08` | v9z base → + loss fusion | A08 / b1 / window mean (6 x 1000-step blocks) | 3.7733 | 3.5350 | 1.067 | — | PASS; yes |
| `L6_G06` | v9z base (r1 Pod A) → + loss fusion | G06 / b4 / window mean (6 x 1000-step blocks) | 6.2150 | 5.8983 | 1.054 | — | PASS; yes |
| `L7_inc_A08` | + loss → + both loss and tiling | A08 / b1 / window mean (6 x 1000-step blocks) | 3.5350 | 3.5083 | 1.008 | — | FAIL (<1.03 increment); no (A08 tiling OFF) |

Rows use different baselines, batches, and statistics and **cannot be multiplied** to derive official `S_train`. `base_ms`/`opt_ms` are rounded to 4 decimals, `Speedup` to 3 decimals, and 3-seed SD is the sample SD (`n-1`) of `per_seed_1..3` (`—` when unmeasured). Full matrix (including `secondary_compilation` rows, launch counts, and cold-compile data) is in `data/lever_effects.csv`, `data/payload_matrix.csv`, and [report.pdf](report.pdf) §4.

## Quickstart

### With an official S5000 environment

1. Confirm the official `t4-r4-20261208` image and bundled F6 overlay: `sha256sum /opt/dpa4-delivery/f6/overlay.tar.gz` (expected `8ecbaf9b5be9a1ff0f1b02c68a51f5e0ec5c90849b21b532129c7d55195842ca`).
2. Place the official pristine `run_train_base.sh` (SHA-256 `0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c`) via `export DPA_TRAIN_BASE_SCRIPT=/path/to/run_train_base.sh` or by copying it to `train/opt/run_train_base.sh` (gitignored; not redistributed here).
3. Place the official starter `md.sh` at `infer/md.sh` (SHA-256 `caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219`; not redistributed).
4. Run training from the bundle root, with output outside this git tree:

```bash
bash train/run_train.sh --task A01 --recipe train/recipes/A01.json --data /path/to/A01 --output /tmp/dpa-out/A01
```

Common switches: `DPA_TRAIN_F6`, `DPA_TRAIN_BASE_SCRIPT`, `DPA_X1_AT`, `X7_SPLIT_S`, `DPA_LOSS_FUSION`, `DPA_INDUCTOR_TILING`, `H1B_FAST_GUARD`, `DPA_AUTOTUNE_SEED`, `DPA_B1_POOL` (exit code 2 for invalid values, 3 for precision redlines). Full switch semantics and fail-closed rules live in `train/opt/run_train_opt.sh`, `train/run_train.sh`, and [report.pdf](report.pdf) §2.

### On any machine (CPU offline checks)

```bash
# Pure-stdlib Tier B gate (no matplotlib/torch; CI runs this first):
python3 -B -m unittest tests.test_v9j_x7_splitk tests.test_v9l_x1_at tests.test_wrapper_and_switches tests.test_h1b_inject_and_capacity tests.test_h1b_fast_guard tests.test_h1b_frameid_a08 tests.test_compiler_and_loss_fusion tests.test_public_safety_extended tests.test_image_redlines tests.test_build_code_package tests.test_provenance_and_metadata
python3 -B scripts/check_public_safety.py
python3 -B scripts/check_image_redlines.py image/Dockerfile

# Full verification (needs matplotlib>=3.7 from requirements.txt):
python3 -m pip install -r requirements.txt
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t .
python3 -B scripts/audit_numbers.py
```

Test counts (verified): Tier B runs **124 tests** with 0 failures, 0 errors, and 1 skip when torch/CUDA/triton is absent (the GPU example test); full checkout discovery runs **134 tests** (10 audit + 124 code), 1 skip without the GPU stack and 0 skips with it. Unpacked code ZIP runs **124 stdlib-only tests** (no `test_audit_numbers.py`). `scripts/audit_numbers.py` runs 967 checks and needs `data/` + `matplotlib>=3.7`. GitHub Actions CI (`.github/workflows/ci.yml`) runs the stdlib gate, then installs `requirements.txt` + CPU torch, full tests, number audit, and the CPU reference example.

## Minimal runnable example

[`examples/loss_fusion_minimal.py`](examples/loss_fusion_minimal.py) loads the real `train/f6/loss_fusion.py` kernels read-only via `importlib` and compares the fused Triton FP64 loss (`loss`, `dL/dE`, `dL/dF`) against a pure-PyTorch FP64 eager reference, checking `STATS['fused']`/`STATS['fallback']` increments and two fail-closed fallback configurations:

```bash
python3 -B examples/loss_fusion_minimal.py                 # GPU fusion test; exits 2 without torch+CUDA+triton
python3 -B examples/loss_fusion_minimal.py --cpu-reference # CPU reference-only self-check; no triton import
```

On an NVIDIA CUDA GPU (verified locally on RTX 5090 Laptop, torch 2.14.1+cu130, triton 3.8.0) this verifies **numerical equivalence only**; S5000 performance numbers come from the technical report. `--cpu-reference` works with CPU torch alone and states explicitly that the Triton kernel was not executed.

## Repository map

| Path | Contents |
|---|---|
| `train/` | v9af training payload: `run_train.sh`, `opt/run_train_opt.sh` F6 wrapper (29-module presence check), `f6/` injection/operator modules, recipes, bucket plans, plan arrays, AutotuneCache seeds. Official `run_train_base.sh` is not shipped. |
| `infer/` | `predict.sh` streaming entry (official `md.sh` not shipped; byte-identical to official starter). |
| `examples/` | `loss_fusion_minimal.py` runnable fused-kernel example. |
| `image/` | `Dockerfile` COPY-only fallback layer and `image/README.md`. |
| `scripts/` | `audit_numbers.py`, `check_public_safety.py`, `check_image_redlines.py`, `build_code_package.py`, `build_zenodo_package.py`. |
| `tests/` | Standard-library `unittest` suites and self-written stubs; CI workflow at `.github/workflows/ci.yml`. |
| `data/` | 28 curated CSVs (official scores, lever effects, payload matrix, baseline drift, etc.) + `data/provenance.md`. |
| `report/`, `report.pdf` | LaTeX sources (`report/sections/01`–`10`) and compiled technical report: protocol §2, results §3, levers §4, host–device §5, negative results §6, hardware §7, upstream comparison §8. |
| `provenance/`, `metadata/` | SHA-256 ledgers and Zenodo metadata JSONs. |
| `LICENSE*`, `NOTICE.md`, `Makefile`, `requirements.txt` | Dual-license declaration and texts, notices, test/audit/package targets, `matplotlib>=3.7` offline dependency. |

## Links and identifiers

| Resource | Identifier / URL |
|---|---|
| Public GitHub repository | `https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization` |
| Code Software concept DOI | `10.5281/zenodo.25712439` (`https://doi.org/10.5281/zenodo.25712439`) |
| Code Software current version DOI (`v9af`) | `10.5281/zenodo.25740647` (`https://doi.org/10.5281/zenodo.25740647`) |
| Report version DOI | `10.5281/zenodo.25711200` (`https://doi.org/10.5281/zenodo.25711200`) |
| Report concept DOI | `10.5281/zenodo.25711199` (`https://doi.org/10.5281/zenodo.25711199`) |
| Compiled report in this repo | [`report.pdf`](report.pdf) |
| Upstream comparison repo (not vendored) | `https://github.com/lhhhappy/dpa4c-mtt-s5000` at `541300ba2c5e0a70440645a3cd112e92dfea7ee0` (MIT) |

Suggested citation: *DPA4C on MTT S5000 PyTorch Optimization: v9af Implementation Code (Attempt 173827)* (v9af, 2026-12-28), Zenodo, version DOI `10.5281/zenodo.25740647`; report *Optimizing DPA4C on MTT S5000 within PyTorch/torch_musa: Measured Levers, Host-Device Decomposition, and the Operator-Graph Ceiling* (2026), report DOI `10.5281/zenodo.25711200`.
