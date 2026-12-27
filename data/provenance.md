# Data Provenance, Fields, and Statistical Calibers

This document describes every curated file in `data/` for the technical report *Optimizing DPA4C on MTT S5000 within PyTorch/torch_musa: Measured Levers, Host-Device Decomposition, and the Operator-Graph Ceiling* (author: Yixiang Zhang). All files are UTF-8 CSV with headers and contain no personal names or internal machine paths. Sources are public official documents, public leaderboard API responses, a public MIT-licensed GitHub repository, and our own measurement reports and machine-readable JSON logs from the DPA4C Nano MTT S5000 competition investigation.

## Evidence tiers

- `primary` / `primary_run_json` / `primary_archived_report`: values verified directly against retained machine-readable run JSON (for example per-run `c1_shim.json` or payload-matrix `analysis.json`) or retained primary experiment/archived research reports that still contain the full result tables.
- `secondary` / `secondary_compilation` / `SEC`: values as archived in the tuning handbook (secondary compilation). For these entries, the original per-run worktree run directories were cleaned up after the competition; the compiled summary tables in the project tuning handbook (and, for L5 retrospective context, the retained retrospective analysis report) are the surviving record. Secondary rows are marked in the report tables, figure labels, and CSV `evidence_tier` columns and are never presented as primary raw JSON.

Kinds of quantities:
- `official_receipt`: fields reported by the official scoring service or official public leaderboard API snapshot (`dataset_split=A`, all `eligible=true`). Acceleration ratios are dimensionless; application scores are on a 0--100 scale.
- `measured_window_mean_ms` / `window mean`: arithmetic mean of block wall times over `(6000, 12000]` (60 blocks of 100 steps at `disp_freq=100`, or 6 blocks of 1,000 steps at `disp_freq=1000`, which have identical 6,000-step means). Units: ms per training step.
- `window p50` / `steady p50`: median over step times (aligned steps 6000--12000 for the L1 p50 row; steady steps `> 200` for phase p50 probes). Distinct from window means and never mixed within a comparison.
- `implied_from_official_ratio` / implied step time: computed as baseline divided by speedup ratio. Not a direct stopwatch measurement; inherits starter calibration constants and four-decimal ratio rounding.
- `direct_measurement`: measured microbenchmark throughput/latency or measured kernel time. Note that operator effective bandwidth also uses a byte-count traffic model; byte conventions are stated per row.
- `model_derived_estimate`: effective bandwidth estimated from a modeled byte volume divided by measured segment time (specifically the B6 edge-front segment model over 11 launches and 2.4755 ms measured segment GPU time). Plotted with an open marker in Fig. 3.
- `semantic_speedup`: bookkeeping convention `1.0` assigned to cells where capture failed or fell back to the vendor engine for all fallback steps (fallback steps execute vendor code, so semantic speed is vendor speed; `1.0` is not a measured equality).

Uncertainty and error types:
- Where `SD` is stated, it is sample standard deviation across seeds with `n-1` denominator (`n=3` seeds 42, 43, 44), computed on per-seed window means of 60 block means.
- Bracketed intervals `[low, high]` in Fig. 2 and `per_seed_1..3` columns are the **min--max range of per-seed ratios across `n=3` seeds** (ratio of seed means is the plotted point; the interval is NOT SD, SEM, or 95% CI).
- Cross-seed range percentage is `(max - min) / mean * 100` across `n=3` seeds. Coefficient of variation (CV) is `sample SD / mean`. Interleaved `c1-shim` AB medians are medians over `n=250` measured steps per arm inside 50-step alternating blocks.
- Speedup direction is always baseline step time divided by candidate step time (larger is faster). For precision microbenchmarks, `time ratio` is candidate time divided by FP32 time (smaller is better); both are explicitly labeled so time ratios 0.90--1.16 are not misread as speedups.
- `ratio_e` and `ratio_f` are energy and force RMSE ratios for fidelity (near 1 means preserved accuracy; project band <= 1.01), never speed ratios.

## Official sources and measurement windows

1. Official task specification (`instruction.md`, task package r3 version 1, in Chinese; cited in `report/references.bib` as translated title): training `(6000,12000]` windows, short-recipe formula `W = max(400, floor(0.6N/300)*100)` and `N_warmup = N - 3W`, Run1--Run4 definitions, four-layer inference gates, application gates A01>=93 / A08>=86 / G06>=98 on unrounded scores, and `S_total = sqrt(S_train * S_infer)`.
2. Official public developer package RC5.3 (`timing-config.json` for training and inference): starter calibration constants 43.709 / 39.215 / 40.240 ms/step; training hard time gates 3,655.54 / 5,807.76 / 1,583.79 s; inference `ready_timeout_s=600`, calibrated baseline controller seconds, measure steps, and 1.5x time gates.
3. Official final competition report released 2026-12-24 (in Chinese; translated title in `references.bib`): 50-card hidden B-board revised results, 19 compliant competitors after cancelling 2 accounts for cross-account submission reuse (organizer report does not name them; we do not infer names), bracketed baselines `sqrt(T_pre*T_post)` over 48--50 valid cards, pre/post drift limits and CV values. The official PDF and its Chinese JPG images are NOT redistributed; full SHA-256 digests are in `source_hashes.csv`.
4. Public leaderboard API snapshot (2026-12-23 pull, 142 eligible entries, split A): best submission per account on A-board; our entry is submission `173827` (attempt `173827`), A-board rank 95/142 and application rank 40/142.
5. Public upstream repository `https://github.com/lhhhappy/dpa4c-mtt-s5000` at commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0` (MIT license): cited and paraphrased in Section 8 only; no `.mu` source code or third-party snapshot files are redistributed in this archive.

## Per-file dictionary

### `b_board_final.csv`

- **Fields and statistics:** Official revised 19-entry 50-card hidden B-board table (2026-12-24 report): `final_rank` (1--19), `submission_id`, `restricted_fix` (1 for the two committee-approved whitelist plaintext repairs, else 0), `s_total`, `s_train`, `s_infer` (2-decimal official rounded values), `cv_pct` (1.77--2.34 for ranks 1--18; blank for rank 19 where not reported), `a_board_rank`, `a_board_total`. No competitor names included.
- **Source:** Official final competition report dated 2026-12-24.

### `babelstream_kernels.csv`

- **Fields and statistics:** BabelStream five kernels (Copy, Mul, Add, Triad, Dot) in double and float with raw reported MB/s (`double_MBps`, `float_MBps`) and converted decimal GB/s (`/1000`). Primary R5 report Section 1.1.
- **Source:** `docs/reports/research-exp-r5-ceiling-2026-12-21.md` Section 1.1.

### `baseline_anchor_drift.csv`

- **Fields and statistics:** Field paired baseline comparisons against starter calibration constants: A08 (2 field nodes ratios 8.2703/8.3908, mean of ratios 8.3305 vs shadow 9.0011 using 39.215 ms constant vs field baseline 35.0633 ms, -10.59%; ratio difference -7.45%) and G06 (3 field node ratios 5.6636/5.6185/5.6271, mean 5.6364 vs shadow 6.1435, field baseline 36.9933 vs 40.240, -8.07%; difference -8.25%). Field ratio mean averages per-node ratios, distinct from ratio of mean times. Primary.
- **Source:** `runs/speed/paired-variance-20261218-completion/report.md` and `runs/speed/paired-variance-g06-20261218-r2/report.md`.

### `beyond_boundary_compare.csv`

- **Fields and statistics:** Implied step times computed from official A-board ratios of submission `174467` (upstream A-board rank 1) and `173827` (our v9af): `baseline_ms` (starter training constants or official calibrated inference baseline ms/step), `upstream_speedup`, `upstream_implied_ms` (= baseline/speedup), `v9af_speedup`, `v9af_implied_ms`, `ratio_v9af_implied_to_upstream`, plus `v9af_gpu_model_window_ms` and `gpu_model_to_upstream_implied_ratio` where clean uninstrumented `c1-infer-eval` `gpu_model` exists (A01-S, A08-S, A08-L). `evidence_kind` = `implied_from_official_ratio`. Derived implied values, not direct timings.
- **Source:** Computed from public leaderboard snapshot ratios, official `inference/timing-config.json` baselines, and `inference_phase_anchors.csv` `gpu_model` values.

### `fp16x6_summary.csv`

- **Fields and statistics:** R2 Phase-0 weighted GEMM microbenchmark summary over 17 calls per step across 48 unique shapes (TF32/AMP/double-cast off, 200 event trials): per-case median ms sums (`fp32_ms`, `fp16_ms`, `fp16x6_full_ms`, etc.) and exact median ratios from `analysis.json` (`fp16_time_over_fp32_time`, derived speedup `fp32_ms/fp16_ms`, `fp16x6_over_fp32_time_ratio`, `six_fp16_over_fp32_time_ratio`). All four fail the <= 0.8 time-ratio gate. Primary JSON (`evidence-local/analysis.json`) and report Section 3.1.
- **Source:** Experiment `fp16x6-probe-20261219` (`analysis.json` and `report.md`).

### `guard_and_adam_ab.csv`

- **Fields and statistics:** Host phase, GPU step, and wall comparisons for L3 guard variants and guard/Adam experiments. The adopted variant in the final submission is A08-only `h1b_fast_guard` (the `fast_guard_a08` row, wall 4.4417 to 3.9375 ms, verdict notes ADOPTED), while `slim_guard_v9d` is an early pre-stamp dictionary-slimming variant that did NOT enter the final submission (marked NOT in final submission in its `verdict` column): `wall_base_ms`, `wall_opt_ms` (steady total p50 repeated for L3; window block means for others), `wall_gain_ratio`, host/replay/GPU fields, pre-registered `gate` and `verdict`. L3 is `secondary_compilation` (pre-stamp fields, not rerun afterwards). Primary rows: A01 fast guard (`a01-gpuprobe-fastguard-20261218`), G06 fast guard (`g06-fastguard-ab-20261218` and `g06-a08-gpuprobe-fastguard-20261218`; phase host total pair 4.4530->3.6371 ms and wall 6.6292->6.6833 ms), A08 fast guard (`a08-a2-close-20261218` and GPU-event companion report), A08 fused Adam ABBA (`x3-a08-adam-abba`).
- **Source:** Primary `runs/speed/` reports listed per row in `source_label`, plus tuning handbook L3 (secondary).

Additional L3 protocol details preserved here for completeness (matching `report.md` and submission README archives):
- `slim_guard_v9d` design was a 2,000-step same-Pod A/B run (host and GPU phase statistics are p50 over steps > 200; its `wall_base_ms`/`wall_opt_ms` columns record the steady total p50 values, whereas the fast-guard and Adam rows report 12-block window mean wall ms over the same 2,000-step runs). Its pre-registered discard/report gate was `<1.10` discard vs. `>=1.10` report (passing three-window median ratio 1.1239). The adopted A08 `fast_guard_a08` gate was a wall-time drop >= 0.3 ms (measured -0.5042 ms drop from 4.4417 to 3.9375 ms).
- Buffer `_version` is checked on every step. Parameter versions are refreshed after optimizer steps across ALL bucket leases (`refresh_expected_versions()`) because buckets share native parameter objects; during bring-up, refreshing only the active lease caused cross-bucket step-2 guard rejection.
- On the four 2,000-step A08 fast-guard probe arms (base A1/A2, fast B1/B2), the pre-registered base-spread form gate compared B-minus-A differences against base spread between A2 and A1 (E spread `1.0e-8`, F spread `6.0e-8`): E fast-minus-base mean difference was `-1.25e-7` (12.5x the E base spread, exceeding base spread), and F mean difference `+6.0e-8` lay on the base-spread boundary while per-arm pairings also exceeded base spread (B2-A1 F `+8.0e-8`, B2-A2 F `+1.4e-7`). The original formal spread-gate records (E fail / F boundary) were retained unchanged and not rewritten; adoption of A08 `h1b_fast_guard` was ruled PASS under the project's `ratio <= 1.01` fidelity standard.

### `hardware_anchors.csv`

- **Fields and statistics:** Hardware and operator bandwidth anchors for Fig. 3 (`plot_fig3=1`) and text reference rows (`plot_fig3=0`): `panel` (`compute`, `bandwidth`, `reference`), `value` in stated `unit` (`TFLOPS`, `GB/s` decimal 1e9 B, `ms`, or `us`), `measurement_kind` (`direct_measurement` or `model_derived_estimate`), associated `ms_value`, protocol `detail`, and `bar_label`. Square GEMM values are 15 warmup + 20 event-trial medians with TF32/AMP/double-cast off; `add(1024)` and `add(4M)` are n=200 per-call event samples; edge memory and gather rows are R6 medians with warmups (byte model 3*E*F*4 stated for 858.0 GB/s).
- **Source:** Primary archived reports `research-exp-r5-ceiling-2026-12-21.md` (R5) and `research-exp-r6-dpafloor-2026-12-21.md` (R6), and B6 `target-selection.md` (`_affine_0` and edge-front rows).

### `host_device_capture.csv`

- **Fields and statistics:** 10 within-run `parity.profile_100` records extracted directly from `c1_shim.json` files of experiment `c1-shim`: `pair_id`, `case`, `capacity_variant` (`exact_capacity`, `wide_capacity`, or `perstep_ablation_artifact`), `ecap`, `et_max_raw`, `prof_steps_per_arm` (100), `ab_n_per_arm` (250), `ab_fallback_steps`, eager A and replay B host `model_run` and GPU `gpu_model` ms (`a_model_run_ms`, `b_model_run_ms`, `a_gpu_model_ms`, `b_gpu_model_ms`), plus `graph_build`, `output`, and `total` host fields, `host_run_speedup_a_over_b`, `gpu_window_ratio_b_over_a`, interleaved AB medians `ab_eval_copy_a_ms`/`ab_eval_copy_b_ms` and `ab_speedup_eval_copy`. All are `primary_run_json`. The `perstep_ablation_artifact` row is a step-alternation harness artifact retained for transparency and excluded from Fig. 1. Fig. 1 plots the other 9 rows.
- **Source:** Experiment `c1-shim` (`runs/speed/c1-shim/` in internal archive), per-run `c1_shim.json` JSON fields `parity.profile_100` and `ab.summary`.

### `inference_baselines.csv`

- **Fields and statistics:** Nine inference calibration baselines: `case`, `natoms`, `warmup_steps` (2000), `measure_steps`, `baseline_controller_s`, `baseline_ms_per_step` (= `baseline_controller_s` / `measure_steps` * 1000), `time_gate_s` (= 1.5x baseline controller seconds).
- **Source:** Official `inference/timing-config.json` (RC5.3 package).

### `inference_capture_fallbacks.csv`

- **Fields and statistics:** Nine-cell interleaved block A/B summary for `c1-shim` from `verdict-inputs.json` (derived from run JSON): `case`, `capture_ok`, `ab_skipped`, `ab_fallback_steps`, `shim_replays`, `ecap`, `et_max_raw`, `ab_n_per_arm` (250 where measured), `ab_eval_copy_a_ms`, `ab_eval_copy_b_ms`, `ab_speedup_eval_copy` (unrounded JSON ratio where measured), `parity_bitwise_all`, `counted_in_6cell_gm`, `semantic_speedup` (measured ratio for the 6 viable cells, `1.0` semantic convention for G06-S/G06-M/G06-L). Six-cell unrounded GM = 1.051197 (1.0512), nine-cell semantic GM = 1.033847 (1.0338).
- **Source:** Experiment `c1-shim` (`verdict-inputs.json` and `c1_shim.json`, primary JSON).

### `inference_phase_anchors.csv`

- **Fields and statistics:** Three surviving clean 200-step profiles from experiment `c1-infer-eval` (`A01-S`, `A08-S`, `A08-L`): `md_step_ms` (`md_summary.json`), disjoint host `graph_build_ms`, `model_host_ms` (`model_run_ms`), `output_ms`, computed `callback_host_total_ms` and `other_residual_ms`, plus non-additive overlapping GPU event windows `gpu_model_event_ms` and `gpu_graph_event_ms`, and shares of step (percent). Never sum host and GPU columns.
- **Source:** Experiment `c1-infer-eval` (`c1_profile.json` `per_step_ms` and `md_summary.json` `ms_per_step`, primary JSON).

### `l8_sandwiches.csv`

- **Fields and statistics:** Three independent L8 OFF--ON--OFF sandwiches from archived primary report `research-exp-d-kernel-2026-12-21.md` Section 2: `off1_ms`, `on_ms`, `off2_ms`, computed `off_mean_ms` and `speedup_off_over_on` and `time_reduction_pct` (note percent time reduction differs from `(ratio-1)*100`), `off_drift_pct`, `cold_s` (cold tuning span), `run1_s` vs `run1_gate_s` (1583.79), `e_ratio`, `f_ratio`, `cd_calls_residual` (700), `residual_retuned_kernels` (175), `buckets` (4).
- **Source:** `docs/reports/research-exp-d-kernel-2026-12-21.md` (retained archived primary report).

### `launch_census.csv`

- **Fields and statistics:** Launch counts in three explicitly labeled calibers: `closure_leaf_count` (isolated closure 45->7 fwd, 18->5 bwd, 63->12 total, net -51), `in_graph_leaf_census` (whole-step probes G06 503->452, A08 221->170 in 8/9 full captures, A01 X1-OFF 231->180, each net -51), and `median_aten_leaves` (payload matrix medians 225->172, 221->168, 312->259, each net -53). `caliber` and `note` columns explain scope. Primary.
- **Source:** `loss-fusion-20261219/report.md` Sections 3--4 and `payload-matrix-20261219/report.md` Section 0/1 (cross-checked with `analysis.json`).

### `launch_structure.csv`

- **Fields and statistics:** Kernel launch counts from static AOTI wrapper audits: `case` (A08-S or A08-L), `breakdown` (`backend_type` or `graph_segment`), `category`, `launches`. A08-S backend: 65 + 32 + 17 = 114; A08-S segments: 64 + 16 + 14 + 14 + 6 = 114; A08-L backend: 66 + 32 + 17 = 115. The 32-kernel category is named `Vendor Triton kernel (reference graph)`: these Triton kernels ship inside the official vendor reference graph and are NOT hand-written by this report's authors.
- **Source:** Primary archived reports `infer-l3-fusion` (kernel audit), B6 `target-selection.md`, and `infer-ml-kernel-probe`.

### `leaderboard_a_board.csv`

- **Fields and statistics:** 142 rows from the public A-board API snapshot with numeric scores and submission IDs only (display names and user IDs removed so no personal names or non-English characters enter the archive): `rank`, `submission_id`, `dataset_split`, `eligible`, `speedup_total`, `speedup_train`, `speedup_infer`, `app_a01/a08/g06`, `app_total_score`, `train_a01/a08/g06`, and nine `infer_*` cell speedups. n = 142 per leaderboard aggregate.
- **Source:** Public leaderboard API snapshot (SHA-256 in `source_hashes.csv`).

### `leaderboard_distribution.csv`

- **Fields and statistics:** Precomputed summary statistics over the 142 A-board rows (all independently recomputed by `scripts/audit_numbers.py` from `leaderboard_a_board.csv`): bin counts, bin shares (percent), medians (`median_total` 29.8215, `median_train` 119.3279, `median_infer` 8.4967, `median_app` 94.71415), overlap counts, cutoffs, our ranks, and strict-below fractions (`count(x < value)/N * 100`).
- **Source:** Computed from public leaderboard API snapshot.

### `lever_effects.csv`

- **Fields and statistics:** Curated lever comparisons L1--L8 with explicit baselines and batches: `row_id`, `lever_id`, `family`, `task`, `recipe_batch` (`1`, `4`, or `prod` for production matrix anchors), `statistic`, `baseline_label`, `comparison_label`, `base_ms`, `opt_ms`, `speedup` (baseline/opt ratio computed in Python from stored ms), `per_seed_1..3` (per-seed ratios where measured across 3 seeds), `gate_speedup_threshold`, `gate_outcome`, `in_final_candidate`, `pairing` (`same-Pod` or `cross-Pod`), `evidence_tier` (`primary` or `secondary_compilation`), `plot_fig2` (1 for the 18 rows plotted in Fig. 2, 0 for table-only rows), `notes`, `source_label`, `plot_label` (y-axis label in Fig. 2). Primary rows come from payload-matrix, seed-noise, L8, and probe reports; secondary rows (L1 A01 b4 pool, L2 preload A01/G06, and L3 pre-stamp `slim_guard` row `L3_A08_slim_guard`) are as archived in the tuning handbook (secondary compilation). `L3_A08_slim_guard` has `in_final_candidate = no (...)` because the final submission instead enables A08-only `h1b_fast_guard` (in `guard_and_adam_ab.csv`). L1 pool A01 row uses aligned p50 over steps 6000--12000; L3 uses steady p50 over 2000-step runs.
- **Source:** Retained reports `payload-matrix-20261219`, `g06-pool-seed-noise`, `a01-x7-seed-noise`, `loss-fusion-20261219`, and `research-exp-d-kernel-2026-12-21.md`; plus tuning handbook L1/L2/L3 summaries (secondary compilation, original worktrees not retained).

### `loss_forward_45_breakdown.csv`

- **Fields and statistics:** Exact partition of item ranges 1--45 of eager `EnergyLoss` forward launches into disjoint categories: `useful_or_reduce` 26, `redundant_compute` 5, `display_chain` 8, `guard_branch` 6; sums to 45; `item_range` text is plain-English prose (the 5 launches of items 14-18 multiply per-frame energy squared error by the reciprocal atom count at power exponent 1, average over frames, scale by the energy prefactor, and add to running loss). Note: primary report prose mentioned 'about 12' conceptual arithmetic operations, whereas by leaf launch count the non-dead/non-display/non-guard partition has 26 launches; this CSV records exact launch counts per item range and we report 26 + 5 + 8 + 6 = 45.
- **Source:** `loss-fusion-20261219/report.md` Section 1 item table (items 1--45).

### `loss_pretest_summary.csv`

- **Fields and statistics:** Loss fusion pretest numerical checks: `grad_energy`, `grad_force`, `rmse_e`, `rmse_f` bitwise identical (max_rel_diff 0.0); `loss` and `rmse` differ by at most 1 ULP (max_rel_diff 1.47e-16 and 1.28e-16); captured replay bitwise identical to eager reference. Primary.
- **Source:** `loss-fusion-20261219/report.md` Section 3 pretest table.

### `negative_results_selected.csv`

- **Fields and statistics:** 23 curated negative results (`neg_id`, `name`, `layer`, `mechanism_summary`, `metric_value`, `metric_unit_label`, `gate_threshold`, `gate_op`, `outcome`, `evidence_tier`, `source_label`). 20 rows come from retained primary run/research reports; N1, N2, N24 are marked secondary compilation from the tuning handbook. Table 9 in the report shows 13 representative rows; cross-cutting bullets discuss the remaining IDs with their source reports.
- **Source:** Retained primary reports in `runs/speed/` and `docs/reports/` (per-row `source_label`), plus tuning handbook N1/N2/N24 (secondary).

### `official_scores.csv`

- **Fields and statistics:** Official receipt metrics for `v9af` (attempt/submission 173827) and `v9ad` (171573). Fields: `record`, `attempt_id`, `category` (`aggregate`, `train_task`, `infer_cell`, `app_task`), `item`, `value`, `unit`, `kind`, `baseline_ms` (starter constant for training or official calibrated controller baseline ms/step for inference), `natoms`, `measure_steps`, `time_gate_s`, `app_gate`. Kind is `official_receipt`.
- **Source:** Official score receipts; public leaderboard API snapshot; official `timing-config.json`.

### `payload_matrix.csv`

- **Fields and statistics:** All 19 completed arms from machine-readable payload matrix `analysis.json` (extracted from arm summaries): `arm_key`, `arm_id`, `pod` (`pod-a`..`pod-d`), `task`, `config` (`base`, `loss`, `tiling`, `both`, plus retest arms as labeled by `arm_id` suffix `o4/o5/o6`), `window_mean_ms`, `window_median_ms`, `E`, `F` RMSE, `aten_leaves_median`, `compile_total_s` (summed per-graph compile seconds, includes X1 CD tuning time on A01 and cache reuse on later arms), `cold_seconds`, `cold_admission_ok`, `fallback_empty`, `passed_core`. All 19 `passed_core=1`. Window statistic is mean over six 1,000-step blocks in `(6000,12000]` (`disp_freq=1000`, equivalent to 60 x 100-step blocks). Primary JSON.
- **Source:** Experiment `payload-matrix-20261219` (`evidence-local/analysis.json`, primary JSON).

### `payload_phase_leaves.csv`

- **Fields and statistics:** Per-phase ATen and Triton leaf counts from clean full captures (smallest total-leaf capture containing all four phases for canonical base vs loss arms on A01 pod-a, A08 pod-b, G06 pod-c): `base_aten`, `fused_aten`, `delta_aten`, `base_triton`, `fused_triton`, `delta_triton`, `base_total_leaves`, `fused_total_leaves`, `delta_total_leaves`. Demonstrates exact bridge `delta_total_leaves = delta_aten + delta_triton` (-51 = -53 + 2 per task). Primary JSON.
- **Source:** Experiment `payload-matrix-20261219` (`analysis.json` per-capture `phases` metadata).

### `seed_level_step_times.csv`

- **Fields and statistics:** Per-run seed-level measurements (12 rows = 2 experiments x 2 arms x 3 seeds 42, 43, 44): `experiment` (`g06_pool_seed_noise` or `a01_x7_seed_noise`), `arm`, `arm_description`, `task`, `recipe_batch` (4 for G06, 1 for A01 b1 V4), `seed`, `window` (`(6000,12000]`), `block_steps` (100), `n_blocks` (60), `window_mean_ms`, `e_rmse`, `f_rmse` (full public `dp test` weighted RMSE). Primary archived report tables (`g06-pool-seed-noise` and `a01-x7-seed-noise`).
- **Source:** `runs/speed/g06-pool-seed-noise/report.md` and `runs/speed/a01-x7-seed-noise/report.md` (retained primary tables).

### `skinny_gemm_r6.csv`

- **Fields and statistics:** Three R6 skinny GEMM shapes with K,N <= 96 (5 warmup, 10 event trials, median ms): `949818x16x48`, `16384x96x96`, `2048x96x96`, with exact `M,K,N`, FP32 and FP16 median ms and published TFLOPS (`2*M*K*N/t` recomputed by audit script), and reported FP16 speedup ratios 1.75 / 1.55 / 1.31. Primary archived report R6 Section 4.
- **Source:** `docs/reports/research-exp-r6-dpafloor-2026-12-21.md` Section 4.

### `source_hashes.csv`

- **Fields and statistics:** SHA-256 digests (`sha256` 64 lowercase hex chars) and byte sizes (`bytes`) of five official reference artifacts used for reading rules, baselines, leaderboard snapshot, and the final report PDF: `official_final_report_pdf`, `task_instruction_r3`, `train_timing_config`, `infer_timing_config`, `leaderboard_20261223_snapshot`. Official PDF and JPG images are not distributed; hashes enable independent byte verification.
- **Source:** Computed locally with SHA-256 over the official files (official final report PDF and official public data/API files).

### `sustained_gemm.csv`

- **Fields and statistics:** Ten consecutive 10-second buckets over a 90 s sustained FP32 n=8192 GEMM run (`bucket` 1--10, `start_s`, `end_s`, `tflops` = 22.94 in all ten buckets; 1,876 total calls reported in R5 text, 0.0% bucket-to-bucket throughput change). Primary R5 report Section 1.3.
- **Source:** `docs/reports/research-exp-r5-ceiling-2026-12-21.md` Section 1.3.

### `tiling_compile_cost.csv`

- **Fields and statistics:** Dedicated Inductor tiling compile-time and cold-span measurements distinct from production payload matrix anchors: A01 X1-OFF pair (window 6.008333->5.728333 ms, compile_total 182.3->246.3 s, cold_seconds 206.19->271.42 s, leaves 462->460) and G06 sweep reference (6.435->6.066667 ms, compile_total 177.4->268.7 s, cold_seconds 206.0->297.8 s, leaves 543->541). Primary reports (`compile_total` and `cold_seconds` are separate metrics and columns).
- **Source:** `runs/speed/inductor-tiling-ab-20261219/report.md` Sections 0--2 (citing `inductor-sweep-20261219` for G06 row).

## Reproducibility boundary

Scripts in `figures/scripts/` read only this `data/` directory (resolved relative to repository root) and regenerate the three vector PDF figures and 300 dpi PNGs without GPU hardware or network access. Scripts in `scripts/` reconcile numbers and public-safety properties offline. Re-running GPU experiments themselves requires an official MTT S5000 environment and the locked competition container image; archived GPU measurements are not claimed to be re-executed by local CPU scripts.
