# Number Reconciliation Ledger (`number_audit.md`)

This ledger maps headline numbers in the report, figures, and TikZ diagram to the curated `data/` CSV files and records their statistical caliber and rounding rule. It is checked mechanically by `scripts/audit_numbers.py`, which does three things rather than string-only checking:

1. **Figure-to-data check (layer a):** imports `figures/scripts/fig1_host_device.py`, `fig2_levers.py`, and `fig3_hardware.py` and verifies that the arrays returned by their data-loading functions match independent reads of `data/` CSVs (`host_device_capture.csv`, `lever_effects.csv`, `hardware_anchors.csv`, `skinny_gemm_r6.csv`), including per-seed range bounds and marker kinds. It also verifies every figure PDF and PNG exists and each PDF MediaBox matches its exact inch dimensions (width 6.3 in, no LaTeX rescaling).
2. **Literal-to-data and literal-to-LaTeX check (layer b):** parses the JSON manifest between `<!-- BEGIN NUMBER AUDIT MANIFEST -->` and `<!-- END NUMBER AUDIT MANIFEST -->` below. For every entry it computes the value from `data/` CSV (direct column, ratio of two rows, or min/max across per-seed columns), formats it with the declared format, asserts the result equals `literal`, and searches the named `.tex` file with numeric token boundaries (`(?<![0-9.])...(?![0-9])`) so `2.906` cannot pass for `2.9060`.
3. **Data self-consistency check (layer c):** recomputes geometric means and square-root aggregation identities within exact half-ULP rounding bounds; checks leaderboard bins (29 + 53 + 10 + 50 = 142), medians, ranks, and overlap counts directly from the 142-row `leaderboard_a_board.csv`; checks 19-row B-board ranks and rounding propagation; verifies disjoint host intervals sum to MD step while GPU event columns are never added; verifies launch-count identities (`delta_total = delta_aten + delta_triton`, -51 total leaves = -53 ATen + 2 Triton); cross-checks payload matrix ratios against raw arm window means and Appendix Table rows; verifies L8 OFF-mean ratios, loss pretest/breakdown sums, sustained 10-bucket stability, skinny GEMM `2*M*K*N/t` TFLOPS, full 64-hex SHA-256 digests in `appendix.tex`, and provenance coverage of every CSV file.

Run from the repository root (or any working directory with `--root`):

```bash
python3 scripts/audit_numbers.py
```

## Caliber and rounding policy

| Quantity class | Precision and rounding rule | Uncertainty / statistic rule | Where recorded |
|---|---|---|---|
| Official speedup ratios (`S_total`, `S_train`, `S_infer`, per-task and per-cell ratios) | Reported official 4-decimal fields (v9af); v9ad B-board and summary values shown at their official 2 or 4 decimals as labeled | Official AB/BA geometric means from Run1--Run4; no error bars on official receipt fields | `data/official_scores.csv`, Table 3 (`tab:official-scores`), Section 1 |
| Implied step times | Starter constant (43.709/39.215/40.240 ms) or official calibrated baseline ms/step divided by official ratio; labeled `implied` everywhere | Derived estimates, not measured step times; four-decimal ratio rounding shifts last digit | Section 3 (`subsec:implied`), Section 8 Table `tab:implied-compare`, `data/beyond_boundary_compare.csv` |
| Fig. 1 (report Figure 1, `fig1_host_device_capture.pdf`) | Values read at full float precision from CSV; prose quotes 4 decimals | Matched `parity.profile_100` means over `n=100` profiled steps per arm (A eager, B replay) in one process; 9 capacity-controlled pairs (6 tight, 3 wide). `model_host` and `gpu_model` overlap and are never summed | `data/host_device_capture.csv` (from `c1-shim` per-run `c1_shim.json`), Section 5, previewed in Section 3 (`subsec:results-hd-preview`) |
| Fig. 2 (report Figure 2, `fig2_lever_effects.pdf`) | Plotted ratios at full precision; figure annotations and tables display 4 decimals | Each row is an independent baseline/comparison pair. Only the two multi-seed rows show brackets: **min--max range of per-seed ratios across `n=3` seeds** (never SD or CI). L1/L2 overlap noted; L7 G06 increment marked cross-Pod | `data/lever_effects.csv` and `data/seed_level_step_times.csv`, Section 4 |
| Hardware peaks and bandwidth (report Figure 3, `fig3_hardware_anchors.pdf`) | Compute points plotted from CSV values, annotated to 2 decimals; bandwidth bar labels `1367`, `1332`, `444` GB/s from CSV `bar_label` | Compute panel uses direct measurements on log axis. Bandwidth uses linear axis from 0; `_affine_0` (1332 GB/s from 0.0998 ms kernel time and 140 B/edge traffic model) and Triad (1366.96 GB/s) are filled markers; edge-front ~444 GB/s is B6 segment model-derived estimate with open marker | `data/hardware_anchors.csv` and `data/skinny_gemm_r6.csv`, Section 7 |
| Training window means / SD / p50 | Window means to 4 decimals (6 decimals in Appendix CSV and to 4 decimals in Appendix Table 13); sample SDs stated with `n` and denominator `n-1` | Window means over `(6000,12000]` block means; p50 labeled p50; cross-seed `SD` (n=3) is never confused with min--max range | `data/payload_matrix.csv`, `data/seed_level_step_times.csv`, `data/l8_sandwiches.csv`, Section 4 and Appendix |
| Launch counts | Exact integer counts; calibers never mixed | Isolated closure and whole-step leaf probes net `-51` (`-38` forward loss + `-13` backward share); payload median ATen leaves net `-53`; bridge `-53 + 2 Triton = -51` verified in `payload_phase_leaves.csv` | `data/launch_census.csv`, `data/payload_phase_leaves.csv`, Section 4 |
| Reduced precision ratios | Time ratios `t_candidate / t_FP32` displayed to 4 decimals (or 2 decimals for fp16x6) and speedups labeled separately | Time ratios 0.9017--1.1553 (0.90--1.16 rounded) are **time** ratios; corresponding speedups are 0.8656--1.1091. All fp16x6 time ratios (11.44--28.20) fail the <= 0.8 gate | `data/fp16x6_summary.csv`, Section 7 |
| B-board official final results | Official 2-decimal published fields (`164.31`, `158.30`, `695.71`, `36.02`, `130.92`, `45.66`) | Geometric means over 48--50 valid cards on 50 physical S5000 cards after removing 2 cross-account reuse disqualifications (organizer report unnamed; no inferred names). 19 compliant entries only | `data/b_board_final.csv`, Sections 1 and 8, `data/source_hashes.csv` |
| Evidence tiers (primary vs secondary compilation) | Unchanged values as reported by source; marked `Sec.` in tables and `*` in Fig. 2 when secondary | Primary = retained JSON or retained run/archived primary reports; secondary compilation = as archived in the tuning handbook where original worktree run directories were later removed. L3 slim guard additionally carries the pre-stamp measurement note | `evidence_tier` columns in all lever/negative CSVs and `data/provenance.md` |

## Mapping of graphical exhibits and major tables

| Exhibit (LaTeX label and printed number) | File or source | Curated data files and fields | Caliber and baseline scope |
|---|---|---|---|
| Diagram 1 (`fig:our-stack`, Diagram 1 in Section 4) | `diagrams/our_stack.tex` (native TikZ, included via `\input`) | Pool memory labels from Section 4 (`1,205,361,152` B = 1149.522 MiB A01, `177,852,416` B = 169.613 MiB G06); launch labels `45`->`7` and `18`->`5` | Architecture schematic only (no formulas); launch numbers are isolated closure loss phase counts (`loss-fusion-20261219` pretest C) |
| Figure 1 (`fig:host-device`, Figure 1 in Section 3) | `figures/fig1_host_device_capture.pdf` via `figures/scripts/fig1_host_device.py` | `data/host_device_capture.csv` (`a_model_run_ms`, `b_model_run_ms`, `a_gpu_model_ms`, `b_gpu_model_ms`) | 9 matched `profile_100` pairs from `c1-shim`, `n=100` steps/arm each; tight (`ecap=edge_limit`) and wide capacity variants |
| Figure 2 (`fig:levers`, Figure 2 in Section 4) | `figures/fig2_lever_effects.pdf` via `figures/scripts/fig2_levers.py` | `data/lever_effects.csv` rows with `plot_fig2=1` (`speedup`, `per_seed_1..3`, `plot_label`, `evidence_tier`) | Independent ratios against row-specific baselines; min--max range across `n=3` seeds on two rows; L2 overlaps L1 |
| Figure 3 (`fig:hardware`, Figure 3 in Section 7) | `figures/fig3_hardware_anchors.pdf` via `figures/scripts/fig3_hardware.py` | `data/hardware_anchors.csv` (`plot_fig3=1`), `data/skinny_gemm_r6.csv` (`fp32_tflops`, `fp16_tflops`) | Panel (a) TFLOPS log axis direct measurements; panel (b) GB/s linear from 0 distinguishing filled direct vs open model-derived markers |
| Official receipt table (`tab:official-scores`, Section 3) | `report/sections/03-results.tex` | `data/official_scores.csv` (all rows for `v9af` and summary fields of `v9ad`) | Official receipt fields; all 9 inference cells of v9af also present in `data/leaderboard_a_board.csv` and cross-checked |
| L1/L2/X7 table (`tab:l1-l2`, Section 4) | `report/sections/04-levers.tex` | `data/lever_effects.csv` rows `L1_A01_pool_b4`, `L1X7_G06_stack_vs_f6`, `L2_A01_preload_b4`, `L2_G06_preload_b4`, `X7_A01_over_pool_b1` | Explicit baselines and batches; secondary compilation rows flagged `Sec.` |
| Launch calibers (`tab:launch-calibers`, Section 4) | `report/sections/04-levers.tex` | `data/launch_census.csv` and `data/payload_phase_leaves.csv` | Three calibers kept separate and algebraically reconciled |
| Payload increments (`tab:payload-increments`, Section 4) and full 19-arm matrix (`tab:payload-matrix-full`, Appendix) | `report/sections/04-levers.tex`, `report/sections/appendix.tex` | `data/lever_effects.csv` and `data/payload_matrix.csv` | Same-Pod increments except G06 tiling-given-loss marked cross-Pod with -0.56% base drift and same-Pod solo corroboration |
| Negative results (`tab:neg-results`, Section 6) | `report/sections/06-negative-results.tex` | `data/negative_results_selected.csv` | Pre-registered gates and metric directions stated per row; 13 rows shown in table, 23 in CSV |
| Implied boundary comparison (`tab:implied-compare`, Section 8) | `report/sections/08-beyond-operator-graph.tex` | `data/beyond_boundary_compare.csv`, `data/leaderboard_a_board.csv`, `data/inference_baselines.csv` | Implied values derived from official ratios and baseline constants; clearly labeled implied |

## Machine-checked manifest

<!-- BEGIN NUMBER AUDIT MANIFEST -->
```json
{
  "version": 1,
  "description": "Machine-checked mapping: each entry's literal string must equal the formatted value computed from data/ CSV and appear with numeric token boundaries in the listed .tex file.",
  "checks": [
    {
      "id": "v9af_aggregate_S_total",
      "literal": "2.9060",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9af aggregate S_total; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "aggregate",
          "item": "S_total"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_aggregate_S_train",
      "literal": "8.4757",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9af aggregate S_train; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "aggregate",
          "item": "S_train"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_aggregate_S_infer",
      "literal": "0.9964",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9af aggregate S_infer; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "aggregate",
          "item": "S_infer"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_aggregate_app_total",
      "literal": "95.2102",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9af aggregate app_total; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "aggregate",
          "item": "app_total"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_train_task_A01",
      "literal": "8.0144",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9af train_task A01; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "train_task",
          "item": "A01"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_train_task_A08",
      "literal": "9.6935",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9af train_task A08; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "train_task",
          "item": "A08"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_train_task_G06",
      "literal": "7.8374",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9af train_task G06; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "train_task",
          "item": "G06"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_cell_A01_S",
      "literal": "0.9957",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af official inference cell A01_S (near-parity cell; table 3).",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "infer_cell",
          "item": "A01_S"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_cell_A01_M",
      "literal": "0.9995",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af official inference cell A01_M (near-parity cell; table 3).",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "infer_cell",
          "item": "A01_M"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_cell_A01_L",
      "literal": "1.0052",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af official inference cell A01_L (near-parity cell; table 3).",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "infer_cell",
          "item": "A01_L"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_cell_A08_S",
      "literal": "0.9721",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af official inference cell A08_S (near-parity cell; table 3).",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "infer_cell",
          "item": "A08_S"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_cell_A08_M",
      "literal": "1.0009",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af official inference cell A08_M (near-parity cell; table 3).",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "infer_cell",
          "item": "A08_M"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_cell_A08_L",
      "literal": "1.0097",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af official inference cell A08_L (near-parity cell; table 3).",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "infer_cell",
          "item": "A08_L"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_cell_G06_S",
      "literal": "1.0002",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af official inference cell G06_S (near-parity cell; table 3).",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "infer_cell",
          "item": "G06_S"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_cell_G06_M",
      "literal": "0.9822",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af official inference cell G06_M (near-parity cell; table 3).",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "infer_cell",
          "item": "G06_M"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_cell_G06_L",
      "literal": "1.0023",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af official inference cell G06_L (near-parity cell; table 3).",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "infer_cell",
          "item": "G06_L"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_app_A01",
      "literal": "95.5339",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af application subscore A01.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "app_task",
          "item": "A01"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_app_A08",
      "literal": "90.0967",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af application subscore A08.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "app_task",
          "item": "A08"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_app_G06",
      "literal": "100.0000",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "v9af application subscore G06.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9af",
          "category": "app_task",
          "item": "G06"
        },
        "column": "value"
      }
    },
    {
      "id": "v9ad_aggregate_S_total",
      "literal": "2.8318",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9ad aggregate S_total; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9ad",
          "category": "aggregate",
          "item": "S_total"
        },
        "column": "value"
      }
    },
    {
      "id": "v9ad_aggregate_S_train",
      "literal": "8.1004",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9ad aggregate S_train; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9ad",
          "category": "aggregate",
          "item": "S_train"
        },
        "column": "value"
      }
    },
    {
      "id": "v9ad_aggregate_S_infer",
      "literal": "0.9899",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9ad aggregate S_infer; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9ad",
          "category": "aggregate",
          "item": "S_infer"
        },
        "column": "value"
      }
    },
    {
      "id": "v9ad_aggregate_app_total",
      "literal": "95.2102",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9ad aggregate app_total; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9ad",
          "category": "aggregate",
          "item": "app_total"
        },
        "column": "value"
      }
    },
    {
      "id": "v9ad_train_task_A01",
      "literal": "8.1543",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9ad train_task A01; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9ad",
          "category": "train_task",
          "item": "A01"
        },
        "column": "value"
      }
    },
    {
      "id": "v9ad_train_task_A08",
      "literal": "9.7870",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9ad train_task A08; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9ad",
          "category": "train_task",
          "item": "A08"
        },
        "column": "value"
      }
    },
    {
      "id": "v9ad_train_task_G06",
      "literal": "6.6600",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Official receipt v9ad train_task G06; rounded to 4 decimals in table and text.",
      "csv": {
        "file": "official_scores.csv",
        "where": {
          "record": "v9ad",
          "category": "train_task",
          "item": "G06"
        },
        "column": "value"
      }
    },
    {
      "id": "v9af_implied_train_A01",
      "literal": "5.4538",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Implied step time = starter baseline_ms / official A01 speedup (labeled implied in text).",
      "self_ratio": {
        "csv": {
          "file": "official_scores.csv",
          "where": {
            "record": "v9af",
            "category": "train_task",
            "item": "A01"
          }
        },
        "num_col": "baseline_ms",
        "den_col": "value"
      }
    },
    {
      "id": "v9af_implied_train_A08",
      "literal": "4.0455",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Implied step time = starter baseline_ms / official A08 speedup (labeled implied in text).",
      "self_ratio": {
        "csv": {
          "file": "official_scores.csv",
          "where": {
            "record": "v9af",
            "category": "train_task",
            "item": "A08"
          }
        },
        "num_col": "baseline_ms",
        "den_col": "value"
      }
    },
    {
      "id": "v9af_implied_train_G06",
      "literal": "5.1344",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "Implied step time = starter baseline_ms / official G06 speedup (labeled implied in text).",
      "self_ratio": {
        "csv": {
          "file": "official_scores.csv",
          "where": {
            "record": "v9af",
            "category": "train_task",
            "item": "G06"
          }
        },
        "num_col": "baseline_ms",
        "den_col": "value"
      }
    },
    {
      "id": "base_ctrl_s_A01_S",
      "literal": "36.1532",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Official calibrated baseline controller seconds for A01_S.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A01_S"
        },
        "column": "baseline_controller_s"
      }
    },
    {
      "id": "base_ms_step_A01_S",
      "literal": "1.8077",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Baseline ms/step = controller seconds / measure steps * 1000 for A01_S.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A01_S"
        },
        "column": "baseline_ms_per_step"
      }
    },
    {
      "id": "gate_s_A01_S",
      "literal": "54.23",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.2f}",
      "note": "Inference time hard gate seconds for A01_S.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A01_S"
        },
        "column": "time_gate_s"
      }
    },
    {
      "id": "base_ctrl_s_A01_M",
      "literal": "44.6671",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Official calibrated baseline controller seconds for A01_M.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A01_M"
        },
        "column": "baseline_controller_s"
      }
    },
    {
      "id": "base_ms_step_A01_M",
      "literal": "2.2334",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Baseline ms/step = controller seconds / measure steps * 1000 for A01_M.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A01_M"
        },
        "column": "baseline_ms_per_step"
      }
    },
    {
      "id": "gate_s_A01_M",
      "literal": "67.00",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.2f}",
      "note": "Inference time hard gate seconds for A01_M.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A01_M"
        },
        "column": "time_gate_s"
      }
    },
    {
      "id": "base_ctrl_s_A01_L",
      "literal": "206.5019",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Official calibrated baseline controller seconds for A01_L.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A01_L"
        },
        "column": "baseline_controller_s"
      }
    },
    {
      "id": "base_ms_step_A01_L",
      "literal": "10.3251",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Baseline ms/step = controller seconds / measure steps * 1000 for A01_L.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A01_L"
        },
        "column": "baseline_ms_per_step"
      }
    },
    {
      "id": "gate_s_A01_L",
      "literal": "309.75",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.2f}",
      "note": "Inference time hard gate seconds for A01_L.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A01_L"
        },
        "column": "time_gate_s"
      }
    },
    {
      "id": "base_ctrl_s_A08_S",
      "literal": "45.4316",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Official calibrated baseline controller seconds for A08_S.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A08_S"
        },
        "column": "baseline_controller_s"
      }
    },
    {
      "id": "base_ms_step_A08_S",
      "literal": "1.5144",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Baseline ms/step = controller seconds / measure steps * 1000 for A08_S.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A08_S"
        },
        "column": "baseline_ms_per_step"
      }
    },
    {
      "id": "gate_s_A08_S",
      "literal": "68.15",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.2f}",
      "note": "Inference time hard gate seconds for A08_S.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A08_S"
        },
        "column": "time_gate_s"
      }
    },
    {
      "id": "base_ctrl_s_A08_M",
      "literal": "52.4568",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Official calibrated baseline controller seconds for A08_M.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A08_M"
        },
        "column": "baseline_controller_s"
      }
    },
    {
      "id": "base_ms_step_A08_M",
      "literal": "1.7486",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Baseline ms/step = controller seconds / measure steps * 1000 for A08_M.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A08_M"
        },
        "column": "baseline_ms_per_step"
      }
    },
    {
      "id": "gate_s_A08_M",
      "literal": "78.69",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.2f}",
      "note": "Inference time hard gate seconds for A08_M.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A08_M"
        },
        "column": "time_gate_s"
      }
    },
    {
      "id": "base_ctrl_s_A08_L",
      "literal": "78.4507",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Official calibrated baseline controller seconds for A08_L.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A08_L"
        },
        "column": "baseline_controller_s"
      }
    },
    {
      "id": "base_ms_step_A08_L",
      "literal": "7.8451",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Baseline ms/step = controller seconds / measure steps * 1000 for A08_L.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A08_L"
        },
        "column": "baseline_ms_per_step"
      }
    },
    {
      "id": "gate_s_A08_L",
      "literal": "117.68",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.2f}",
      "note": "Inference time hard gate seconds for A08_L.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "A08_L"
        },
        "column": "time_gate_s"
      }
    },
    {
      "id": "base_ctrl_s_G06_S",
      "literal": "42.4299",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Official calibrated baseline controller seconds for G06_S.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "G06_S"
        },
        "column": "baseline_controller_s"
      }
    },
    {
      "id": "base_ms_step_G06_S",
      "literal": "1.4143",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Baseline ms/step = controller seconds / measure steps * 1000 for G06_S.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "G06_S"
        },
        "column": "baseline_ms_per_step"
      }
    },
    {
      "id": "gate_s_G06_S",
      "literal": "63.64",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.2f}",
      "note": "Inference time hard gate seconds for G06_S.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "G06_S"
        },
        "column": "time_gate_s"
      }
    },
    {
      "id": "base_ctrl_s_G06_M",
      "literal": "42.4507",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Official calibrated baseline controller seconds for G06_M.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "G06_M"
        },
        "column": "baseline_controller_s"
      }
    },
    {
      "id": "base_ms_step_G06_M",
      "literal": "1.4150",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Baseline ms/step = controller seconds / measure steps * 1000 for G06_M.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "G06_M"
        },
        "column": "baseline_ms_per_step"
      }
    },
    {
      "id": "gate_s_G06_M",
      "literal": "63.68",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.2f}",
      "note": "Inference time hard gate seconds for G06_M.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "G06_M"
        },
        "column": "time_gate_s"
      }
    },
    {
      "id": "base_ctrl_s_G06_L",
      "literal": "56.5573",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Official calibrated baseline controller seconds for G06_L.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "G06_L"
        },
        "column": "baseline_controller_s"
      }
    },
    {
      "id": "base_ms_step_G06_L",
      "literal": "1.8852",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.4f}",
      "note": "Baseline ms/step = controller seconds / measure steps * 1000 for G06_L.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "G06_L"
        },
        "column": "baseline_ms_per_step"
      }
    },
    {
      "id": "gate_s_G06_L",
      "literal": "84.84",
      "file": "report/sections/02-protocol.tex",
      "fmt": "{:.2f}",
      "note": "Inference time hard gate seconds for G06_L.",
      "csv": {
        "file": "inference_baselines.csv",
        "where": {
          "case": "G06_L"
        },
        "column": "time_gate_s"
      }
    },
    {
      "id": "fig1_A08-S_exact_capacity_a_host",
      "literal": "0.8909",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 1 paired A08-S_exact_capacity a_host (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-S_exact_capacity"
        },
        "column": "a_model_run_ms"
      }
    },
    {
      "id": "fig1_A08-S_exact_capacity_b_host",
      "literal": "0.0289",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 1 paired A08-S_exact_capacity b_host (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-S_exact_capacity"
        },
        "column": "b_model_run_ms"
      }
    },
    {
      "id": "fig1_A08-S_exact_capacity_a_gpu",
      "literal": "3.0394",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 1 paired A08-S_exact_capacity a_gpu (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-S_exact_capacity"
        },
        "column": "a_gpu_model_ms"
      }
    },
    {
      "id": "fig1_A08-S_exact_capacity_b_gpu",
      "literal": "0.8033",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 1 paired A08-S_exact_capacity b_gpu (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-S_exact_capacity"
        },
        "column": "b_gpu_model_ms"
      }
    },
    {
      "id": "fig1_A08-S_wide_capacity_a_host",
      "literal": "0.8755",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 1 paired A08-S_wide_capacity a_host (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-S_wide_capacity"
        },
        "column": "a_model_run_ms"
      }
    },
    {
      "id": "fig1_A08-S_wide_capacity_b_host",
      "literal": "0.0971",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 1 paired A08-S_wide_capacity b_host (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-S_wide_capacity"
        },
        "column": "b_model_run_ms"
      }
    },
    {
      "id": "fig1_A08-S_wide_capacity_a_gpu",
      "literal": "0.9055",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 1 paired A08-S_wide_capacity a_gpu (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-S_wide_capacity"
        },
        "column": "a_gpu_model_ms"
      }
    },
    {
      "id": "fig1_A08-S_wide_capacity_b_gpu",
      "literal": "0.8554",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 1 paired A08-S_wide_capacity b_gpu (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-S_wide_capacity"
        },
        "column": "b_gpu_model_ms"
      }
    },
    {
      "id": "fig1_A08-M_exact_capacity_a_host",
      "literal": "0.8826",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 1 paired A08-M_exact_capacity a_host (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-M_exact_capacity"
        },
        "column": "a_model_run_ms"
      }
    },
    {
      "id": "fig1_A08-M_exact_capacity_b_host",
      "literal": "0.0221",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 1 paired A08-M_exact_capacity b_host (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-M_exact_capacity"
        },
        "column": "b_model_run_ms"
      }
    },
    {
      "id": "fig1_A08-M_exact_capacity_a_gpu",
      "literal": "1.31",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "Fig. 1 paired A08-M_exact_capacity a_gpu (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-M_exact_capacity"
        },
        "column": "a_gpu_model_ms"
      }
    },
    {
      "id": "fig1_A08-M_exact_capacity_b_gpu",
      "literal": "1.43",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.2f}",
      "note": "Fig. 1 paired A08-M_exact_capacity b_gpu (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A08-M_exact_capacity"
        },
        "column": "b_gpu_model_ms"
      }
    },
    {
      "id": "fig1_A01-M_exact_capacity_a_host",
      "literal": "0.8",
      "file": "report/preamble.tex",
      "fmt": "{:.1f}",
      "note": "Fig. 1 paired A01-M_exact_capacity a_host (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A01-M_exact_capacity"
        },
        "column": "a_model_run_ms"
      }
    },
    {
      "id": "fig1_A01-M_exact_capacity_b_host",
      "literal": "0.0",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.1f}",
      "note": "Fig. 1 paired A01-M_exact_capacity b_host (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A01-M_exact_capacity"
        },
        "column": "b_model_run_ms"
      }
    },
    {
      "id": "fig1_A01-M_exact_capacity_a_gpu",
      "literal": "1",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.0f}",
      "note": "Fig. 1 paired A01-M_exact_capacity a_gpu (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A01-M_exact_capacity"
        },
        "column": "a_gpu_model_ms"
      }
    },
    {
      "id": "fig1_A01-M_exact_capacity_b_gpu",
      "literal": "1.47",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.2f}",
      "note": "Fig. 1 paired A01-M_exact_capacity b_gpu (mean over n=100 profiled steps per arm from profile_100).",
      "csv": {
        "file": "host_device_capture.csv",
        "where": {
          "pair_id": "A01-M_exact_capacity"
        },
        "column": "b_gpu_model_ms"
      }
    },
    {
      "id": "clean_eager_model_run_a08s",
      "literal": "0.8139",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Clean unpaired eager model_host anchor on A08-S (0.8139 ms, 7.14 us/launch).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-S"
        },
        "column": "model_host_ms"
      }
    },
    {
      "id": "phase_A01-S_md_step_ms",
      "literal": "1.4059",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A01-S md_step_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A01-S"
        },
        "column": "md_step_ms"
      }
    },
    {
      "id": "phase_A01-S_graph_build_ms",
      "literal": "0.0554",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A01-S graph_build_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A01-S"
        },
        "column": "graph_build_ms"
      }
    },
    {
      "id": "phase_A01-S_model_host_ms",
      "literal": "0.8359",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A01-S model_host_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A01-S"
        },
        "column": "model_host_ms"
      }
    },
    {
      "id": "phase_A01-S_output_ms",
      "literal": "0.3624",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A01-S output_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A01-S"
        },
        "column": "output_ms"
      }
    },
    {
      "id": "phase_A01-S_other_residual_ms",
      "literal": "0.1523",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A01-S other_residual_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A01-S"
        },
        "column": "other_residual_ms"
      }
    },
    {
      "id": "phase_A01-S_gpu_model_event_ms",
      "literal": "0.8982",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A01-S gpu_model_event_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A01-S"
        },
        "column": "gpu_model_event_ms"
      }
    },
    {
      "id": "phase_A08-S_md_step_ms",
      "literal": "1.3025",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-S md_step_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-S"
        },
        "column": "md_step_ms"
      }
    },
    {
      "id": "phase_A08-S_graph_build_ms",
      "literal": "0.0403",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-S graph_build_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-S"
        },
        "column": "graph_build_ms"
      }
    },
    {
      "id": "phase_A08-S_model_host_ms",
      "literal": "0.8139",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-S model_host_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-S"
        },
        "column": "model_host_ms"
      }
    },
    {
      "id": "phase_A08-S_output_ms",
      "literal": "0.3081",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-S output_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-S"
        },
        "column": "output_ms"
      }
    },
    {
      "id": "phase_A08-S_other_residual_ms",
      "literal": "0.1402",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-S other_residual_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-S"
        },
        "column": "other_residual_ms"
      }
    },
    {
      "id": "phase_A08-S_gpu_model_event_ms",
      "literal": "0.8792",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-S gpu_model_event_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-S"
        },
        "column": "gpu_model_event_ms"
      }
    },
    {
      "id": "phase_A08-L_md_step_ms",
      "literal": "8.9484",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-L md_step_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-L"
        },
        "column": "md_step_ms"
      }
    },
    {
      "id": "phase_A08-L_graph_build_ms",
      "literal": "0.1075",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-L graph_build_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-L"
        },
        "column": "graph_build_ms"
      }
    },
    {
      "id": "phase_A08-L_model_host_ms",
      "literal": "0.8744",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-L model_host_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-L"
        },
        "column": "model_host_ms"
      }
    },
    {
      "id": "phase_A08-L_output_ms",
      "literal": "6.9468",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-L output_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-L"
        },
        "column": "output_ms"
      }
    },
    {
      "id": "phase_A08-L_other_residual_ms",
      "literal": "1.0196",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-L other_residual_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-L"
        },
        "column": "other_residual_ms"
      }
    },
    {
      "id": "phase_A08-L_gpu_model_event_ms",
      "literal": "5.9933",
      "file": "report/sections/05-host-device.tex",
      "fmt": "{:.4f}",
      "note": "Phase profile A08-L gpu_model_event_ms (n=200 steps; GPU event column non-additive with host columns).",
      "csv": {
        "file": "inference_phase_anchors.csv",
        "where": {
          "case": "A08-L"
        },
        "column": "gpu_model_event_ms"
      }
    },
    {
      "id": "fig2_L1_A01_pool_b4",
      "literal": "1.6863",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L1 pool+edges vs F6 (A01 b4, p50) (baseline/opt step time, precision secondary_compilation).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L1_A01_pool_b4"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L1X7_G06_stack_vs_f6",
      "literal": "3.6924",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for Pool+X7 vs F6-only (G06 b4) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L1X7_G06_stack_vs_f6"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_X7_A01_over_pool_b1",
      "literal": "1.3692",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for X7 split-K over pool (A01 b1, mean) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "X7_A01_over_pool_b1"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L2_A01_preload_b4",
      "literal": "1.2532",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L2 preload (A01 b4, overlaps L1) (baseline/opt step time, precision secondary_compilation).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L2_A01_preload_b4"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L2_G06_preload_b4",
      "literal": "1.3070",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L2 preload (G06 b4, overlaps L1) (baseline/opt step time, precision secondary_compilation).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L2_G06_preload_b4"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L3_A08_slim_guard",
      "literal": "1.1086",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L3 slim guard (A08 p50, pre-stamp) (baseline/opt step time, precision secondary_compilation).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L3_A08_slim_guard"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L6_A01_r1",
      "literal": "1.0525",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L6 loss fusion (A01, round 1) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L6_A01_r1"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L6_A08",
      "literal": "1.0674",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L6 loss fusion (A08) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L6_A08"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L6_G06",
      "literal": "1.0537",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L6 loss fusion (G06) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L6_G06"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L7_solo_A01",
      "literal": "1.0254",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L7 tiling solo (A01) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L7_solo_A01"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L7_solo_A08",
      "literal": "1.0053",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L7 tiling solo (A08) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L7_solo_A08"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L7_solo_G06",
      "literal": "1.0664",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L7 tiling solo (G06) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L7_solo_G06"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L7_inc_A01_r1",
      "literal": "1.0534",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L7 tiling over L6 (A01, round 1) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L7_inc_A01_r1"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L7_inc_A08",
      "literal": "1.0076",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L7 tiling over L6 (A08, gate OFF) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L7_inc_A08"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L7_inc_G06",
      "literal": "1.0660",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L7 tiling over L6 (G06, cross-Pod) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L7_inc_G06"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L8_G06_sandwich_1",
      "literal": "1.1996",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L8 CD+seeds (G06, sandwich 1) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L8_G06_sandwich_1"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L8_G06_sandwich_2",
      "literal": "1.1810",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L8 CD+seeds (G06, sandwich 2) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L8_G06_sandwich_2"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_L8_G06_sandwich_3",
      "literal": "1.1808",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "Fig. 2 plotted speed ratio for L8 CD+seeds (G06, sandwich 3) (baseline/opt step time, precision primary).",
      "csv": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L8_G06_sandwich_3"
        },
        "column": "speedup"
      }
    },
    {
      "id": "fig2_range_L1X7_G06_stack_vs_f6_min",
      "literal": "3.6672",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "MIN of per_seed_1..3 for L1X7_G06_stack_vs_f6 (min-max range across n=3 seeds, not SD or CI).",
      "minmax": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L1X7_G06_stack_vs_f6"
        },
        "cols": [
          "per_seed_1",
          "per_seed_2",
          "per_seed_3"
        ],
        "mode": "min"
      }
    },
    {
      "id": "fig2_range_L1X7_G06_stack_vs_f6_max",
      "literal": "3.7082",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "MAX of per_seed_1..3 for L1X7_G06_stack_vs_f6 (min-max range across n=3 seeds, not SD or CI).",
      "minmax": {
        "file": "lever_effects.csv",
        "where": {
          "row_id": "L1X7_G06_stack_vs_f6"
        },
        "cols": [
          "per_seed_1",
          "per_seed_2",
          "per_seed_3"
        ],
        "mode": "max"
      }
    },
    {
      "id": "lc_base_45_7_all (nf=4, nloc=64)",
      "literal": "45",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.0f}",
      "note": "Launch count base 45 in caliber closure_leaf_count (all (nf=4, nloc=64)).",
      "csv": {
        "file": "launch_census.csv",
        "where": {
          "caliber": "closure_leaf_count",
          "task": "all (nf=4, nloc=64)",
          "phase": "loss forward"
        },
        "column": "base_launches"
      }
    },
    {
      "id": "lc_base_18_5_all (nf=4, nloc=64)",
      "literal": "18",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.0f}",
      "note": "Launch count base 18 in caliber closure_leaf_count (all (nf=4, nloc=64)).",
      "csv": {
        "file": "launch_census.csv",
        "where": {
          "caliber": "closure_leaf_count",
          "task": "all (nf=4, nloc=64)",
          "phase": "loss backward share"
        },
        "column": "base_launches"
      }
    },
    {
      "id": "lc_base_63_12_all (nf=4, nloc=64)",
      "literal": "63",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.0f}",
      "note": "Launch count base 63 in caliber closure_leaf_count (all (nf=4, nloc=64)).",
      "csv": {
        "file": "launch_census.csv",
        "where": {
          "caliber": "closure_leaf_count",
          "task": "all (nf=4, nloc=64)",
          "phase": "closure total"
        },
        "column": "base_launches"
      }
    },
    {
      "id": "lc_base_503_452_G06",
      "literal": "503",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.0f}",
      "note": "Launch count base 503 in caliber in_graph_leaf_census (G06).",
      "csv": {
        "file": "launch_census.csv",
        "where": {
          "caliber": "in_graph_leaf_census",
          "task": "G06",
          "phase": "whole step"
        },
        "column": "base_launches"
      }
    },
    {
      "id": "lc_base_221_170_A08",
      "literal": "221",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.0f}",
      "note": "Launch count base 221 in caliber in_graph_leaf_census (A08).",
      "csv": {
        "file": "launch_census.csv",
        "where": {
          "caliber": "in_graph_leaf_census",
          "task": "A08",
          "phase": "whole step"
        },
        "column": "base_launches"
      }
    },
    {
      "id": "lc_base_231_180_A01",
      "literal": "231",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.0f}",
      "note": "Launch count base 231 in caliber in_graph_leaf_census (A01).",
      "csv": {
        "file": "launch_census.csv",
        "where": {
          "caliber": "in_graph_leaf_census",
          "task": "A01",
          "phase": "whole step"
        },
        "column": "base_launches"
      }
    },
    {
      "id": "lc_base_225_172_A01",
      "literal": "225",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.0f}",
      "note": "Launch count base 225 in caliber median_aten_leaves (A01).",
      "csv": {
        "file": "launch_census.csv",
        "where": {
          "caliber": "median_aten_leaves",
          "task": "A01",
          "phase": "whole step median over full captures"
        },
        "column": "base_launches"
      }
    },
    {
      "id": "lc_base_221_168_A08",
      "literal": "221",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.0f}",
      "note": "Launch count base 221 in caliber median_aten_leaves (A08).",
      "csv": {
        "file": "launch_census.csv",
        "where": {
          "caliber": "median_aten_leaves",
          "task": "A08",
          "phase": "whole step median over full captures"
        },
        "column": "base_launches"
      }
    },
    {
      "id": "lc_base_312_259_G06",
      "literal": "312",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.0f}",
      "note": "Launch count base 312 in caliber median_aten_leaves (G06).",
      "csv": {
        "file": "launch_census.csv",
        "where": {
          "caliber": "median_aten_leaves",
          "task": "G06",
          "phase": "whole step median over full captures"
        },
        "column": "base_launches"
      }
    },
    {
      "id": "l8_s1_time_reduction_pct",
      "literal": "16.64",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.2f}",
      "note": "L8 sandwich 1 time_reduction_pct (sample level same-Pod OFF-ON-OFF).",
      "csv": {
        "file": "l8_sandwiches.csv",
        "where": {
          "sandwich": "1"
        },
        "column": "time_reduction_pct"
      }
    },
    {
      "id": "l8_s1_speedup_off_over_on",
      "literal": "1.1996",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "L8 sandwich 1 speedup_off_over_on (sample level same-Pod OFF-ON-OFF).",
      "csv": {
        "file": "l8_sandwiches.csv",
        "where": {
          "sandwich": "1"
        },
        "column": "speedup_off_over_on"
      }
    },
    {
      "id": "l8_s1_cold_s",
      "literal": "906.7",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.1f}",
      "note": "L8 sandwich 1 cold_s (sample level same-Pod OFF-ON-OFF).",
      "csv": {
        "file": "l8_sandwiches.csv",
        "where": {
          "sandwich": "1"
        },
        "column": "cold_s"
      }
    },
    {
      "id": "l8_s2_time_reduction_pct",
      "literal": "15.33",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.2f}",
      "note": "L8 sandwich 2 time_reduction_pct (sample level same-Pod OFF-ON-OFF).",
      "csv": {
        "file": "l8_sandwiches.csv",
        "where": {
          "sandwich": "2"
        },
        "column": "time_reduction_pct"
      }
    },
    {
      "id": "l8_s2_speedup_off_over_on",
      "literal": "1.1810",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "L8 sandwich 2 speedup_off_over_on (sample level same-Pod OFF-ON-OFF).",
      "csv": {
        "file": "l8_sandwiches.csv",
        "where": {
          "sandwich": "2"
        },
        "column": "speedup_off_over_on"
      }
    },
    {
      "id": "l8_s2_cold_s",
      "literal": "807.5",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.1f}",
      "note": "L8 sandwich 2 cold_s (sample level same-Pod OFF-ON-OFF).",
      "csv": {
        "file": "l8_sandwiches.csv",
        "where": {
          "sandwich": "2"
        },
        "column": "cold_s"
      }
    },
    {
      "id": "l8_s3_time_reduction_pct",
      "literal": "15.31",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.2f}",
      "note": "L8 sandwich 3 time_reduction_pct (sample level same-Pod OFF-ON-OFF).",
      "csv": {
        "file": "l8_sandwiches.csv",
        "where": {
          "sandwich": "3"
        },
        "column": "time_reduction_pct"
      }
    },
    {
      "id": "l8_s3_speedup_off_over_on",
      "literal": "1.1808",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "note": "L8 sandwich 3 speedup_off_over_on (sample level same-Pod OFF-ON-OFF).",
      "csv": {
        "file": "l8_sandwiches.csv",
        "where": {
          "sandwich": "3"
        },
        "column": "speedup_off_over_on"
      }
    },
    {
      "id": "l8_s3_cold_s",
      "literal": "821.4",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.1f}",
      "note": "L8 sandwich 3 cold_s (sample level same-Pod OFF-ON-OFF).",
      "csv": {
        "file": "l8_sandwiches.csv",
        "where": {
          "sandwich": "3"
        },
        "column": "cold_s"
      }
    },
    {
      "id": "lb_median_total",
      "literal": "29.8215",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "A-board median median_total over n=142.",
      "csv": {
        "file": "leaderboard_distribution.csv",
        "where": {
          "metric": "median_total"
        },
        "column": "value"
      }
    },
    {
      "id": "lb_median_train",
      "literal": "119.3279",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "A-board median median_train over n=142.",
      "csv": {
        "file": "leaderboard_distribution.csv",
        "where": {
          "metric": "median_train"
        },
        "column": "value"
      }
    },
    {
      "id": "lb_median_infer",
      "literal": "8.4967",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "A-board median median_infer over n=142.",
      "csv": {
        "file": "leaderboard_distribution.csv",
        "where": {
          "metric": "median_infer"
        },
        "column": "value"
      }
    },
    {
      "id": "lb_median_app_2dp",
      "literal": "94.71",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.2f}",
      "note": "A-board median application score (exact 94.71415 rounded to 94.71).",
      "csv": {
        "file": "leaderboard_distribution.csv",
        "where": {
          "metric": "median_app"
        },
        "column": "value"
      }
    },
    {
      "id": "lb_top10_cutoff",
      "literal": "136.6015",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "A-board rank-10 cutoff speedup.",
      "csv": {
        "file": "leaderboard_distribution.csv",
        "where": {
          "metric": "top10_total"
        },
        "column": "value"
      }
    },
    {
      "id": "lb_top20_cutoff",
      "literal": "116.6348",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.4f}",
      "note": "A-board rank-20 cutoff speedup.",
      "csv": {
        "file": "leaderboard_distribution.csv",
        "where": {
          "metric": "top20_total"
        },
        "column": "value"
      }
    },
    {
      "id": "bboard_r1_s_total",
      "literal": "164.31",
      "file": "report/sections/01-introduction.tex",
      "fmt": "{:.2f}",
      "note": "Official 50-card hidden B-board final rank 1 s_total (2-decimal official rounding).",
      "csv": {
        "file": "b_board_final.csv",
        "where": {
          "final_rank": "1"
        },
        "column": "s_total"
      }
    },
    {
      "id": "bboard_r1_s_train",
      "literal": "732.64",
      "file": "report/sections/01-introduction.tex",
      "fmt": "{:.2f}",
      "note": "Official 50-card hidden B-board final rank 1 s_train (2-decimal official rounding).",
      "csv": {
        "file": "b_board_final.csv",
        "where": {
          "final_rank": "1"
        },
        "column": "s_train"
      }
    },
    {
      "id": "bboard_r1_s_infer",
      "literal": "36.85",
      "file": "report/sections/01-introduction.tex",
      "fmt": "{:.2f}",
      "note": "Official 50-card hidden B-board final rank 1 s_infer (2-decimal official rounding).",
      "csv": {
        "file": "b_board_final.csv",
        "where": {
          "final_rank": "1"
        },
        "column": "s_infer"
      }
    },
    {
      "id": "bboard_r2_s_total",
      "literal": "158.30",
      "file": "report/sections/01-introduction.tex",
      "fmt": "{:.2f}",
      "note": "Official 50-card hidden B-board final rank 2 s_total (2-decimal official rounding).",
      "csv": {
        "file": "b_board_final.csv",
        "where": {
          "final_rank": "2"
        },
        "column": "s_total"
      }
    },
    {
      "id": "bboard_r2_s_train",
      "literal": "695.71",
      "file": "report/sections/01-introduction.tex",
      "fmt": "{:.2f}",
      "note": "Official 50-card hidden B-board final rank 2 s_train (2-decimal official rounding).",
      "csv": {
        "file": "b_board_final.csv",
        "where": {
          "final_rank": "2"
        },
        "column": "s_train"
      }
    },
    {
      "id": "bboard_r2_s_infer",
      "literal": "36.02",
      "file": "report/sections/01-introduction.tex",
      "fmt": "{:.2f}",
      "note": "Official 50-card hidden B-board final rank 2 s_infer (2-decimal official rounding).",
      "csv": {
        "file": "b_board_final.csv",
        "where": {
          "final_rank": "2"
        },
        "column": "s_infer"
      }
    },
    {
      "id": "bboard_r10_s_total",
      "literal": "130.92",
      "file": "report/sections/01-introduction.tex",
      "fmt": "{:.2f}",
      "note": "Official 50-card hidden B-board final rank 10 s_total (2-decimal official rounding).",
      "csv": {
        "file": "b_board_final.csv",
        "where": {
          "final_rank": "10"
        },
        "column": "s_total"
      }
    },
    {
      "id": "bboard_r19_s_total",
      "literal": "45.66",
      "file": "report/sections/01-introduction.tex",
      "fmt": "{:.2f}",
      "note": "Official 50-card hidden B-board final rank 19 s_total (2-decimal official rounding).",
      "csv": {
        "file": "b_board_final.csv",
        "where": {
          "final_rank": "19"
        },
        "column": "s_total"
      }
    },
    {
      "id": "hw_fp32_4096",
      "literal": "22.74",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "Hardware compute anchor fp32_4096 (TFLOPS; direct measurement).",
      "csv": {
        "file": "hardware_anchors.csv",
        "where": {
          "anchor_id": "fp32_4096"
        },
        "column": "value"
      }
    },
    {
      "id": "hw_fp32_8192",
      "literal": "22.94",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "Hardware compute anchor fp32_8192 (TFLOPS; direct measurement).",
      "csv": {
        "file": "hardware_anchors.csv",
        "where": {
          "anchor_id": "fp32_8192"
        },
        "column": "value"
      }
    },
    {
      "id": "hw_fp16_4096",
      "literal": "311.64",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "Hardware compute anchor fp16_4096 (TFLOPS; direct measurement).",
      "csv": {
        "file": "hardware_anchors.csv",
        "where": {
          "anchor_id": "fp16_4096"
        },
        "column": "value"
      }
    },
    {
      "id": "hw_fp16_8192",
      "literal": "308.29",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "Hardware compute anchor fp16_8192 (TFLOPS; direct measurement).",
      "csv": {
        "file": "hardware_anchors.csv",
        "where": {
          "anchor_id": "fp16_8192"
        },
        "column": "value"
      }
    },
    {
      "id": "hw_sdpa_fp16",
      "literal": "179.7",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.1f}",
      "note": "Hardware compute anchor sdpa_fp16 (TFLOPS; direct measurement).",
      "csv": {
        "file": "hardware_anchors.csv",
        "where": {
          "anchor_id": "sdpa_fp16"
        },
        "column": "value"
      }
    },
    {
      "id": "hw_bs_double_triad",
      "literal": "1366.96",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "Hardware/bandwidth anchor bs_double_triad (Fig. 3 where applicable; marker kind in CSV).",
      "csv": {
        "file": "hardware_anchors.csv",
        "where": {
          "anchor_id": "bs_double_triad"
        },
        "column": "value"
      }
    },
    {
      "id": "hw_affine_0",
      "literal": "1332",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.0f}",
      "note": "Hardware/bandwidth anchor affine_0 (Fig. 3 where applicable; marker kind in CSV).",
      "csv": {
        "file": "hardware_anchors.csv",
        "where": {
          "anchor_id": "affine_0"
        },
        "column": "value"
      }
    },
    {
      "id": "hw_edge_front_bw",
      "literal": "444",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.0f}",
      "note": "Hardware/bandwidth anchor edge_front_bw (Fig. 3 where applicable; marker kind in CSV).",
      "csv": {
        "file": "hardware_anchors.csv",
        "where": {
          "anchor_id": "edge_front_bw"
        },
        "column": "value"
      }
    },
    {
      "id": "hw_add_1024_p50_us",
      "literal": "8.0",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.1f}",
      "note": "Hardware/bandwidth anchor add_1024_p50_us (Fig. 3 where applicable; marker kind in CSV).",
      "csv": {
        "file": "hardware_anchors.csv",
        "where": {
          "anchor_id": "add_1024_p50_us"
        },
        "column": "value"
      }
    },
    {
      "id": "hw_add_1024_p95_us",
      "literal": "8.32",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "Hardware/bandwidth anchor add_1024_p95_us (Fig. 3 where applicable; marker kind in CSV).",
      "csv": {
        "file": "hardware_anchors.csv",
        "where": {
          "anchor_id": "add_1024_p95_us"
        },
        "column": "value"
      }
    },
    {
      "id": "skinny_949818x16x48_fp32_tflops",
      "literal": "2.20",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R6 skinny shape 949818x16x48 fp32_tflops (2*M*K*N/median_ms, 5 warmup, 10 trials).",
      "csv": {
        "file": "skinny_gemm_r6.csv",
        "where": {
          "shape": "949818x16x48"
        },
        "column": "fp32_tflops"
      }
    },
    {
      "id": "skinny_949818x16x48_fp16_tflops",
      "literal": "3.86",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R6 skinny shape 949818x16x48 fp16_tflops (2*M*K*N/median_ms, 5 warmup, 10 trials).",
      "csv": {
        "file": "skinny_gemm_r6.csv",
        "where": {
          "shape": "949818x16x48"
        },
        "column": "fp16_tflops"
      }
    },
    {
      "id": "skinny_16384x96x96_fp32_tflops",
      "literal": "7.39",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R6 skinny shape 16384x96x96 fp32_tflops (2*M*K*N/median_ms, 5 warmup, 10 trials).",
      "csv": {
        "file": "skinny_gemm_r6.csv",
        "where": {
          "shape": "16384x96x96"
        },
        "column": "fp32_tflops"
      }
    },
    {
      "id": "skinny_16384x96x96_fp16_tflops",
      "literal": "11.49",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R6 skinny shape 16384x96x96 fp16_tflops (2*M*K*N/median_ms, 5 warmup, 10 trials).",
      "csv": {
        "file": "skinny_gemm_r6.csv",
        "where": {
          "shape": "16384x96x96"
        },
        "column": "fp16_tflops"
      }
    },
    {
      "id": "skinny_2048x96x96_fp32_tflops",
      "literal": "1.67",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R6 skinny shape 2048x96x96 fp32_tflops (2*M*K*N/median_ms, 5 warmup, 10 trials).",
      "csv": {
        "file": "skinny_gemm_r6.csv",
        "where": {
          "shape": "2048x96x96"
        },
        "column": "fp32_tflops"
      }
    },
    {
      "id": "skinny_2048x96x96_fp16_tflops",
      "literal": "2.18",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R6 skinny shape 2048x96x96 fp16_tflops (2*M*K*N/median_ms, 5 warmup, 10 trials).",
      "csv": {
        "file": "skinny_gemm_r6.csv",
        "where": {
          "shape": "2048x96x96"
        },
        "column": "fp16_tflops"
      }
    },
    {
      "id": "r2_A08-S_fp16_time_over_fp32_time",
      "literal": "1.0593",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.4f}",
      "note": "R2 weighted time ratio A08-S fp16_time_over_fp32_time (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "A08-S"
        },
        "column": "fp16_time_over_fp32_time"
      }
    },
    {
      "id": "r2_A08-S_fp16x6_over_fp32_time_ratio",
      "literal": "27.10",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R2 weighted time ratio A08-S fp16x6_over_fp32_time_ratio (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "A08-S"
        },
        "column": "fp16x6_over_fp32_time_ratio"
      }
    },
    {
      "id": "r2_A08-S_six_fp16_over_fp32_time_ratio",
      "literal": "6.36",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R2 weighted time ratio A08-S six_fp16_over_fp32_time_ratio (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "A08-S"
        },
        "column": "six_fp16_over_fp32_time_ratio"
      }
    },
    {
      "id": "r2_A08-M_fp16_time_over_fp32_time",
      "literal": "1.0873",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.4f}",
      "note": "R2 weighted time ratio A08-M fp16_time_over_fp32_time (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "A08-M"
        },
        "column": "fp16_time_over_fp32_time"
      }
    },
    {
      "id": "r2_A08-M_fp16x6_over_fp32_time_ratio",
      "literal": "20.81",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R2 weighted time ratio A08-M fp16x6_over_fp32_time_ratio (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "A08-M"
        },
        "column": "fp16x6_over_fp32_time_ratio"
      }
    },
    {
      "id": "r2_A08-M_six_fp16_over_fp32_time_ratio",
      "literal": "6.52",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R2 weighted time ratio A08-M six_fp16_over_fp32_time_ratio (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "A08-M"
        },
        "column": "six_fp16_over_fp32_time_ratio"
      }
    },
    {
      "id": "r2_A08-L_fp16_time_over_fp32_time",
      "literal": "0.9017",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.4f}",
      "note": "R2 weighted time ratio A08-L fp16_time_over_fp32_time (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "A08-L"
        },
        "column": "fp16_time_over_fp32_time"
      }
    },
    {
      "id": "r2_A08-L_fp16x6_over_fp32_time_ratio",
      "literal": "11.44",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R2 weighted time ratio A08-L fp16x6_over_fp32_time_ratio (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "A08-L"
        },
        "column": "fp16x6_over_fp32_time_ratio"
      }
    },
    {
      "id": "r2_A08-L_six_fp16_over_fp32_time_ratio",
      "literal": "5.41",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R2 weighted time ratio A08-L six_fp16_over_fp32_time_ratio (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "A08-L"
        },
        "column": "six_fp16_over_fp32_time_ratio"
      }
    },
    {
      "id": "r2_G06-S_fp16_time_over_fp32_time",
      "literal": "1.1553",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.4f}",
      "note": "R2 weighted time ratio G06-S fp16_time_over_fp32_time (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "G06-S"
        },
        "column": "fp16_time_over_fp32_time"
      }
    },
    {
      "id": "r2_G06-S_fp16x6_over_fp32_time_ratio",
      "literal": "28.20",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R2 weighted time ratio G06-S fp16x6_over_fp32_time_ratio (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "G06-S"
        },
        "column": "fp16x6_over_fp32_time_ratio"
      }
    },
    {
      "id": "r2_G06-S_six_fp16_over_fp32_time_ratio",
      "literal": "6.93",
      "file": "report/sections/07-hardware-benchmarking.tex",
      "fmt": "{:.2f}",
      "note": "R2 weighted time ratio G06-S six_fp16_over_fp32_time_ratio (candidate time / FP32 time, not speedup).",
      "csv": {
        "file": "fp16x6_summary.csv",
        "where": {
          "case": "G06-S"
        },
        "column": "six_fp16_over_fp32_time_ratio"
      }
    },
    {
      "id": "neg_N14_metric",
      "literal": "970",
      "file": "report/sections/06-negative-results.tex",
      "fmt": "{:.0f}",
      "note": "Negative result N14 numeric metric from CSV.",
      "csv": {
        "file": "negative_results_selected.csv",
        "where": {
          "neg_id": "N14"
        },
        "column": "metric_value"
      }
    },
    {
      "id": "neg_N15_metric",
      "literal": "1.2",
      "file": "report/sections/06-negative-results.tex",
      "fmt": "{:.1f}",
      "note": "Negative result N15 numeric metric from CSV.",
      "csv": {
        "file": "negative_results_selected.csv",
        "where": {
          "neg_id": "N15"
        },
        "column": "metric_value"
      }
    },
    {
      "id": "neg_N37_metric",
      "literal": "0.067",
      "file": "report/sections/06-negative-results.tex",
      "fmt": "{:.3f}",
      "note": "Negative result N37 numeric metric from CSV.",
      "csv": {
        "file": "negative_results_selected.csv",
        "where": {
          "neg_id": "N37"
        },
        "column": "metric_value"
      }
    },
    {
      "id": "neg_N5_metric",
      "literal": "0.5798",
      "file": "report/sections/06-negative-results.tex",
      "fmt": "{:.4f}",
      "note": "Negative result N5 numeric metric from CSV.",
      "csv": {
        "file": "negative_results_selected.csv",
        "where": {
          "neg_id": "N5"
        },
        "column": "metric_value"
      }
    },
    {
      "id": "neg_N7_metric",
      "literal": "0.6906",
      "file": "report/sections/06-negative-results.tex",
      "fmt": "{:.4f}",
      "note": "Negative result N7 numeric metric from CSV.",
      "csv": {
        "file": "negative_results_selected.csv",
        "where": {
          "neg_id": "N7"
        },
        "column": "metric_value"
      }
    },
    {
      "id": "m1_pool_gib",
      "literal": "1.12",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.2f}",
      "ratio_const": {
        "num": 1205361152,
        "den": 1073741824
      },
      "note": "A01 L1 pool size in GiB = 1,205,361,152 B / 2^30 = 1.12258 GiB rounded to 1.12 GiB (M1 fix; not decimal 1.15 GB)."
    },
    {
      "id": "m3_a08_seed_files_kb",
      "literal": "182.5",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.1f}",
      "ratio_const": {
        "num": 182524,
        "den": 1000
      },
      "note": "A08 AutotuneCache seed cache files total 182,524 B = 182.5 KB decimal (867 cache files, not random seeds; M3)."
    },
    {
      "id": "m2_dev_A08_S",
      "literal": "2.87",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.2f}",
      "self_ratio": {
        "csv": {
          "file": "beyond_boundary_compare.csv",
          "where": {
            "domain": "infer",
            "item": "A08_S"
          }
        },
        "num_col": "v9af_implied_ms",
        "den_col": "baseline_ms",
        "offset": -1,
        "scale": 100
      },
      "note": "M2 implied inference step-time deviation vs baseline for A08_S: (v9af_implied_ms / baseline_ms - 1) * 100 percent."
    },
    {
      "id": "m2_dev_G06_M",
      "literal": "1.81",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.2f}",
      "self_ratio": {
        "csv": {
          "file": "beyond_boundary_compare.csv",
          "where": {
            "domain": "infer",
            "item": "G06_M"
          }
        },
        "num_col": "v9af_implied_ms",
        "den_col": "baseline_ms",
        "offset": -1,
        "scale": 100
      },
      "note": "M2 implied inference step-time deviation vs baseline for G06_M: (v9af_implied_ms / baseline_ms - 1) * 100 percent."
    },
    {
      "id": "m2_dev_A08_L",
      "literal": "-0.96",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.2f}",
      "self_ratio": {
        "csv": {
          "file": "beyond_boundary_compare.csv",
          "where": {
            "domain": "infer",
            "item": "A08_L"
          }
        },
        "num_col": "v9af_implied_ms",
        "den_col": "baseline_ms",
        "offset": -1,
        "scale": 100
      },
      "note": "M2 implied inference step-time deviation vs baseline for A08_L: (v9af_implied_ms / baseline_ms - 1) * 100 percent."
    },
    {
      "id": "m2_dev_A01_S",
      "literal": "0.43",
      "file": "report/sections/03-results.tex",
      "fmt": "{:.2f}",
      "self_ratio": {
        "csv": {
          "file": "beyond_boundary_compare.csv",
          "where": {
            "domain": "infer",
            "item": "A01_S"
          }
        },
        "num_col": "v9af_implied_ms",
        "den_col": "baseline_ms",
        "offset": -1,
        "scale": 100
      },
      "note": "M2 implied inference step-time deviation vs baseline for A01_S: (v9af_implied_ms / baseline_ms - 1) * 100 percent."
    },
    {
      "id": "h2_adopted_fast_guard_wall_base",
      "literal": "4.4417",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "csv": {
        "file": "guard_and_adam_ab.csv",
        "where": {
          "experiment": "fast_guard_a08",
          "wall_base_ms": "4.4417"
        },
        "column": "wall_base_ms"
      },
      "note": "Adopted A08-only h1b_fast_guard wall window time (H2 adoption evidence; slim_guard 3.7705->3.4011 ms not in final)."
    },
    {
      "id": "h2_adopted_fast_guard_wall_opt",
      "literal": "3.9375",
      "file": "report/sections/04-levers.tex",
      "fmt": "{:.4f}",
      "csv": {
        "file": "guard_and_adam_ab.csv",
        "where": {
          "experiment": "fast_guard_a08",
          "wall_opt_ms": "3.9375"
        },
        "column": "wall_opt_ms"
      },
      "note": "Adopted A08-only h1b_fast_guard wall window time (H2 adoption evidence; slim_guard 3.7705->3.4011 ms not in final)."
    }
  ]
}
```
<!-- END NUMBER AUDIT MANIFEST -->
