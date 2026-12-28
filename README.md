# Optimizing DPA4C on MTT S5000 within PyTorch/torch_musa: Measured Levers, Host-Device Decomposition, and the Operator-Graph Ceiling

English | [Chinese (Simplified)](README.zh.md)

**Author:** Yixiang Zhang  
**License:** Python scripts, the Makefile, and requirements files are under the MIT License; report text, LaTeX/TikZ sources, figures, curated data, and documentation are under CC BY 4.0. Full texts: [LICENSE-MIT](LICENSE-MIT) and [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0); complete file map in [LICENSE](LICENSE) and [Licensing](#licensing) below.

## Overview

This repository accompanies the technical report of the same title. It studies **framework-level** optimization of DPA4C on Moore Threads MTT S5000 GPUs within the standard **PyTorch / `torch_musa`** training stack, and explains the resulting **operator–graph ceiling** using measured launch, timing, precision, and bandwidth evidence.

Scope boundaries stated explicitly in the report:

- Levers L1–L8 (spanning training and inference, with L5 an inference graph-capture lever evaluated and left unintegrated) operate inside PyTorch / `torch_musa` graph capture, AOTInductor, Inductor configuration, static-pool residency, and Python orchestration. There are **no hand-written `.mu` or MUSA C++ kernels** and no whole-engine rewrite. The only custom kernels in the integrated stack are **two Triton FP64 kernels** used by `EnergyLoss` fusion (L6) inside an `autograd.Function`; these are Python/Triton operator-layer components, not handwritten MUSA C++ kernels.
- The **operator–graph ceiling** is an **engineering soft ceiling** of the standard operator and graph-capture stack on this hardware/software stack, not a physical hardware limit and not "Python hitting a hard wall". Section 8 contrasts it with an external public reference (`https://github.com/lhhhappy/dpa4c-mtt-s5000` at commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0`, MIT license) that bypasses muBLAS and operator-graph residency assumptions. No third-party `.mu` source code is redistributed here.

Final adoption of the levers: L1 pool+X7 stack (L2 overlaps L1 and is not stacked), an **A08-only guard fast path** from the L3 family (`h1b_fast_guard`, default on A08; A01 and G06 keep the official guard), L6 loss fusion on all tasks, L7 Inductor tiling on A01/G06, and L8 offline tuning seeds on G06. L4, L5, and L3's early pre-stamp `slim_guard` variant were not adopted.

### Headline official results

- Final eligible A-board submission `173827` (`v9af`): `S_total = 2.9060`, `S_train = 8.4757`, `S_infer = 0.9964`, application score `95.2102` (`95.5339 / 90.0967 / 100.0` on A01/A08/G06); A-board rank `95/142`, application rank `40/142`.
- Revised official 50-card hidden B-board (organizer final report, 2026-12-24): **19 compliant entries** after two accounts were disqualified by the organizer for cross-account submission reuse (the official report does not name them, and this report does not infer names). First and second compliant entries score `164.31` (`train 732.64 / infer 36.85`) and `158.30` (`train 695.71 / infer 36.02`).

## Repository layout

| Path | Contents |
|---|---|
| `report/` | LaTeX report (`main.tex`, `preamble.tex`, `sections/01`–`10`, `appendix.tex`, verified `references.bib`) |
| `report.pdf` | Compiled report PDF (tracked in version control; `make report` regenerates it from `report/main.tex`) |
| `diagrams/our_stack.tex` | Native TikZ architecture diagram (`Diagram 1`, pure text labels, no formulas) |
| `figures/` | Three 6.3-inch vector PDF figures (`fig1_host_device_capture.pdf`, `fig2_lever_effects.pdf`, `fig3_hardware_anchors.pdf`), 300 dpi PNGs, and Python scripts under `figures/scripts/` |
| `data/` | 28 curated CSV tables plus `data/provenance.md` documenting every field, unit, sample size `n`, uncertainty/interval type, evidence tier, and source experiment/report |
| `number_audit.md` | Human-readable reconciliation policy, exhibit mapping, and machine-checked JSON manifest |
| `scripts/` | `audit_numbers.py` (numerical reconciliation), `check_public_safety.py` (public-safety scanner: internal paths, tokens, free-mail addresses, and CJK ideographs, with `README.zh.md` the only CJK-permitted file), `build_zenodo_package.py` (Zenodo upload builder) |
| `tests/` | Standard-library `unittest` positive and tempfile-mutation negative tests |
| `metadata/` | `zenodo-metadata.json` (Zenodo deposit API format), `metadata/README.md` (field mirror of that JSON: its four text blocks are asserted byte-identical to the corresponding JSON fields by a unit test) |
| `Makefile`, `requirements.txt` | Reproduction commands and Python plotting dependency (`matplotlib`) |

## Quick start

Python 3.10+ is recommended. Only `matplotlib` is needed to regenerate figures; the audit, safety, packaging, and test scripts use only the Python standard library. Building the report PDF requires a TeX Live installation with `latexmk`, `biber`, `lmodern`, `biblatex`, `siunitx`, `tikz`, `booktabs`, and `tabularx`.

```bash
# Optional: install plotting dependency to regenerate figures
python3 -m pip install -r requirements.txt

# 1. Regenerate the three vector PDF figures and 300 dpi PNGs from data/*.csv
make figures

# 2. Run numerical reconciliation and public-safety checks
make audit
# Equivalent to:
#   python3 scripts/audit_numbers.py
#   python3 scripts/check_public_safety.py

# 3. Run unit tests (positive cases plus CSV, LaTeX, and safety tampering cases)
make test

# 4. Build the report PDF cleanly and copy it to root report.pdf
make clean && make report

# 5. Build the Zenodo upload bundle (PDF + source ZIP)
python3 scripts/build_zenodo_package.py --out dist/zenodo
```

`report.pdf` and `figures/*.pdf` are committed on purpose so that readers and the number audit can inspect the exact compiled artifacts without running LaTeX first. Figure scripts are not given LaTeX `width=` scaling: each PDF MediaBox is already `6.3` inches wide, and `scripts/audit_numbers.py` verifies the MediaBox dimensions directly.

## Reproducibility boundary: offline checks vs. GPU re-measurement

Two different levels of reproducibility are separated strictly throughout this repository:

1. **Offline redraw and numerical reconciliation (runs on any CPU machine without a GPU or network access).**
   - `figures/scripts/make_all_figures.py` reads only `data/` and redraws all three figures. It embeds no experimental measurement arrays.
   - `scripts/audit_numbers.py` verifies three layers: (a) figure loading functions return exactly what independent CSV reads produce, (b) every literal in the `number_audit.md` manifest equals its formatted CSV-derived value and appears with numeric token boundaries in the specified `.tex` file, and (c) cross-file and algebraic identities hold (geometric means and square-root scores within half-ULP rounding bounds, leaderboard bins/medians/ranks recomputed from 142 rows, launch-count bridges, payload ratios and Appendix table rows, L8 sandwich ratios, `2*M*K*N/t` GEMM rates, full SHA-256 digests, and provenance coverage).
2. **GPU measurement re-execution (requires an official MTT S5000 environment).**
   - The GPU numbers in `data/` were measured on Moore Threads MTT S5000 cards inside the locked official competition container image under the official protocol (training window `(6000, 12000]`, paired AB/BA rounds, pre-registered four-layer inference gates, and official calibration constants). They cannot be re-measured by CPU scripts here.
   - Evidence tiers are labeled per row and never conflated: **primary** values come from retained run JSON or retained primary experiment/archived reports; **secondary compilation** values (marked `Sec.` in tables and `*` in Fig. 2) are as archived in the project tuning handbook where the original per-run worktree directories were later cleaned up. See `data/provenance.md` for the exact tier of every CSV.

## Code and data availability

All LaTeX and TikZ sources, figure-generation scripts, curated CSV datasets, provenance documentation, and audit/test scripts for this work are provided in **the accompanying source archive of this Zenodo record** (`DPA4C_S5000_PyTorch_Source.zip`) and in this repository. The compiled report PDF is provided alongside it in the same Zenodo record (`Zhang_DPA4C_S5000_PyTorch_Report.pdf`).

External materials referenced (not redistributed here):

- Public upstream reference engine `dpa4c-mtt-s5000`: `https://github.com/lhhhappy/dpa4c-mtt-s5000` (commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0`, MIT license).
- Official competition task specification, timing configuration, and final report released by the organizer (referenced by title and SHA-256 digest in `report/references.bib` and `data/source_hashes.csv`; official PDF and JPG files are not bundled).

## Licensing

Canonical rule (identical to `LICENSE`, `report/main.tex`, and `metadata/zenodo-metadata.json` description): Python scripts, the Makefile, and requirements files are under the MIT License; report text, LaTeX/TikZ sources, figures, curated data, and documentation are under CC BY 4.0.

| License | Files covered | Full text |
|---|---|---|
| **MIT License** | Python scripts (`figures/scripts/*.py`, `scripts/*.py`, `tests/*.py`), build/config files (`Makefile`, `.gitignore`), and dependency lists (`requirements.txt`, `figures/scripts/requirements.txt`) | [`LICENSE-MIT`](LICENSE-MIT) |
| **CC BY 4.0** | Report prose/tables and LaTeX sources (`report/**/*.tex`), bibliography data (`report/references.bib`), TikZ typesetting source (`diagrams/our_stack.tex`), compiled report PDF, figures (`figures/*.pdf`, `figures/*.png`), curated CSV data (`data/*.csv`), metadata (`metadata/zenodo-metadata.json`), and documentation (`README.md`, `README.zh.md`, `metadata/README.md`, `data/provenance.md`, `number_audit.md`) | [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) |

## Acknowledgments

The author gratefully acknowledges sustained technical collaboration with Mia, an AI software engineering agent based on Kimi models (Moonshot AI) and operating in the OpenCode/OpenChamber environment, in both the underlying engineering investigation and the preparation of this report. Mia's contributions included performance bottleneck diagnosis, code and measurement auditing, data extraction and numerical reconciliation, figure pipeline construction, and LaTeX drafting. The human author reviewed and verified all measurements, claims, and interpretations, and takes full responsibility for the content and conclusions of this report.
