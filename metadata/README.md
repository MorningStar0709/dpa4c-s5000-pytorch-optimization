# Zenodo Deposit Metadata

This directory holds the Zenodo deposit metadata drafts for the two linked records of this work, using the same top-level `{"metadata": {...}}` shape:

- `zenodo-metadata.json`: metadata for the **report record** (version DOI `10.5281/zenodo.25711200`, concept DOI `10.5281/zenodo.25711199`), mapping one-to-one onto the legacy Zenodo deposit fields. The report deposit contains the compiled report PDF and the report source archive built by `scripts/build_zenodo_package.py`.
- `software-zenodo-metadata.json`: metadata draft for the **code Software record** (concept DOI `10.5281/zenodo.25712439`, reserved version DOI `10.5281/zenodo.25712440`), used to fill the Zenodo Software draft form. It sets `upload_type` to `"software"` (legacy deposit API field) and also states `"resource_type": "software"` for the general type (`Software`), `license` to `"mit"`, and `version` to `"v9af"`. The upload files for that record are the code Software ZIP built by `scripts/build_code_package.py` and the compiled report PDF (`report.pdf`, uploaded as `Zhang_DPA4C_S5000_PyTorch_Report.pdf`).

## Report metadata mirror (`zenodo-metadata.json`)

The four text blocks below are verbatim mirrors of the corresponding `metadata` fields of `zenodo-metadata.json`. A unit test (`tests/test_audit_numbers.py`) asserts that each block equals its JSON field character for character, so this file and the JSON cannot drift apart.

### Title (`metadata.title`)

```text
Optimizing DPA4C on MTT S5000 within PyTorch/torch_musa: Measured Levers, Host-Device Decomposition, and the Operator-Graph Ceiling
```

### Description (`metadata.description`)

```text
This report analyzes framework-level optimization of DPA4C on Moore Threads MTT S5000 GPUs within the standard PyTorch/torch_musa training stack, without hand-written MUSA C++ kernels or a wholesale engine rewrite (the two custom Triton FP64 kernels used for loss fusion are Python/Triton operator-layer components and are scoped explicitly).

We evaluate levers L1-L8 spanning training and inference (with L5 an inference capture lever evaluated and left unintegrated): static pool residency and composition, preload overlap, guard fast paths (an A08-only fast guard adopted, while A01 and G06 keep the official guard), EnergyLoss fusion, Inductor tiling, and offline kernel-coordinate tuning with pre-seeded AutotuneCache entries; an exact ATen/Triton launch-count bridge reconciling closure and whole-step calibers; a 19-arm payload matrix separating solo effects from incremental composition and compile-time costs; and a matched host-device decomposition showing why near-parity inference speedup masks host launch elimination offset by capture infeasibility and graph-launch economics.

Across 142 public A-board entries our final submission (173827) attains S_total=2.9060, S_train=8.4757, S_infer=0.9964, and application score 95.2102 (A-board rank 95, application rank 40). On the official revised 50-card hidden B-board, 19 compliant entries remain after organizer disqualification of two accounts for cross-account submission reuse; first and second places reach S_total 164.31 and 158.30 via custom-engine kernel and memory-residency mechanisms outside the standard PyTorch operator graph. We formalize the operator-graph ceiling as an engineering soft ceiling of the standard operator/capture stack, not a hardware physical limit, and reconcile microbenchmark throughput and bandwidth anchors against stack-floor interpretations.

The deposit contains the compiled report PDF (CC BY 4.0) and the accompanying source archive containing LaTeX/TikZ sources, three vector PDF figures with scripts, 28 curated CSV tables, provenance and number-reconciliation ledgers, standard-library audit and public-safety scripts, unit tests, and a build script that reproduces the upload package. Curated report data and report-side scripts are contained in the accompanying source archive of this Zenodo record; the complete v9af implementation code (attempt 173827) is published in the companion GitHub repository (https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization) and its Zenodo Software record (https://doi.org/10.5281/zenodo.25712439). Python scripts, the Makefile, and requirements files are under the MIT License; report text, LaTeX/TikZ sources, figures, curated data, and documentation are under CC BY 4.0. The author also acknowledges sustained technical collaboration and report-preparation support from Mia, an AI software engineering agent based on Kimi models (Moonshot AI) operating in OpenCode/OpenChamber.
```

### Keywords (`metadata.keywords`, 11 entries, one per line)

```text
DPA4C
deep potential
MTT S5000
torch_musa
PyTorch
MUSA graph capture
Triton
Inductor
kernel launch overhead
operator-graph ceiling
performance portability
```

### Additional notes (`metadata.notes`)

```text
Drafting, measurement audit, data reconciliation, and figure pipeline support by Mia (AI software engineering agent, Kimi models via OpenCode/OpenChamber), in collaboration with the author. All measurements and conclusions were reviewed and verified by the author.
```

## Related identifiers (finalized mutual links)

`zenodo-metadata.json` (`metadata.related_identifiers`) has finalized its three related identifiers in present tense — none remains pending publication:

1. `references` -> `https://github.com/lhhhappy/dpa4c-mtt-s5000` (`resource_type: "software"`): the external MIT-licensed reference engine cited for mechanism comparison (commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0`), not vendored here.
2. `isSupplementTo` -> `https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization` (`resource_type: "software"`): the public GitHub repository hosting this implementation code, report sources, tests, and provenance ledgers.
3. `isSupplementTo` -> `https://doi.org/10.5281/zenodo.25712439` (`resource_type: "software"`): the code Software concept DOI on Zenodo, which resolves to the latest published code Software version.

`software-zenodo-metadata.json` (`metadata.related_identifiers`) reciprocates with three links: `isSupplementTo` to the GitHub repository above, `isDocumentedBy` to the report version DOI `https://doi.org/10.5281/zenodo.25711200` (`resource_type: "publication"`), and `references` to `https://github.com/lhhhappy/dpa4c-mtt-s5000` (`resource_type: "software"`).

## Availability

The report PDF and report source archive (`DPA4C_S5000_PyTorch_Source.zip`) are deposited in the Zenodo report record (`10.5281/zenodo.25711200`) and are also in this GitHub repository (`report.pdf` and `report/`). The v9af implementation code archive (built by `scripts/build_code_package.py` under top directory `DPA4C_S5000_v9af_Code/`, containing `train/`, `infer/predict.sh`, `image/`, self-contained `tests/` without `test_audit_numbers.py`, `scripts/`, `provenance/`, `metadata/`, root docs/licenses/`Makefile`, and a `SHA256SUMS` manifest listing every other member relative to `DPA4C_S5000_v9af_Code/`) and a second copy of the report PDF are deposited in the companion Zenodo Software record (concept DOI `10.5281/zenodo.25712439`) and are also in the GitHub repository. Inside an unpacked code archive root, `sha256sum -c SHA256SUMS` and `python3 -B -m unittest discover -s tests -t .` (or `make test`) run self-contained; report number auditing (`audit_numbers.py`) runs in the full GitHub checkout or report source archive where `data/` is present.
