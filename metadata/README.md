# Zenodo Deposit Metadata

`zenodo-metadata.json` in this directory is the deposit metadata for the report and its accompanying source archive. It has the top-level shape `{"metadata": {...}}` and maps one-to-one onto the fields of the Zenodo deposit form.

The four text blocks below are verbatim mirrors of the corresponding JSON fields. A unit test (`tests/test_audit_numbers.py`) asserts that each block equals its JSON field character for character, so this file and the JSON cannot drift apart.

## Title (`metadata.title`)

```text
Optimizing DPA4C on MTT S5000 within PyTorch/torch_musa: Measured Levers, Host-Device Decomposition, and the Operator-Graph Ceiling
```

## Description (`metadata.description`)

```text
This report analyzes framework-level optimization of DPA4C on Moore Threads MTT S5000 GPUs within the standard PyTorch/torch_musa training stack, without hand-written MUSA C++ kernels or a wholesale engine rewrite (the two custom Triton FP64 kernels used for loss fusion are Python/Triton operator-layer components and are scoped explicitly).

We evaluate levers L1-L8 spanning training and inference (with L5 an inference capture lever evaluated and left unintegrated): static pool residency and composition, preload overlap, guard fast paths (an A08-only fast guard adopted, while A01 and G06 keep the official guard), EnergyLoss fusion, Inductor tiling, and offline kernel-coordinate tuning with pre-seeded AutotuneCache entries; an exact ATen/Triton launch-count bridge reconciling closure and whole-step calibers; a 19-arm payload matrix separating solo effects from incremental composition and compile-time costs; and a matched host-device decomposition showing why near-parity inference speedup masks host launch elimination offset by capture infeasibility and graph-launch economics.

Across 142 public A-board entries our final submission (173827) attains S_total=2.9060, S_train=8.4757, S_infer=0.9964, and application score 95.2102 (A-board rank 95, application rank 40). On the official revised 50-card hidden B-board, 19 compliant entries remain after organizer disqualification of two accounts for cross-account submission reuse; first and second places reach S_total 164.31 and 158.30 via custom-engine kernel and memory-residency mechanisms outside the standard PyTorch operator graph. We formalize the operator-graph ceiling as an engineering soft ceiling of the standard operator/capture stack, not a hardware physical limit, and reconcile microbenchmark throughput and bandwidth anchors against stack-floor interpretations.

The deposit contains the compiled report PDF (CC BY 4.0) and the accompanying source archive containing LaTeX/TikZ sources, three vector PDF figures with scripts, 28 curated CSV tables, provenance and number-reconciliation ledgers, standard-library audit and public-safety scripts, unit tests, and a build script that reproduces the upload package. Code and data for this report are contained in the accompanying source archive of this Zenodo record. Python scripts, the Makefile, and requirements files are under the MIT License; report text, LaTeX/TikZ sources, figures, curated data, and documentation are under CC BY 4.0. The author also acknowledges sustained technical collaboration and report-preparation support from Mia, an AI software engineering agent based on Kimi models (Moonshot AI) operating in OpenCode/OpenChamber.
```

## Keywords (`metadata.keywords`, 11 entries, one per line)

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

## Additional notes (`metadata.notes`)

```text
Drafting, measurement audit, data reconciliation, and figure pipeline support by Mia (AI software engineering agent, Kimi models via OpenCode/OpenChamber), in collaboration with the author. All measurements and conclusions were reviewed and verified by the author.
```

## Related identifier

`metadata.related_identifiers` currently holds a single entry that points to the public MIT-licensed upstream reference engine (`https://github.com/lhhhappy/dpa4c-mtt-s5000`, commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0`), cited as related work. A related identifier for this repository will be added to the deposit metadata after that repository is published.

## Availability

The report, README, and metadata point readers to the accompanying source archive of this Zenodo record for code and curated data. The same sources are published in the public repository linked from that record.
