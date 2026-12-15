# OTOC estimation — BlueQubit Midwest Quantum Hackathon

Classical estimation of out-of-time-order correlators (OTOC(2)) on 4–38 qubit echo circuits
(`U · X_b · U† · Z_q · U · X_b · U†`, then ⟨Z_q⟩). Final score: **2560 / 3000**.
No quantum hardware was used.

| Problem | Method | Score |
|---|---|---|
| S1–S3 | exact statevector (Qiskit Aer) | 300 / 300 |
| G1 | exact, BlueQubit `cpu` | 300 / 300 |
| G2 | MPS, bond dimension 128 | 540 / 600 |
| G3 | Pauli-path GPU, transpilation level 3, tightest accepted threshold | 720 / 800 |
| G4 | Pauli-path GPU, transpilation level 3, threshold 5e-5 (2e-5 on top circuits) | 700 / 1000 |

The full write-up is in [`blog/otoc_hackathon.md`](blog/otoc_hackathon.md); figures are in `blog/figures/`.

## Follow-up: coherent-core simulation

After the hackathon we implemented coherent-core simulation (Bermejo & Cerezo, arXiv:2612.17283) and tested it on the fSim look-alikes. On P4 (30 qubits) it reaches corr² 0.982 on a laptop CPU, against 0.764 for our best GPU Pauli-path run. Write-up: [`blog/ccs_followup.md`](blog/ccs_followup.md).

- `src/ccs.py` — the simulator (moving frame, influence-score core, stochastic bath clusters)
- `src/ccs_bench.py` — sweeps on Y4/P4, e.g. `.venv/bin/python src/ccs_bench.py P4 q=24 H=8`
- `src/ccs_plots.py` — figures in `blog/ccs_figures/`

## Follow-up 2: the full method on Google's Willow circuits (in progress)

We are now rebuilding the paper's full method and running it on the circuits Google released with its Willow OTOC experiment. The method covers coherent contacts, conditional averaging, nested-core control variates, an INT8 C statevector engine, the off-diagonal second-order OTOC and block estimators.

On 40 qubits, second order at a 28-qubit core reaches SNR 6.81 against Google's reference (30 of 50 circuits), close to the paper's 7.28. First order is at 8.09 against the paper's 13.93. Status, results and how to resume: [`docs/willow.md`](docs/willow.md).

- `src/willow_io.py`, `src/willow.py` — safe loader for the release, and the Willow circuits
- `src/ccs_refine.py` — nested-core control variates
- `src/engine/` — C statevector engine (FP32 / INT8 blocks), compiled on first use
- `src/otoc_diag.py` — diagonal part of the second-order OTOC, and a block estimator for first order
- `src/willow_bench.py`, `src/willow_report.py` — resumable runs in `results/willow/`, and their scores
- `src/test_ccs.py` — checks against exact answers

`src/ccs.py` now picks the core with the sum-over-paths rule, which works much better on the Willow circuits. `src/ccs_bench.py` and `src/ccs_plots.py` still use the earlier max-over-paths rule (`core=influence_max`), so the look-alike results and the first follow-up post reproduce as published.

## Layout

- `src/runner.py` — resumable BlueQubit job runner (one result per line in `results/<C>__<tag>.jsonl`)
- `src/adaptive.py` — sequential GPU Pauli-path runner that uses the tightest threshold the server accepts per circuit
- `src/synth.py`, `src/make_synth.py`, `src/make_proxy.py` — look-alike circuit generators (Haar chains, fSim grids, Clifford+Rz grids)
- `src/exact_samples.py`, `src/exact_local.py` — exact reference values with Qiskit Aer
- `src/compare.py`, `src/subcmp.py` — corr² against exact values
- `src/blog_plots.py`, `src/cover.py` — figures for the write-up
- `data/` — sample QASMs, look-alike circuits and exact values
- `results/` — raw job results and logs
- `submissions/` — submitted CSVs

## Setup

```bash
uv venv .venv && uv pip install --python .venv/bin/python bluequbit qiskit qiskit-aer numpy matplotlib
```

Put your BlueQubit API token in `.bq_token` (git-ignored), then for example:

```bash
.venv/bin/python src/adaptive.py "G3:1e-5,2e-5,3e-5,5e-5,1e-4:tl=3"
```
