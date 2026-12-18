# OTOC

**How much of a scrambling quantum circuit do you need to simulate to predict its out-of-time-order correlator?**

Out-of-time-order correlators (OTOCs) measure how a small disturbance on one qubit spreads through a many-body quantum system. They are the observable in Google's *Quantum Echoes* experiment on the Willow chip, on 40, 65 and 95 qubits, where exact simulation quickly runs out of reach.

This is an ongoing research project on estimating OTOCs with classical simulation: which methods work, when they fail, and how to tell the difference without knowing the answer. No quantum hardware is used. Everything current runs on a laptop.

![40-qubit Willow circuits: predictions against references](docs/figures/01_40q_profiles.png)

## Where it stands

The current work rebuilds **coherent-core simulation** (CCS; Bermejo & Cerezo, [arXiv:2612.17283](https://arxiv.org/abs/2612.17283)) and tests it on the circuits Google released. CCS keeps 20–30 well-chosen qubits fully quantum and replaces the rest with a sampled classical bath.

| 40-qubit Willow circuits | This work | Paper |
|---|---|---|
| First order, against exact values (29-qubit core, 50 circuits) | SNR 8.09, RMSE 2.5e-4 | SNR 13.93, RMSE 1.6e-4 |
| Second order, off-diagonal, against Google's classical reference (28-qubit core) | SNR 5.51, RMSE 2.5e-3 (50 circuits) | SNR 7.28, RMSE 2.2e-3 (50 circuits) |

On 27 qubits we now match the paper (below). At 40 qubits second order is within 13% of the paper's error, though its SNR is lower; first order is not there yet. The 65- and 95-qubit benchmarks have not been run. SNR = 1/√(2(1−r)), where r is the Pearson correlation across circuits.

**Findings so far**

- **Which qubits stay quantum matters as much as how many.** Scoring qubits by a sum over all time-ordered paths, instead of the strongest single path, cuts the 40-qubit first-order RMSE about 5× at the same core size. The gain is specific to the Willow circuits so far: on our own 25- and 30-qubit grids the two rules are about level.
- **The classical bath is worth having, but it is an approximation.** More samples stop helping early. After that, the remaining error comes from the approximation itself.
- **On 27 qubits we reproduce the paper's best result.** Two coherent core–bath contacts with an exact sum over histories give SNR 80.0 and RMSE 2.4e-4, against the paper's 81.0 and 2.3e-4.
- **Refinements don't always transfer.** The same contacts have not helped on 40 qubits so far.

Full results, caveats and what is next: **[docs/willow.md](docs/willow.md)**.

## Write-ups

1. [Simulating quantum chaos without a quantum computer](blog/otoc_hackathon.md): matrix product states and Pauli-path propagation on 30–38 qubit circuits, and how to calibrate a simulator when you can't see the answer.
2. [Simulating 30 qubits by keeping only 24 of them quantum](blog/ccs_followup.md): a first, minimal CCS on circuits with known answers. On a 30-qubit fSim grid it reaches corr² 0.98, against 0.76 for our best GPU Pauli-path run.
3. [CCS on Google's Willow circuits](docs/willow.md): the fuller method, in progress.

## Code

**Coherent-core simulation**

| File | What it does |
|---|---|
| `src/ccs.py` | The simulator: moving frame, core selection, bath clusters, sampled histories, coherent contacts, conditional averaging |
| `src/ccs_refine.py` | Nested-core control variates |
| `src/engine/` | C statevector engine with FP32 or blockwise INT8 storage |
| `src/otoc_diag.py` | Diagonal part of the second-order OTOC, and a first-order block estimator |
| `src/test_ccs.py` | Seven checks against exact answers (the last needs Google's data) |

**Benchmarks**

| File | What it does |
|---|---|
| `src/willow_io.py`, `src/willow.py` | Safe loader for Google's release, and the Willow circuits |
| `src/willow_bench.py`, `src/willow_report.py`, `src/willow_plots.py` | Resumable runs, scores and figures |
| `src/ccs_bench.py`, `src/ccs_plots.py` | CCS on our own 25- and 30-qubit fSim grids (write-up 2) |

**Pauli-path and MPS study (write-up 1)**

| File | What it does |
|---|---|
| `src/runner.py`, `src/adaptive.py` | Resumable BlueQubit job runners |
| `src/synth.py`, `src/make_synth.py`, `src/make_proxy.py` | Test-circuit generators |
| `src/exact_samples.py`, `src/exact_local.py`, `src/compare.py`, `src/subcmp.py` | Exact values and comparisons |
| `src/blog_plots.py`, `src/cover.py` | Figures |

`data/` holds circuits and exact values, `results/` one JSON line per simulated circuit, and `submissions/` the original hackathon entries.

## Getting started

```bash
uv venv .venv && uv pip install --python .venv/bin/python qiskit qiskit-aer numpy scipy matplotlib bluequbit
```

Check the simulator against exact answers, then run it on a 25-qubit grid:

```bash
.venv/bin/python src/test_ccs.py
```
```bash
.venv/bin/python src/ccs_bench.py Y4 q=16 H=8 core=influence
```

- The C engine compiles on first use and needs macOS on Apple silicon. Elsewhere, pass `backend=aer` to `willow_bench.py`.
- The Willow runs need Google's data release; see [docs/willow.md](docs/willow.md#data).
- `bluequbit` and an API token in `.bq_token` (git-ignored) are only needed for the cloud jobs of write-up 1.

## Origin

The project began at the BlueQubit Midwest Quantum Hackathon in November 2026, which asked for OTOCs of 4–38 qubit circuits. Our entry scored 2560 of 3000 using exact simulation, MPS and GPU Pauli-path propagation. The hardest problem there, Google-style fSim grids, is what led to the current work.

## Credits

- **Method:** P. Bermejo and M. Cerezo, "Coherent-core simulation of out-of-time-order correlators", arXiv:2612.17283 (2026). This is an independent reimplementation.
- **Circuits and reference values:** Google Quantum AI, Zenodo record 15640503 (CC-BY-4.0).
- The code was written together with an AI coding assistant (Claude Code).
