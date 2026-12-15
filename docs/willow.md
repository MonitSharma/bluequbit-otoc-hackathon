# Coherent-core simulation on Google's Willow OTOC circuits

Status: work in progress (paused 2026-12-15). This note records what is built, what has been measured, and how to resume.

We are reimplementing the full method of Bermejo & Cerezo, "Coherent-core simulation of out-of-time-order correlators" (arXiv:2612.17283), and testing it on the circuits Google released with its Willow OTOC experiment.
- **Phase 1:** the paper's refinements, checked against exact answers.
- **Phase 2:** a fast INT8 blockwise statevector engine.
- **Phase 3:** the paper's 40-, 65- and 95-qubit benchmarks.

The earlier follow-up post, [`blog/ccs_followup.md`](../blog/ccs_followup.md), covers only the basic method on our own fSim look-alike circuits.

## Data

Google's circuits and reference values come from Zenodo record 15640503 (CC-BY-4.0). They are not committed. Download the release and extract it so that `data/willow_raw/OTOC2_circuits/` exists. That folder is git-ignored.

The release ships pickled circuits. `src/willow_io.py` reads them with a restricted unpickler that accepts only an allow-list of classes, so a pickle cannot run arbitrary code.

| Dataset | Qubits | Circuits | Reference used here |
|---|---|---|---|
| `fig4b_18q` … `fig4b_36q` | 18–36 | 50 each | Exact full second-order OTOC, computed here with Aer (27 qubits) |
| `40q_otoc1` | 40 | 50 | Google's exact first-order values |
| `40q_otoc2` | 40 | 50 | Google's off-diagonal reference: full minus the mean over 20 random Pauli pairs |
| `65q_otoc2` | 65 | 50 | Experiment |
| `95q_otoc1` | 95 | 50 | Experiment |

The two 95-qubit folders hold identical circuits and identical experimental data, and the release has no Pauli-averaged 95-qubit reference. The paper's Pauli-averaged 95-qubit rows therefore cannot be checked against this release.

## Code

| File | What it does |
|---|---|
| `src/willow_io.py` | Safe loader for the release: circuits, references, gate matrices |
| `src/willow.py` | `WillowCircuit`: moments, butterflies, probe, Qiskit echo circuits, exact Aer runs |
| `src/ccs.py` | The CCS simulator. Core selection, bath clusters, histories, exact history enumeration, coherent contacts (Krylov compression), conditional averaging (Eq. 18), and the `_Jobs` batching to Aer or the C engine |
| `src/ccs_refine.py` | Nested-core control variates (Eqs. 19–20). β is the pooled within-circuit history covariance over the other circuits (leave one out) |
| `src/engine/` | C statevector engine. Blocks of 32 amplitudes, in complex FP32 or INT8 with one FP32 scale per block. Tiled passes, fused diagonal phases, pthreads. Compiled on first import with `cc`; needs macOS for the Accelerate framework (`backend=aer` works anywhere) |
| `src/otoc_diag.py` | Diagonal part of the second-order OTOC (Eqs. 21–26). Block-coherent Pauli sampling at the cut, then exact `f(R,R')` on the probe's light cone. Also a block estimator for first order in the spirit of Methods E |
| `src/willow_bench.py` | Resumable runner. Writes one line per circuit to `results/willow/<dataset>__<tag>.jsonl` |
| `src/willow_report.py` | SNR, Pearson r and RMSE for every run against its reference. Writes `results/willow/summary.json` |
| `src/test_ccs.py` | Seven checks against exact answers; all pass |

SNR is defined as in the paper and in Google's work: SNR = 1/√(2(1−r)). It is blind to a constant shift or scaling, so the RMSE is also reported.

## Phase 1: refinements, checked on 27 qubits

The setup is 50 `fig4b_27q` circuits with a 21-qubit core, scored against the exact full second-order OTOC. These runs use the **old** core rule (see below); their result files end in `_imax`.

| Variant | Histories | SNR | RMSE | Seconds per circuit |
|---|---|---|---|---|
| Plain | 4 | 12.7 | 1.5e-3 | 0.5 |
| Plain | 16 | 20.3 | 9.3e-4 | 2.0 |
| Plain | 64 | 23.4 | 8.1e-4 | 8.9 |
| Exact sum over all histories | all 128 | 27.2 | 7.1e-4 | 36 |
| Coherent contacts, causal, L=1 | 16 | 16.1 | 1.2e-3 | 4.3 |
| Coherent contacts, causal, L=2 | 64 | 17.1 | 1.1e-3 | 34 |
| **Coherent contacts, connected, L=2** | 64 | **54.8** | **3.7e-4** | 30 |
| Conditional averaging | 16 | 19.6 | 9.6e-4 | 9.4 |
| Bath clusters of up to 4 qubits (others: one cluster) | 16 | 20.0 | 9.7e-4 | 4.7 |

- On 27 qubits, connected coherent contacts are the one refinement that changes the picture. Causal selection makes things worse.
- The paper reaches SNR 81 with two contacts and the whole bath treated exactly.

## Phase 2: the engine

On 40-qubit cores, the C engine agrees with Aer to 2.6e-6 (FP32) and about 1e-5 (INT8).

| Core | Aer | Engine, FP32 | Engine, INT8 |
|---|---|---|---|
| q=24 | 8.0 s | 1.5 s | 1.6 s |
| q=26 | 23.3 s | 6.6 s | 6.7 s |

INT8 uses 2.125 bytes per amplitude, so cores of 31–32 qubits fit in 36 GB. The engine is still compute-bound at about a third of what the chip can do: 12 threads give only 5–7× the speed of one.

## Phase 3: 40 qubits, against the paper's Table I

All runs use 4 bath histories and the new core rule unless noted. The second-order diagonal term uses 4-qubit blocks, a 16,384-string pool, D = 16,384 pairs and two seeds averaged.

| Benchmark | Core | Circuits | SNR | RMSE | Paper |
|---|---|---|---|---|---|
| First order vs exact | q=28 | 50 | 7.71 | 2.52e-4 | — |
| First order vs exact | q=29 | 50 | 8.09 | 2.52e-4 | **13.93** (1.64e-4) |
| First order vs exact, 8 histories | q=29 | 50 | 7.50 | 2.62e-4 | 17.84 at q=30 (1.17e-4) |
| First order, whole bath as one cluster | q=29 | 10 | 8.62 | 1.79e-4 | — |
| First order, connected contacts | q=29 | 10 | 7.06 | 3.53e-4 | — |
| First order, block estimator (no core) | — | 50 | 2.73 | 7.0e-4 | — |
| Second order, off-diagonal vs Google | q=28 | 30 of 50 | 6.81 | 2.38e-3 | **7.28** (2.24e-3) |
| Second order, off-diagonal vs Google | q=29 | not run yet | | | **8.20** (2.06e-3) |

Second order at q=28 is close to the paper's q=28 result. First order is still well short of it.

### What we learned

1. **The core-selection rule was the biggest error.** The paper passes influence between interacting qubits "with a factor of 1/2". We first implemented that as the strongest single path (a max). Read as a sum over all time-ordered paths, weighted by 2^−hops and renormalised after every gate, it gives 3.8× lower RMSE on 40-qubit first order at q=24 (5.1e-3 → 1.35e-3). It also removes a bias that made our second-order values about 1.75× too large. The factor 1/2 beats 0.25, 1 and 2. `select_core(mode="influence")` now uses the sum rule; `mode="influence_max"` keeps the old one.
2. **The diagonal term is noisier than its per-pair error suggests.** On 18 qubits we compared it with a 400-pair twirl average. With our original setting (2-qubit blocks, 2048-string pool) its RMSE is 2.7e-3, and the per-pair standard error badly understates the error between seeds. Blocks of 4 qubits and a larger pool bring it to about 1.3e-3. Blocks of 5 qubits are no better and 20–40× slower. After averaging 6 seeds, about 1.7e-3 of error remains, which is the block approximation itself. On 40 qubits the two seeds differ by only 3e-4 per circuit, small next to the second-order RMSE.
3. **Google's 40-qubit second-order reference is itself noisy.** It uses 20 Pauli pairs that were not released. On 18 qubits, Google's implied diagonal differs from a 400-pair twirl by an RMSE of 4.9e-3. Even the exact off-diagonal value reaches only SNR ≈ 11 against it there.
4. **What limits first order now is systematic error, not history noise.** Two independent batches of 4 histories agree to about 7e-5 on most circuits, but a few circuits swing by 5–6e-4. Going from q=28 to q=29 does not lower the error. Circuits 1, 2 and 4 are off by −2 to −5e-4 in every variant, which points at which qubits are in the core rather than how the bath is sampled.
5. **Connected coherent contacts did not help at 40 qubits,** unlike on 27. They steady the histories, but they twice made individual circuits much worse, and they double the cost. Treating the whole bath as one cluster gave a 17% lower RMSE at no extra cost (10 circuits).

## Resuming

The runs are resumable per circuit. Paused at the time of writing:

```bash
.venv/bin/python src/willow_bench.py 40q_otoc2 ccs q=28 H=4 ids=10-49    # 30 of 50 done
.venv/bin/python src/willow_bench.py 40q_otoc2 ccs q=29 H=4              # about 4 min per circuit
.venv/bin/python src/willow_report.py
```

Still to do:
- **First order:** the one-cluster bath on all 50 circuits at q=29 (`cmax=all`), and a look at core choice for the circuits with persistent error.
- **65 and 95 qubits:** diagonal term, nested control variates, CCS, and the block estimator. These commands are scripted in `willow_bench.py`'s docstring.
- **27 qubits:** rerun the Phase 1 table with the new core rule.

Run the tests with `.venv/bin/python src/test_ccs.py`.

*Paper: P. Bermejo and M. Cerezo, arXiv:2612.17283 (2026). Data: Google Quantum AI, Willow OTOC release, Zenodo 15640503 (CC-BY-4.0). Written with Claude Code.*
