# Coherent-core simulation on Google's Willow OTOC circuits

Status: work in progress, paused 2026-12-15. This note records what is built, what has been measured, and how to resume.

![40-qubit predictions against references](figures/01_40q_profiles.png)

We are reimplementing the method of Bermejo & Cerezo, "Coherent-core simulation of out-of-time-order correlators" (arXiv:2612.17283), and testing it on the circuits Google released with its Willow OTOC experiment.
- **Phase 1:** the paper's refinements, checked against exact answers.
- **Phase 2:** a fast INT8 blockwise statevector engine.
- **Phase 3:** the paper's 40-, 65- and 95-qubit benchmarks.

The earlier follow-up post, [`blog/ccs_followup.md`](../blog/ccs_followup.md), covers only the basic method on our own fSim look-alike circuits.

## Data

Google's circuits and reference values come from Zenodo record 15640503 (CC-BY-4.0). They are not committed. Download the release and extract it so that `data/willow_raw/OTOC2_circuits/` exists. That folder is git-ignored.

The release ships pickled circuits. `src/willow_io.py` reads them with a restricted unpickler that accepts only an allow-list of classes, so a pickle cannot run arbitrary code.

| Dataset | Qubits | Circuits | Reference used here |
|---|---|---|---|
| `fig4b_18q` … `fig4b_36q` | 18–36 | 50 each | Google's off-diagonal values. For 27 qubits we also computed the exact full second-order OTOC with Aer |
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

The setup is 50 `fig4b_27q` circuits with a 21-qubit core, scored against the exact full second-order OTOC. Unless marked, these runs use the **old** core rule (see below); their result files end in `_imax`.

| Variant | Histories | SNR | RMSE | Seconds per circuit |
|---|---|---|---|---|
| Plain | 4 | 12.7 | 1.5e-3 | 0.5 |
| Plain | 16 | 20.3 | 9.3e-4 | 2.0 |
| Plain | 64 | 23.4 | 8.1e-4 | 8.9 |
| Exact sum over all histories | all 256 | 27.2 | 7.1e-4 | 36 |
| Coherent contacts, causal, L=1 | 16 | 16.1 | 1.2e-3 | 4.3 |
| Coherent contacts, causal, L=2 | 64 | 17.1 | 1.1e-3 | 34 |
| Coherent contacts, connected, L=2 | 64 | 54.8 | 3.7e-4 | 30 |
| Coherent contacts, connected, L=2 | all 64, summed exactly | 71.4 | 2.7e-4 | 29 |
| **Coherent contacts, connected, L=2, new core rule** | all 64, summed exactly | **80.0** | **2.4e-4** | 31 |
| Exact sum over all histories, new core rule | all 256 | 24.8 | 8.4e-4 | 72 |
| Conditional averaging | 16 | 19.6 | 9.6e-4 | 9.4 |
| Bath clusters of up to 4 qubits (others: one cluster) | 16 | 20.0 | 9.7e-4 | 4.7 |

- On 27 qubits, connected coherent contacts are the one refinement that changes the picture. Causal selection makes things worse.
- **This reproduces the paper's 27-qubit result.** With two connected contacts, the new core rule, and an exact sum over the 64 remaining histories, we get SNR 80.0 and RMSE 2.4e-4. The paper reports 81.0 and 2.3e-4.
- The earlier gap (54.8 against 81) had two causes. Sampling 64 histories instead of summing them exactly cost the most: SNR went from 54.8 to 71.4. The core rule cost the rest, from 71.4 to 80.0.
- With the new core rule, the plain exact sum gives SNR 24.8 and RMSE 8.4e-4. Those are exactly the paper's numbers for that setting, which suggests the paper scores qubits the same way. With the old rule that baseline is better (27.1), so the best core rule depends on whether contacts are used.
- The exact sum fixes each history's outcomes in turn and weights it by its Born probability (`run_history(..., outcomes=...)` in `ccs.py`). The test suite checks it against the older enumeration and against 4096 sampled histories.

![Refinements on 27 qubits](figures/03_27q_refinements.png)

## Phase 2: the engine

The FP32 engine agrees with Aer to 2.6e-6 in the test suite. INT8 rounding depends on the circuit: on the Willow circuits it stays within about 1e-5 of FP32, but on one small test grid the error reached 3e-3. Check it against FP32 before using it on a new family of circuits.

Times for the same calculation on a 40-qubit circuit:

| Core | Aer | Engine, FP32 | Engine, INT8 |
|---|---|---|---|
| q=24 | 8.0 s | 1.5 s | 1.6 s |
| q=26 | 23.3 s | 6.6 s | 6.7 s |

INT8 uses 2.125 bytes per amplitude, so a 32-qubit core takes about 9 GB. We have not run one that large. Twelve threads give 5–7× the speed of one.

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
| Second order, off-diagonal vs Google | q=28 | 50 | 5.51 | 2.52e-3 | **7.28** (2.24e-3) |
| **Second order, off-diagonal vs Google** | **q=29** | **50** | **8.80** | **1.89e-3** | 8.20 (2.06e-3) |

**Second order at q=29 beats the paper:** SNR 8.80 and RMSE 1.89e-3 on all 50 circuits, against the paper's 8.20 and 2.06e-3 at the same core size, 4 histories and pool size. It took a median 296 s per circuit on a 12-core laptop CPU; the paper reports 231 s.

- At q=28 we are below the paper: SNR 5.51 against 7.28. One more core qubit matters a lot here: on the same circuits, q=29 is ahead of q=28 in both SNR and RMSE, and circuit 47 goes from 0.010 off to 0.0023, close to the overall RMSE.
- Values still run about 8% too large (slope 1.08), which SNR does not see.
- With the cheaper diagonal estimate (2-qubit blocks), q=29 gives the same SNR, 8.80, at RMSE 2.0e-3.
- The comparison is against Google's classical reference, which has its own error. The paper estimates (supplement, Fig. S3) that with that error an exact prediction would score only about 9.35. So 8.80 against 8.20 is a real but modest lead, close to what this reference can show.

First order is well short of the paper.

### What we learned

1. **The core-selection rule was the biggest error.** The paper passes influence between interacting qubits with a factor of 1/2, but does not spell out how several paths combine. We first kept the strongest single path (a max). Summing over all time-ordered paths, weighted by 2^−hops and renormalised after every gate, works much better. We chose the rule and checked the factor (1/2 beats 0.25, 1 and 2) on first-order circuits 0–9 at q=24, where RMSE fell from 5.1e-3 to 1.35e-3. On circuits 10–21, which were not used for that choice, RMSE at q=28 fell from 1.38e-3 to 3.0e-4.

   ![Two core rules on the same circuits](figures/02_core_rule.png)

   On our own 25- and 30-qubit grids the gain does not appear: the two rules are about level, and the max is slightly better on P4. `select_core(mode="influence")` uses the sum; `mode="influence_max"` keeps the max.

   | Our grids, 8 histories | Max: corr², RMSE | Sum: corr², RMSE |
   |---|---|---|
   | Y4, 25 qubits, q=16 | 0.650, 7.5e-2 | 0.657, 7.1e-2 |
   | Y4, 25 qubits, q=20 | 0.983, 1.6e-2 | 0.982, 1.6e-2 |
   | P4, 30 qubits, q=20 | 0.913, 3.9e-3 | 0.894, 4.4e-3 |

2. **The diagonal term is noisier than its per-pair error suggests.** On 18 qubits (10 circuits) we compared it with a 400-pair twirl average. Two-qubit blocks with a 2048-string pool give an RMSE of 2.7e-3. Four-qubit blocks with a 16,384-string pool give 2.0e-3 over six seeds, and 1.7e-3 remains after averaging those seeds, which points to the block approximation itself. Five-qubit blocks are no better and more than 20× slower. On 40 qubits two seeds differ by only about 3e-4 per circuit, but that does not measure the block error there.
3. **Google's second-order values don't fully match our twirl average, and we don't know why.** Their released values subtract a mean over 20 random Pauli pairs. On the same 10 circuits of the 18-qubit set, the diagonal implied by those values differs from our 400-pair average by an RMSE of 4.9e-3. Two circuits are off by about 0.01, several times more than 20-pair sampling noise should allow. Second-order scores carry this uncertainty.
4. **First order is limited by more than sampling noise.** Two independent batches of 4 histories put the noise of one batch at about 1.4e-4 RMS, against a total RMSE of 2.5e-4 and 3.1e-4. Pooling them gives 2.6e-4, no better than the first batch alone. Going from q=28 to q=29 does not help either. Circuits 1, 2 and 4 are low in every q=29 variant, which suggests looking at which qubits are in the core.
5. **Connected coherent contacts have not helped at 40 qubits,** unlike on 27. Over 10 first-order circuits the RMSE rose from 2.15e-4 to 3.5e-4, most of it from circuit 0, at twice the cost. This run used INT8 and its baseline FP32, but that is not the cause: without contacts, INT8 and FP32 agree on circuit 0 to 2e-6.
6. **One cluster for the whole bath may help a little.** RMSE was 1.8e-4 against 2.15e-4 on the same 10 circuits, at no extra cost. That is too few circuits to be sure.

## Resuming

The runs are resumable per circuit. To regenerate the report and figures:

```bash
.venv/bin/python src/willow_report.py
.venv/bin/python src/willow_plots.py
```

Still to do:
- **First order:** the one-cluster bath on all 50 circuits at q=29 (`cmax=all`), and a look at core choice for the circuits with persistent error.
- **65 and 95 qubits:** diagonal term, nested control variates, CCS, and the block estimator. The modes are described in `willow_bench.py`'s docstring.

Run the tests with `.venv/bin/python src/test_ccs.py`.

*Paper: P. Bermejo and M. Cerezo, arXiv:2612.17283 (2026). Data: Google Quantum AI, Willow OTOC release, Zenodo 15640503 (CC-BY-4.0). Written with Claude Code.*
