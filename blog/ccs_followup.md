# Simulating 30 Qubits by Keeping Only 24 of Them Quantum

*Revisiting the hardest problem from our OTOC hackathon with a new idea from the arXiv: coherent-core simulation. On a laptop, it beats our cloud-GPU result on the same circuits, and tells you in advance when to trust it.*

![Cover](ccs_figures/00_cover.png)

---

## TL;DR

- In our [previous post](https://github.com/MonitSharma/bluequbit-otoc-hackathon) we estimated out-of-time-order correlators (OTOCs) for the BlueQubit Midwest Quantum Hackathon. Our weakest problem was **G4**, Google-style fSim grids, where Pauli-path simulation shrank every value toward zero.
- A December 2026 paper by Bermejo and Cerezo, [*Coherent-core simulation of out-of-time-order correlators*](https://arxiv.org/abs/2612.17283), reproduces Google's Willow OTOC experiments on four CPU threads. We implemented its core idea from scratch in about 300 lines of Python.
- On **P4**, our 30-qubit look-alike of G4, with exact answers known:
    - Pauli-path on a cloud A100: **corr² 0.76**, values shrunk to about half their true size (slope 0.47).
    - Coherent-core simulation on a MacBook: **corr² 0.98**, values at the right size (slope 0.99), about 30 seconds per circuit.
- The trick is to keep full quantum coherence only on the qubits that matter (here 24 of 30) and to replace the rest with a cheap random "bath".
- **Which** qubits you keep matters enormously. With a 20-qubit core on P4, the paper's influence score gives corr² 0.91; the 20 qubits nearest the probe give 0.33, and 20 random qubits 0.01.
- **The honest caveat:** most of the win comes from circuits where every qubit on a path from probe to butterfly fits inside the core. There, CCS is essentially exact. Where some of those qubits have to go into the random bath, CCS is about as accurate as Pauli-path, not better.

---

## 1. Where we left off

The hackathon asked for one number per circuit, ⟨Z⟩ at the end of an "echo" circuit:

U · X_b · U† · Z_q · U · X_b · U†, then measure Z on qubit q.

Writing B = U† X_b U for the "butterfly" operator after it has spread through the system, that number is the fourth-order correlator ⟨(Z_q B)⁴⟩. It asks how much a kick on qubit b has reached qubit q. The score for each problem was the squared Pearson correlation (corr²) between our 36 numbers and the true ones.

G4 used 38-qubit grids of fSim gates, the gate family of Google's Willow chip. Our best tool, Pauli-path propagation on a GPU, scored 700 of 1000 there. On P4, a 30-qubit look-alike we could solve exactly, the same method reached corr² 0.76. Its real failure was visible in the values: truncation shrank them by 2–5×, and unevenly.

So the question was: is there a classical method built for exactly this kind of circuit?

## 2. The paper in one paragraph

Google's 2025 *Quantum Echoes* experiment on Willow measured OTOCs on 40, 65 and 95 qubits and argued that the 65-qubit second-order correlators are a regime of practical quantum advantage. Bermejo and Cerezo's coherent-core simulation (CCS) reproduces the 40-qubit benchmarks with a higher signal-to-noise ratio than both Willow and the earlier classical simulations (SNR 13.9 against 5.4), using about 1.3 GiB of memory. They report a roughly 3000× shorter runtime than the cached Monte Carlo method. It also matches the fluctuations of the 65-qubit experiment at SNR 2.24, against an estimated 3.2 years of Frontier time for an exact tensor-network contraction. Their message is not "we simulated the whole state". It is that **the part of the dynamics that decides the OTOC is much smaller than the whole system.**

The method has three steps. We implemented all three.

## 3. Step 1: the SWAP is free

![The SWAP trick](ccs_figures/01_swap_trick.png)

Willow's two-qubit gate, like our look-alike's, is an iSWAP-like fSim: a full swap of the |01⟩ and |10⟩ amplitudes plus a controlled phase. Any such gate is exactly a **SWAP times a diagonal gate**. The diagonal part is a ZZ phase, exp(−i g Z_a Z_b), plus single-qubit Z rotations.

A SWAP doesn't need to be simulated at all. You can just rename the qubits. Keep a lookup table of "which logical qubit currently sits on which chip site" and update it at every gate. What remains is a circuit of single-qubit gates and commuting ZZ phases between *labels*.

This step is exact. We checked it by simulating every circuit with all qubits kept: the moving-frame result matches a direct statevector simulation to six decimals on a 9-qubit test, and it reproduces the stored exact answers for the Y4 look-alike.

A surprise came out of this: in the moving frame, the interaction graph is **not the chip's grid**. Every fSim gate swaps its two qubits, so logical qubits travel across the chip as the circuit runs. Two labels that start far apart can interact repeatedly. That will matter in step 2.

## 4. Step 2: choose the coherent core

Now pick q qubits to simulate exactly: the coherent core. The paper's rule is an "influence score":

- Start a forward weight f = 1 on the probe qubit and push it forward through the ZZ interactions in time order. Each interaction lets weight flow to the partner qubit at half strength.
- Start a backward weight b = 1 on the butterfly's label and push it backward in time the same way.
- A qubit's score is the overlap I_a = Σ_t f_a(t) · b_a(t). A high score means information from the probe can reach that qubit *and* the qubit can still pass it on to the butterfly in time.

The core is the probe, the butterfly and the highest-scoring qubits up to size q.

![Core and bath on the grid](ccs_figures/02_core_and_bath.png)

Note how un-local the chosen core looks on the chip. Some qubits right next to the probe get a score of zero, because no time-ordered path runs through them.

How many qubits get a nonzero score varies a lot from circuit to circuit. On P4 it ranges from 17 to 28 of the 30. We'll call these the **on-path** qubits; they turn out to explain most of the results below.

## 5. Step 3: replace the rest with a random bath

The qubits outside the core are not thrown away. They are split into small clusters of at most four qubits, by how often they interact. Each cluster is simulated exactly, starting from |0000⟩, which is cheap.

The coupling between core and bath is the clever part. Every core–bath interaction is a ZZ phase, which can be split exactly:

exp(−i g Z_a Z_b) = Σ over s = ±1 of exp(−i g s Z_a) ⊗ (projector of b onto Z = s).

So whenever a core qubit a touches a bath qubit b:

1. sample b's Z value s = ±1 with its Born probability, from the cluster's current state;
2. collapse the cluster onto that outcome;
3. apply the single-qubit rotation exp(−i g s Z_a) to the core.

Interactions between two bath clusters collapse both sides and contribute only a phase.

One run through the circuit produces a **history**: the list of sampled fields. The key detail is that the *same* history is reused in all four passes of U and U† in the echo. That keeps the forward and backward evolutions cancelling exactly when there is no butterfly, so the correlator is never biased by mismatched noise. Average over H histories and you're done.

In code, the whole bath logic is short:

```
for op in circuit_in_moving_frame:
    if op is single-qubit:
        apply to the core, or to the qubit's bath cluster
    elif op is ZZ(a, b, g):
        if a, b both in core:        core.append(rzz(2g, a, b))
        elif one is in the core:     s = cluster.sample_and_collapse(bath_qubit)
                                     core.append(rz(2 g s, core_qubit))
        elif same bath cluster:      cluster.apply_zz(a, b, g)
        else:                        collapse both clusters (phase only)
```

The core circuit then runs through Qiskit Aer as an ordinary q-qubit statevector simulation, four times per history.

## 6. Results on the look-alikes

We tested on our two G4 look-alikes, which use the same gate family and have exact answers:

- **Y4**: 25 qubits, 5×5 grid, 8 cycles;
- **P4**: 30 qubits, 5×6 grid, 10 cycles.

![Sweep over core size and histories](ccs_figures/03_sweep.png)

The core size does most of the work. On Y4, going from a 12-qubit to a 20-qubit core moves corr² from about 0.4 to 0.98–1.00. On P4, a 24-qubit core with 8 histories reaches **corr² 0.982**, against **0.764** for the best Pauli-path run we had paid for on a cloud GPU.

![Parity plot](ccs_figures/05_parity.png)

The parity plot shows the more important difference. Pauli-path doesn't just scatter, it **shrinks**: its best-fit slope is 0.47, so a true value of −0.06 comes out as −0.03. CCS sits on the diagonal with slope 0.99. It reproduces the size of the correlator, not only its ranking.

![Per-circuit profile](ccs_figures/06_profile.png)

Circuit by circuit, CCS follows the exact curve almost everywhere, including the two deep dips at probe qubits 13 and 25. Pauli-path flattens both.

### The bath is worth having

![Effect of the bath](ccs_figures/04_bath_effect.png)

With the same 20-qubit core, dropping the bath entirely gives corr² 0.73. A single sampled history barely helps (0.75), but 8 histories give **0.91**. This matches the paper's own ablation: modelling the environment as fluctuating classical fields adds real information, even though it ignores the quantum correlations between core and bath.

One honest wrinkle: at that core size, 32 histories scored slightly *lower* than 8 (0.88 against 0.91). More histories only make the bath average more precise. Once that is precise, what is left is the error of the approximation itself: with 10 of 30 qubits treated classically, the model is simply not exact. The fix is a bigger core, not more samples.

### Which qubits you keep matters as much as how many

![Core selection](ccs_figures/07_core_selection.png)

To test the influence score, we kept everything else fixed and swapped in two naive rules:

- **nearest to the probe on the chip**, the "obvious" choice;
- **random qubits**.

Both collapse, at every size we tried. On P4 with a 20-qubit core, the influence score gives corr² 0.91; the nearest-to-probe core 0.33 and a random one 0.01. On Y4 with a 20-qubit core it is 0.98 against 0.03 and 0.03, even though only 5 of the 25 qubits are left out.

The reason is step 1. Because every gate swaps its qubits, the qubits that matter are the ones *the information travels with*, not the ones that happen to sit near the probe. Physical distance is the wrong notion of "nearby". And leaving even one on-path qubit out of the core cuts the coherent path the OTOC depends on; the naive cores' predictions are not just noisy but badly off in size: on P4 the nearest-to-probe core's best-fit slope is about 8, so its values come out far too large.

### Where the bath really gets tested

That raises an awkward question. If the influence score finds the on-path qubits, and leaving them out is so damaging, how much of CCS's success is just "the core happened to hold the whole path"?

We checked. On **Y4**, no circuit has more than 19 on-path qubits, so a 20-qubit core holds the whole path for all 25 circuits. That near-perfect Y4 score is the easy case. On **P4**, a 24-qubit core holds the whole path in 22 of the 30 circuits; the other 8 have 26–28 on-path qubits, so some necessarily go into the bath.

![Error vs on-path qubits](ccs_figures/09_on_path.png)

The split is stark:

- **Whole path in the core (22 circuits):** CCS's RMSE is 0.0003, about 30× smaller than Pauli-path's 0.0096. Essentially exact.
- **Some on-path qubits in the bath (8 circuits):** CCS's RMSE is 0.0034, against 0.0024 for Pauli-path. Comparable, slightly worse.

The 20-qubit core shows the same pattern with more circuits on the hard side: 0.0008 against 0.0095 where the path fits, 0.0050 against 0.0074 where it doesn't. Quadrupling the histories to 32 at core 24 lifts overall corr² only from 0.982 to 0.987, and leaves the hard circuits at 0.0029: once the bath average has converged, the remaining error is the approximation itself.

So the fair summary is: **the influence score tells you in advance whether CCS will be nearly exact.** When the on-path set fits in your memory, it is; when it doesn't, the random bath is a reasonable approximation but not a magic one. The paper's refinements (control variates, keeping coherence at selected core–bath contacts) target exactly this regime.

### Cost

![Accuracy per second](ccs_figures/08_cost.png)

All CCS runs used a 12-core MacBook, Qiskit Aer in single precision. A 20-qubit core costs 0.3 s per history per circuit; a 24-qubit core about 4 s. The Pauli-path times are BlueQubit job wall times, which include queueing, so the comparison is indicative, not a benchmark. Still, the CCS runs that beat it cost nothing and ran while we wrote this post.

## 7. What this does and doesn't show

- **These are look-alikes, not the real G4.** The hidden G4 circuits had 38 qubits and lived on BlueQubit's server, so we can't rerun them. P4 was our best stand-in during the hackathon: Pauli-path scored in the same range on both. At 38 qubits, more circuits would have on-path sets larger than a laptop core, which is the regime where our minimal CCS is only on par with Pauli-path.
- **Our implementation is the minimal version.** It has the moving frame, influence-score core, clusters of up to 4 and Sobol-sampled histories. It leaves out the paper's refinements: INT8 statevector storage, nested cores as control variates, averaging over selected core–bath outcomes and MPS baths. The half-strength influence rule is our reading of the main text; the paper's supplementary material has the details.
- **The method needs the right gate set.** Step 1 only works when every two-qubit gate is diagonal or SWAP × diagonal. Our G3 circuits (random Cliffords) or a general fSim with a partial swap angle would need a different representation.
- **corr² is a forgiving metric.** We also report slope and RMSE because they catch shrinkage that correlation alone hides.

## 8. Takeaways

1. **Simulate the correlator, not the state.** A 30-qubit state is 2³⁰ amplitudes. For most of these circuits, the part of it that decides the OTOC fit in 2²⁴, with the rest as classical noise.
2. **Know when your approximation is exact.** The influence score is a cheap, classical diagnostic: count the on-path qubits before running anything, and you know whether to expect near-exact answers or a rough estimate.
3. **Change the frame before you approximate.** Absorbing the SWAPs is free, exact, and reveals that the "local" qubits aren't the relevant ones.
4. **The approximation's knobs aren't equal.** Core size moves the score far more than the number of samples, which matches the paper's finding at fixed compute.
5. **Quantum-advantage claims are moving targets.** A method published about a year after the Willow experiment matches its 65-qubit benchmark with a few CPU threads. For us, it closed most of the gap on the problem we did worst on.

---

## Reproducing this

All code is in the OTOC project repository: [github.com/MonitSharma/bluequbit-otoc-hackathon](https://github.com/MonitSharma/bluequbit-otoc-hackathon).

- `src/ccs.py`: the coherent-core simulator (moving frame, influence score, bath clusters, histories);
- `src/ccs_bench.py`: runs a sweep on Y4 or P4 and scores it, e.g. `python src/ccs_bench.py P4 q=24 H=8`;
- `src/ccs_plots.py`: every figure in this post.

The numbers in this post use the max-over-paths core rule, which is still the default in `src/ccs_bench.py`. A sum-over-paths rule (`core=influence`) works much better on Google's 40-qubit circuits, but not on these grids. The next stage of this work, the paper's full method on Google's Willow circuits, is documented in [`docs/willow.md`](../docs/willow.md).

*Paper: P. Bermejo and M. Cerezo, "Coherent-core simulation of out-of-time-order correlators", arXiv:2612.17283 (2026). No quantum hardware was used. The implementation was written together with an AI coding assistant (Claude Code).*
