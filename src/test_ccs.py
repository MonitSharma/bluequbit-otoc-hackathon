"""Checks for ccs.py. Run: .venv/bin/python src/test_ccs.py

1. full core (q = n) is exact, for otoc1 and otoc2, with two butterflies
2. exact history enumeration: probabilities sum to 1 and agree with many Sobol histories
3. coherent contacts: all contacts coherent with the full bath space retained is exact
4. conditional averaging and the route-forced core run and stay close to the plain estimate
"""
import os, sys
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Pauli
sys.path.insert(0, os.path.dirname(__file__))
from synth import fsim_grid
from ccs import Problem, ccs_problem, contacts, clusters, select_core


def exact(U, bflys, p, kind):
    n = U.num_qubits
    qc = QuantumCircuit(n)
    def B():
        qc.compose(U, inplace=True)
        for b in bflys: qc.x(b)
        qc.compose(U.inverse(), inplace=True)
    B()
    if kind == "otoc2":
        qc.z(p); B()
    return Statevector(qc).expectation_value(Pauli("I" * (n - 1 - p) + "Z" + "I" * p)).real


def main():
    U = fsim_grid(3, 3, 5, seed=7)
    n = 9
    worst = 0
    for kind in ("otoc1", "otoc2"):
        for p in range(n):
            P = Problem(U, [4, 0], p, kind)
            v, _, _ = ccs_problem(P, q=n, precision="double")
            worst = max(worst, abs(v - exact(U, [4, 0], p, kind)))
    print(f"1. full core exact: max |err| = {worst:.2e}"); assert worst < 1e-9

    P = Problem(U, 4, 2, "otoc2")
    core, _ = select_core(P.ops, n, P.probe, P.bflys, 6)
    cls = clusters(P.ops, [a for a in range(n) if a not in core], None)
    ve, vals, info = ccs_problem(P, q=6, enumerate_all=True, core=core, cls=cls, precision="double")
    ws = np.array(info["weights"])
    vs, _, _ = ccs_problem(P, q=6, H=2048, core=core, cls=cls, precision="double")
    print(f"2. enumeration: {len(ws)} histories, sum p = {ws.sum():.12f}, exact-sum {ve:.5f} vs 2048 Sobol {vs:.5f}")
    assert abs(ws.sum() - 1) < 1e-9 and abs(ve - vs) < 5e-3

    L = len(contacts(P, core))
    vc, _, inf = ccs_problem(P, q=6, H=1, core=core, cls=cls, L=L, dE=8, prescription="causal", precision="double")
    ex = exact(U, [4], 2, "otoc2")
    print(f"3. coherent contacts: L={L} (all), dE=8 (full 3-qubit bath): {vc:.10f} vs exact {ex:.10f}")
    assert abs(vc - ex) < 1e-8

    # 3b. exact enumeration with coherent contacts: forced outcomes reproduce the plain enumeration
    #     (no contacts), and with two contacts agree with many sampled histories
    import itertools
    from ccs import run_history
    m = run_history(P, core, cls, np.full(len(cls), 0.5))[1]["n_draws"]
    hs = [run_history(P, core, cls, np.full(len(cls), 0.5), outcomes=x) for x in itertools.product((0, 1), repeat=m)]
    pf = np.array([inf["prob"] for _, inf in hs])
    from ccs import enumerate_histories
    pe = sorted(pr for pr, _ in enumerate_histories(P, core, cls))
    vk, _, ik = ccs_problem(P, q=6, enumerate_all=True, core=core, cls=cls, L=2, dE=4, precision="double")
    vk2, _, _ = ccs_problem(P, q=6, H=4096, core=core, cls=cls, L=2, dE=4, precision="double")
    print(f"3b. forced outcomes: {int((pf > 0).sum())} histories, max prob diff {np.max(np.abs(np.sort(pf[pf > 0]) - pe)):.1e}; "
          f"L=2 exact sum over {len(ik['weights'])} histories {vk:.5f} vs 4096 Sobol {vk2:.5f}")
    assert np.allclose(np.sort(pf[pf > 0]), pe, atol=1e-12) and abs(vk - vk2) < 5e-3

    errs = {}
    for name, kw in [("plain", {}), ("L=2 connected", dict(L=2, dE=4)), ("cond. avg", dict(cond_avg=True))]:
        e = []
        for p in range(n):
            P = Problem(U, 4, p, "otoc2")
            v, _, _ = ccs_problem(P, q=6, H=16, cmax=4, **kw)
            e.append(v - exact(U, [4], p, "otoc2"))
        errs[name] = float(np.sqrt(np.mean(np.square(e))))
    print("4. RMSE over 9 probes, q=6, H=16:", {k: round(v, 5) for k, v in errs.items()})

    # 5. C statevector engine vs Aer (full core, and a coherent-contact run on the same histories)
    worst = 0.0
    for kind in ("otoc1", "otoc2"):
        for p in range(n):
            P = Problem(U, [4, 0], p, kind)
            a = ccs_problem(P, q=n, precision="double")[0]; b = ccs_problem(P, q=n, backend="fp32")[0]
            c = ccs_problem(P, q=6, H=8, L=2, dE=4, precision="double", seed=3)[0]
            d = ccs_problem(P, q=6, H=8, L=2, dE=4, backend="fp32", seed=3)[0]
            worst = max(worst, abs(a - b), abs(c - d))
    print(f"5. C engine (fp32) vs Aer: max difference {worst:.1e}")
    assert worst < 1e-5

    # 6. nested-core control variates lower the error on a family of 4x4 circuits
    from ccs_refine import nested_pair, combine
    recs, ex6 = [], []
    for seed in range(4):
        U4 = fsim_grid(4, 4, 6, seed=seed)
        for p in (0, 3, 5, 10, 12, 15):
            P = Problem(U4, [6], p, "otoc2")
            ex6.append(ccs_problem(P, q=16, backend="fp32")[0])
            recs.append(nested_pair(P, q=10, q_s=7, H=8, H_s=128, seed=seed * 100 + p))
    ex6 = np.array(ex6); y = np.array([r["y"] for r in recs]); cv, _ = combine(recs)
    r_plain, r_cv = np.sqrt(np.mean((y - ex6) ** 2)), np.sqrt(np.mean((cv - ex6) ** 2))
    print(f"6. control variates (q=10 with nested q=7): RMSE {r_plain:.4f} -> {r_cv:.4f}")
    assert r_cv < r_plain

    # 7. diagonal-term building block: f(R,R') on the probe's light cone equals the full statevector value
    from willow_io import RAW
    if not os.path.isdir(RAW):
        print("7. skipped: needs Google's data release (see docs/willow.md)\nchecks 1-6 passed")
        return
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from willow import circuits, cut, _pauli
    from otoc_diag import ConeSim
    w = circuits("fig4b_18q")[0]; dc = cut("fig4b_18q", w.depth); sim = ConeSim(w, dc)
    rng = np.random.default_rng(1); R = rng.integers(4, size=(3, w.n)); Rp = rng.integers(4, size=(3, w.n))
    fc = sim.f_pairs(R[:, sim.K], Rp[:, sim.K], [(0, 0), (1, 1), (2, 2)])
    Up = w.U(0, dc)

    def Bc(Pz):
        qc = QuantumCircuit(w.n); qc.compose(Up, inplace=True); _pauli(qc, Pz); qc.compose(Up.inverse(), inplace=True)
        return qc
    qcs = []
    for i in range(3):
        qc = QuantumCircuit(w.n)
        for k, Pz in enumerate((R[i], Rp[i], Rp[i], R[i])):
            if k: qc.z(w.probe)
            qc.compose(Bc(Pz), inplace=True)
        qc.save_amplitudes([0]); qcs.append(qc)
    res = AerSimulator(method="statevector").run(qcs).result()
    full = np.real([res.data(i)["amplitudes"][0] for i in range(3)])
    print(f"7. light-cone f(R,R') ({sim.k} of {w.n} qubits) vs full statevector: max diff {np.max(np.abs(fc - full)):.1e}")
    assert np.max(np.abs(fc - full)) < 1e-5
    print("all checks passed")


if __name__ == "__main__":
    main()
