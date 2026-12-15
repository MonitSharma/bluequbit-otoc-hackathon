"""Coherent-core simulation (CCS) of OTOCs, after Bermejo & Cerezo, arXiv:2612.17283.

Applies to circuits whose two-qubit gates are diagonal, or SWAP x diagonal (iSWAP-like fSim with a
controlled phase, as in `synth.fsim_grid`). Computes the value the MQW echo circuits measure,

    C = <0| (B Z_p)^4 |0>,   B = U^dag X_b U,

i.e. <Z_p> in the state B Z_p B |0>.

Steps (paper Sec. II B-C, Methods A-B):
  1. Moving frame: each 2q gate = SWAP . diag. SWAPs only relabel qubits, so U = G_T V with V made of
     single-qubit gates and exp(-i g Z_a Z_b) on *labels*. The butterfly moves to label loc_T[b].
  2. Core: influence weights f (forward from probe) and b (backward from butterfly), I_a = sum_t f_a b_a.
     Core = probe + butterfly + top-scoring labels, q in total.
  3. Bath: remaining labels in clusters of <= cmax, each evolved exactly from |0>. At a core-bath ZZ
     contact the bath qubit is projected onto Z=s (Born rule) and the core gets exp(-i g s Z_a).
     One sampled history is reused in all four passes of V / V^dag. Average over H histories.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.circuit.library import UnitaryGate
from qiskit_aer import AerSimulator
from scipy.stats import qmc

SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


# ---------------------------------------------------------------- 1. moving reference frame
def _zz_terms(d):
    """diag(d) on (a, b) with index x_a + 2 x_b  ->  (beta, gamma, g): exp(-i(bZa + cZb + gZaZb)) up to phase."""
    th = -np.angle(d)  # th[x] = alpha + beta s_a + gamma s_b + g s_a s_b, s = 1 - 2x
    t00, t10, t01, t11 = th[0], th[1], th[2], th[3]  # index 1 = x_a=1
    beta = (t00 - t10 + t01 - t11) / 4
    gamma = (t00 + t10 - t01 - t11) / 4
    g = (t00 - t10 - t01 + t11) / 4
    return beta, gamma, g


def _rz_mat(beta):
    return np.diag([np.exp(-1j * beta), np.exp(1j * beta)])


def moving_frame(U):
    """Return (ops, loc): ops in label frame, ('1q', a, M) or ('zz', a, b, g); loc[site] = label after U."""
    n = U.num_qubits
    loc = list(range(n))
    ops = []
    data = list(U.data)
    i = 0
    while i < len(data):
        ins = data[i]
        qs = [U.find_bit(x).index for x in ins.qubits]
        M = Operator(ins.operation).data
        if len(qs) == 1:
            ops.append(("1q", loc[qs[0]], M))
            i += 1
            continue
        # merge consecutive 2q gates on the same pair (e.g. XXPlusYY then CPhase)
        while i + 1 < len(data) and len(data[i + 1].qubits) == 2:
            nq = [U.find_bit(x).index for x in data[i + 1].qubits]
            if set(nq) != set(qs):
                break
            M2 = Operator(data[i + 1].operation).data
            if nq != qs:
                M2 = SWAP @ M2 @ SWAP
            M = M2 @ M
            i += 1
        i += 1
        swap = False
        if np.allclose(M, np.diag(np.diag(M)), atol=1e-9):
            d = np.diag(M)
        else:
            D = SWAP @ M
            if not np.allclose(D, np.diag(np.diag(D)), atol=1e-9):
                raise ValueError("2q gate is neither diagonal nor SWAP x diagonal")
            d, swap = np.diag(D), True
        a, b = loc[qs[0]], loc[qs[1]]
        beta, gamma, g = _zz_terms(d)
        ops.append(("1q", a, _rz_mat(beta)))
        ops.append(("1q", b, _rz_mat(gamma)))
        ops.append(("zz", a, b, g))
        if swap:
            loc[qs[0]], loc[qs[1]] = loc[qs[1]], loc[qs[0]]
    return ops, loc


# ---------------------------------------------------------------- 2. coherent core
def influence(ops, n, probe, bfly):
    zz = [(o[1], o[2]) for o in ops if o[0] == "zz"]
    T = len(zz)
    F = np.zeros((T + 1, n)); F[0, probe] = 1
    for t, (a, b) in enumerate(zz):
        f = F[t].copy()
        f[a], f[b] = max(F[t, a], F[t, b] / 2), max(F[t, b], F[t, a] / 2)
        F[t + 1] = f
    Bw = np.zeros((T + 1, n)); Bw[T, bfly] = 1
    for t in range(T - 1, -1, -1):
        a, b = zz[t]
        f = Bw[t + 1].copy()
        f[a], f[b] = max(Bw[t + 1, a], Bw[t + 1, b] / 2), max(Bw[t + 1, b], Bw[t + 1, a] / 2)
        Bw[t] = f
    return (F * Bw).sum(0)


def select_core(ops, n, probe, bfly, q, mode="influence", dist=None, seed=0):
    """mode: 'influence' (paper), 'random' (ablation), 'distance' (nearest labels to the probe by `dist`)."""
    I = influence(ops, n, probe, bfly)
    core = [probe] + ([bfly] if bfly != probe else [])
    if mode == "influence":
        order = np.argsort(-I, kind="stable")
    elif mode == "random":
        order = np.random.default_rng(seed).permutation(n)
    else:
        order = np.argsort(dist, kind="stable")
    for a in order:
        if len(core) >= q:
            break
        if a not in core:
            core.append(int(a))
    return core, I


def clusters(ops, bath, cmax):
    """Greedy agglomeration of bath labels by number of mutual ZZ interactions, size <= cmax."""
    bath = set(bath)
    w = {}
    for o in ops:
        if o[0] == "zz" and o[1] in bath and o[2] in bath:
            k = (min(o[1], o[2]), max(o[1], o[2]))
            w[k] = w.get(k, 0) + 1
    grp = {a: [a] for a in bath}
    for (a, b), _ in sorted(w.items(), key=lambda kv: -kv[1]):
        ga, gb = grp[a], grp[b]
        if ga is not gb and len(ga) + len(gb) <= cmax:
            ga.extend(gb)
            for x in gb:
                grp[x] = ga
    seen, out = set(), []
    for a in sorted(bath):
        if id(grp[a]) not in seen:
            seen.add(id(grp[a])); out.append(sorted(grp[a]))
    return out


# ---------------------------------------------------------------- 3. stochastic bath
class _Cluster:
    def __init__(self, labels, r):
        self.lab = {a: i for i, a in enumerate(labels)}
        self.k = len(labels)
        self.psi = np.zeros((2,) * self.k, complex); self.psi[(0,) * self.k] = 1
        self.r = r

    def apply1(self, a, M):
        i = self.lab[a]
        self.psi = np.moveaxis(np.tensordot(M, self.psi, axes=([1], [i])), 0, i)

    def applyzz(self, a, b, g):
        i, j = self.lab[a], self.lab[b]
        s = np.array([1, -1])
        ph = np.exp(-1j * g * np.outer(s, s))
        shape = [1] * self.k; shape[i] = 2; shape[j] = 2
        self.psi = self.psi * (ph if i < j else ph.T).reshape(shape)

    def project(self, a):
        """Sample Z outcome of label a with the cluster's single coordinate r (paper Eq. 17)."""
        i = self.lab[a]
        p0 = float(np.sum(np.abs(np.take(self.psi, 0, axis=i)) ** 2))
        if self.r < p0:
            x, self.r = 0, self.r / p0
        else:
            x, self.r = 1, (self.r - p0) / (1 - p0)
        sl = [slice(None)] * self.k; sl[i] = 1 - x
        self.psi[tuple(sl)] = 0
        self.psi /= np.linalg.norm(self.psi)
        return 1 - 2 * x


def core_ops(ops, core, cls, r):
    """Sample one history; return the core's gate list (labels already mapped to core indices)."""
    idx = {a: i for i, a in enumerate(core)}
    owner = {}
    cl = [_Cluster(c, r[j]) for j, c in enumerate(cls)]
    for c in cl:
        for a in c.lab:
            owner[a] = c
    out = []
    for o in ops:
        if o[0] == "1q":
            a = o[1]
            if a in idx:
                out.append(("1q", idx[a], o[2]))
            else:
                owner[a].apply1(a, o[2])
            continue
        _, a, b, g = o
        ca, cb = a in idx, b in idx
        if ca and cb:
            out.append(("zz", idx[a], idx[b], g))
        elif ca or cb:
            c, e = (a, b) if ca else (b, a)
            s = owner[e].project(e)
            out.append(("rz", idx[c], g * s))
        elif owner[a] is owner[b]:
            owner[a].applyzz(a, b, g)
        else:
            owner[a].project(a); owner[b].project(b)
    return out


def _circuit(cops, q):
    qc = QuantumCircuit(q)
    for o in cops:
        if o[0] == "1q":
            qc.append(UnitaryGate(o[2], check_input=False), [o[1]])
        elif o[0] == "zz":
            qc.rzz(2 * o[3], o[1], o[2])
        else:
            qc.rz(2 * o[2], o[1])
    return qc


def echo_circuit(V, p, b):
    """V, X_b, V^dag, Z_p, V, X_b, V^dag on the core, then <Z_p>."""
    q = V.num_qubits
    Vd = V.inverse()
    qc = QuantumCircuit(q)
    qc.compose(V, inplace=True); qc.x(b); qc.compose(Vd, inplace=True)
    qc.z(p)
    qc.compose(V, inplace=True); qc.x(b); qc.compose(Vd, inplace=True)
    qc.save_expectation_value(_zpauli(q, p), list(range(q)))
    return qc


def _zpauli(q, p):
    from qiskit.quantum_info import Pauli
    return Pauli("I" * (q - 1 - p) + "Z" + "I" * p)


_SIM = {}


def _sim(precision, threads=0):
    k = (precision, threads)
    if k not in _SIM:
        _SIM[k] = AerSimulator(method="statevector", precision=precision, max_parallel_threads=threads)
    return _SIM[k]


def ccs(U, bfly_site, probe, q, H=4, cmax=4, seed=0, no_bath=False, precision="single",
        core_mode="influence", dist=None, threads=0):
    """CCS estimate of <0|(B Z_p)^4|0> for B = U^dag X_b U. Returns (mean, per-history values, info)."""
    n = U.num_qubits
    ops, loc = moving_frame(U)
    bl = loc[bfly_site]
    q = min(q, n)
    core, _ = select_core(ops, n, probe, bl, q, core_mode, dist, seed)
    bath = [a for a in range(n) if a not in core]
    cls = clusters(ops, bath, cmax)
    Hs = 1 if (no_bath or not cls) else H
    if cls:
        R = qmc.Sobol(d=len(cls), scramble=True, seed=seed).random(Hs)
    vals = []
    circs = []
    for h in range(Hs):
        if no_bath or not cls:
            idx = {a: i for i, a in enumerate(core)}
            cops = [(o[0], idx[o[1]], o[2]) if o[0] == "1q" else ("zz", idx[o[1]], idx[o[2]], o[3])
                    for o in ops if all(x in idx for x in o[1:-1])]
        else:
            cops = core_ops(ops, core, cls, R[h])
        circs.append(echo_circuit(_circuit(cops, q), 0, core.index(bl)))
    res = _sim(precision, threads).run(circs).result()
    vals = [float(np.real(res.data(i)["expectation_value"])) for i in range(len(circs))]
    return float(np.mean(vals)), vals, {"core": core, "clusters": cls}
