"""Coherent-core simulation (CCS) of OTOCs, after Bermejo & Cerezo, arXiv:2612.17283.

Applies to circuits whose two-qubit gates are diagonal, or SWAP x diagonal (iSWAP-like fSim with a
controlled phase: our fsim_grid look-alikes and Google's Willow circuits).

Observables (M = Z on the probe, B = U^dag X_bflys U):
    otoc1:  <0| B M B M |0>   = <Z_p> after V, X, V^dag
    otoc2:  <0| (B M)^4 |0>   = <Z_p> after V, X, V^dag, Z_p, V, X, V^dag

Method (paper sections in brackets):
  1. Moving frame [II B]: each 2q gate = SWAP . diag; SWAPs relabel qubits, leaving single-qubit gates and
     exp(-i g Z_a Z_b) on labels. Butterflies move to labels loc_T[b].
  2. Core [II B]: probe + butterflies + qubits on the best time-ordered route between them, then the
     highest influence scores I_a = sum_t f_a(t) b_a(t).
  3. Bath [II C, Methods B]: remaining labels in clusters (<= cmax qubits, or one cluster), each simulated
     exactly. At a core-bath contact the bath qubit is projected (Born rule, one Sobol coordinate per
     cluster, Eq. 17) and the core gets exp(-i g s Z_a). The history is reused in every pass of V / V^dag.
  4. Refinements:
     - exact enumeration of all histories with their probabilities [S2.1]
     - coherent contacts [S2.2]: L selected contacts keep a d_E-dimensional bath space as ancilla qubits;
       the bath frame is updated by Householder reflections at the sampled contacts; contacts chosen by the
       causal or the connected (Eq. S2.6) prescription
     - conditional averaging over both outcomes of one contact [Eq. 18]
     - nested-core control variates [Eqs. 19-20]  (see ccs_cv in ccs_refine.py)
"""
import copy
import itertools
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Pauli
from qiskit.circuit.library import UnitaryGate
from qiskit_aer import AerSimulator
from scipy.stats import qmc
from scipy.linalg import expm

SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
ZD = np.array([1.0, -1.0])


# ================================================================ 1. moving reference frame
def _zz_terms(d):
    """diag(d) on (a, b), index x_a + 2 x_b  ->  (beta, gamma, g): exp(-i(bZa + cZb + gZaZb)) up to phase."""
    th = -np.angle(d)
    t00, t10, t01, t11 = th[0], th[1], th[2], th[3]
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
        M = ins.operation.to_matrix() if hasattr(ins.operation, "to_matrix") else Operator(ins.operation).data
        if len(qs) == 1:
            ops.append(("1q", loc[qs[0]], np.asarray(M)))
            i += 1
            continue
        while i + 1 < len(data) and len(data[i + 1].qubits) == 2:  # merge 2q gates on the same pair
            nq = [U.find_bit(x).index for x in data[i + 1].qubits]
            if set(nq) != set(qs):
                break
            M2 = Operator(data[i + 1].operation).data
            if nq != qs:
                M2 = SWAP @ M2 @ SWAP
            M = M2 @ M
            i += 1
        i += 1
        M = np.asarray(M)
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
    return _fuse_1q(ops), loc


def _fuse_1q(ops):
    """Merge consecutive single-qubit gates on the same label (between its ZZ interactions)."""
    out, pend = [], {}
    for o in ops:
        if o[0] == "1q":
            pend[o[1]] = o[2] @ pend[o[1]] if o[1] in pend else o[2]
        else:
            for a in (o[1], o[2]):
                if a in pend:
                    out.append(("1q", a, pend.pop(a)))
            out.append(o)
    out.extend(("1q", a, M) for a, M in pend.items())
    return out


class Problem:
    """A CCS problem in the moving frame."""

    def __init__(self, U, bfly_sites, probe, kind="otoc2"):
        self.n = U.num_qubits
        self.ops, self.loc = moving_frame(U)
        bs = [bfly_sites] if np.isscalar(bfly_sites) else list(bfly_sites)
        self.bflys = [self.loc[b] for b in bs]
        self.probe = probe
        self.kind = kind
        self.zz_idx = [i for i, o in enumerate(self.ops) if o[0] == "zz"]


# ================================================================ 2. coherent core
def influence_arrays(ops, n, probe, bflys):
    """F[t], Bw[t] for t = 0..T over the ZZ gates; max-rule transfer with factor 1/2."""
    zz = [(o[1], o[2]) for o in ops if o[0] == "zz"]
    T = len(zz)
    F = np.zeros((T + 1, n)); F[0, probe] = 1
    for t, (a, b) in enumerate(zz):
        f = F[t].copy()
        f[a], f[b] = max(F[t, a], F[t, b] / 2), max(F[t, b], F[t, a] / 2)
        F[t + 1] = f
    Bw = np.zeros((T + 1, n))
    for b in ([bflys] if np.isscalar(bflys) else bflys):
        Bw[T, b] = 1
    for t in range(T - 1, -1, -1):
        a, b = zz[t]
        f = Bw[t + 1].copy()
        f[a], f[b] = max(Bw[t + 1, a], Bw[t + 1, b] / 2), max(Bw[t + 1, b], Bw[t + 1, a] / 2)
        Bw[t] = f
    return F, Bw, zz


def influence(ops, n, probe, bflys):
    F, Bw, _ = influence_arrays(ops, n, probe, bflys)
    return (F * Bw).sum(0)


def influence_sum(ops, n, probe, bflys, c=0.5):
    """Core-selection scores I_a = sum_t f_a(t) b_a(t) with additive transfer: at each ZZ gate a qubit keeps
    its weight and gains c times its partner's, i.e. a sum over time-ordered paths weighted by c^hops.
    Weights are renormalized after every gate. On the 40-qubit Willow circuits this rule gives 3.8x lower
    RMSE than the max-over-paths rule (influence) at q=24; c=1/2 (the paper's factor) is the best of
    0.25, 0.5, 1, 2."""
    zz = [(o[1], o[2]) for o in ops if o[0] == "zz"]
    T = len(zz)
    F = np.zeros((T + 1, n)); F[0, probe] = 1
    for t, (a, b) in enumerate(zz):
        f = F[t].copy()
        f[a], f[b] = F[t, a] + c * F[t, b], F[t, b] + c * F[t, a]
        F[t + 1] = f / f.sum()
    Bw = np.zeros((T + 1, n))
    Bw[T, [bflys] if np.isscalar(bflys) else list(bflys)] = 1
    Bw[T] /= Bw[T].sum()
    for t in range(T - 1, -1, -1):
        a, b = zz[t]
        f = Bw[t + 1].copy()
        f[a], f[b] = Bw[t + 1, a] + c * Bw[t + 1, b], Bw[t + 1, b] + c * Bw[t + 1, a]
        Bw[t] = f / f.sum()
    return (F * Bw).sum(0)


def route(ops, n, probe, bfly):
    """Qubits on the fewest-hop time-ordered path from the probe (t=0) to the butterfly label (t=T)."""
    F, _, zz = influence_arrays(ops, n, probe, bfly)
    T = len(zz)
    if F[T, bfly] == 0:
        return []
    path, c = [bfly], bfly
    for t in range(T - 1, -1, -1):
        a, b = zz[t]
        if c in (a, b):
            o = b if c == a else a
            if F[t + 1, c] > F[t, c] and np.isclose(F[t + 1, c], F[t, o] / 2):
                c = o; path.append(c)
    return path[::-1]


def select_core(ops, n, probe, bflys, q, mode="influence", dist=None, seed=0, use_route=True):
    """mode: 'influence' (paper, sum over paths), 'influence_max' (max over paths), 'random' or 'distance'
    (ablations). Returns (core labels, scores)."""
    bl = [bflys] if np.isscalar(bflys) else list(bflys)
    I = influence_sum(ops, n, probe, bl) if mode == "influence" else influence(ops, n, probe, bl)
    core = [probe] + [b for b in bl if b != probe]
    if mode == "influence_max":
        mode = "influence"
    if mode == "influence" and use_route:
        for b in bl:
            for a in route(ops, n, probe, b):
                if a not in core and len(core) < q:
                    core.append(a)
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
    """Greedy agglomeration of bath labels by number of mutual ZZ interactions, size <= cmax (None: one)."""
    bath = sorted(set(bath))
    if not bath:
        return []
    if cmax is None:
        return [bath]
    bs = set(bath)
    w = {}
    for o in ops:
        if o[0] == "zz" and o[1] in bs and o[2] in bs:
            k = (min(o[1], o[2]), max(o[1], o[2]))
            w[k] = w.get(k, 0) + 1
    grp = {a: [a] for a in bath}
    for (a, b), _ in sorted(w.items(), key=lambda kv: (-kv[1], kv[0])):
        ga, gb = grp[a], grp[b]
        if ga is not gb and len(ga) + len(gb) <= cmax:
            ga.extend(gb)
            for x in gb:
                grp[x] = ga
    seen, out = set(), []
    for a in bath:
        if id(grp[a]) not in seen:
            seen.add(id(grp[a])); out.append(sorted(grp[a]))
    return out


# ================================================================ 3. stochastic bath
class _Cluster:
    """Bath cluster. psi has shape (2,)*k + (m,): m = 1 (state) or 2**k (frame F; state = F[..., 0])."""

    def __init__(self, labels, r, frame=False):
        self.labels = list(labels)
        self.lab = {a: i for i, a in enumerate(labels)}
        self.k = len(labels)
        m = 2 ** self.k if frame else 1
        self.psi = np.zeros((2,) * self.k + (m,), complex)
        if frame:
            self.psi = np.eye(m, dtype=complex).reshape((2,) * self.k + (m,))
        else:
            self.psi[(0,) * self.k + (0,)] = 1
        self.frame = frame
        self.r = r

    def apply1(self, a, M):
        i = self.lab[a]
        self.psi = np.moveaxis(np.tensordot(M, self.psi, axes=([1], [i])), 0, i)

    def applyzz(self, a, b, g):
        i, j = self.lab[a], self.lab[b]
        ph = np.exp(-1j * g * np.outer(ZD, ZD))
        shape = [1] * (self.k + 1); shape[i] = 2; shape[j] = 2
        self.psi = self.psi * (ph if i < j else ph.T).reshape(shape)

    def p0(self, a):
        i = self.lab[a]
        st = self.psi[..., 0]
        return float(np.sum(np.abs(np.take(st, 0, axis=i)) ** 2))

    def draw(self, a):
        """Outcome x in {0,1} and next coordinate from the single-coordinate rule (Eq. 17)."""
        p0 = self.p0(a)
        if self.r < p0:
            return 0, self.r / p0, p0
        return 1, (self.r - p0) / (1 - p0), p0

    def collapse(self, a, x):
        i = self.lab[a]
        if not self.frame:
            sl = [slice(None)] * (self.k + 1); sl[i] = 1 - x
            self.psi[tuple(sl)] = 0
            self.psi /= np.linalg.norm(self.psi)
            return
        # Householder: map v = F|0> to w = P v / |P v|, keep F unitary  (Eq. S2.5)
        dim = 2 ** self.k
        Fm = self.psi.reshape(dim, dim)
        v = Fm[:, 0].copy()
        w = v.reshape((2,) * self.k).copy()
        sl = [slice(None)] * self.k; sl[i] = 1 - x
        w[tuple(sl)] = 0
        w = w.reshape(-1); w /= np.linalg.norm(w)
        dvec = v - w
        nd = np.vdot(dvec, dvec).real
        if nd > 1e-24:
            Fm = Fm - 2 * np.outer(dvec, dvec.conj() @ Fm) / nd
        self.psi = Fm.reshape((2,) * self.k + (dim,))

    def frame_matrix(self):
        dim = 2 ** self.k
        return self.psi.reshape(dim, dim)


def contacts(P, core):
    """Indices (into P.ops) of core-bath ZZ contacts, in time order."""
    cs = set(core)
    return [i for i in P.zz_idx if (P.ops[i][1] in cs) != (P.ops[i][2] in cs)]


def run_history(P, core, cls, r, coherent=(), force=None, outcomes=None):
    """Sample one history. Returns (core op list, info).

    coherent: op indices of contacts kept quantum (S2.2); their clusters track the bath frame.
    force:    (op index, outcome x) to force at one sampled contact (conditional averaging, Eq. 18);
              the coordinate the sampled branch would produce is reused for later draws.
    outcomes: fix every projection outcome in order instead of sampling (exact enumeration with
              coherent contacts). info["prob"] is then the Born probability of this history; it
              stops early, with prob 0, at an impossible outcome. info["n_draws"] counts projections.
    """
    idx = {a: i for i, a in enumerate(core)}
    coh = set(coherent)
    coh_labels = {P.ops[i][1] if P.ops[i][1] not in idx else P.ops[i][2] for i in coh}
    cl = [_Cluster(c, r[j], frame=any(a in coh_labels for a in c)) for j, c in enumerate(cls)]
    owner = {a: c for c in cl for a in c.labels}
    out, info = [], {"logp": 0.0, "frames": {}, "p_forced": None, "prob": 1.0, "n_draws": 0}

    def pick(C, e):
        """Outcome at bath qubit e: sampled from the cluster's coordinate, or taken from `outcomes`."""
        x, rnext, p0 = C.draw(e)
        k = info["n_draws"]; info["n_draws"] += 1
        if outcomes is None:
            return x, rnext, p0
        x = int(outcomes[k])
        info["prob"] *= p0 if x == 0 else 1 - p0
        return x, C.r, p0
    for oi, o in enumerate(P.ops):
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
            C = owner[e]
            if oi in coh:
                info["frames"][oi] = (C, C.frame_matrix().copy(), e)
                out.append(("coh", idx[c], oi, g))
                continue
            x, rnext, p0 = pick(C, e)
            if info["prob"] < 1e-14:
                info["prob"] = 0.0
                return out, info
            if force is not None and force[0] == oi:
                info["p_forced"] = p0 if force[1] == 0 else 1 - p0
                x = force[1]
            C.r = rnext
            info["logp"] += np.log(p0 if x == 0 else 1 - p0)
            C.collapse(e, x)
            out.append(("rz", idx[c], g * (1 - 2 * x)))
        elif owner[a] is owner[b]:
            owner[a].applyzz(a, b, g)
        else:
            for e in (a, b):
                C = owner[e]
                x, C.r, _ = pick(C, e)
                if info["prob"] < 1e-14:
                    info["prob"] = 0.0
                    return out, info
                C.collapse(e, x)
    return out, info


def enumerate_histories(P, core, cls, max_histories=4096):
    """All histories with their probabilities (S2.1). Yields (probability, core op list)."""
    idx = {a: i for i, a in enumerate(core)}
    owner0 = {a: j for j, c in enumerate(cls) for a in c}
    start = [_Cluster(c, 0.0) for c in cls]
    stack = [(0, start, 1.0, [])]
    count = 0
    while stack:
        oi, cl, prob, out = stack.pop()
        while oi < len(P.ops):
            o = P.ops[oi]
            if o[0] == "1q":
                a = o[1]
                if a in idx:
                    out.append(("1q", idx[a], o[2]))
                else:
                    cl[owner0[a]].apply1(a, o[2])
                oi += 1
                continue
            _, a, b, g = o
            ca, cb = a in idx, b in idx
            if ca and cb:
                out.append(("zz", idx[a], idx[b], g)); oi += 1; continue
            if not ca and not cb and owner0[a] == owner0[b]:
                cl[owner0[a]].applyzz(a, b, g); oi += 1; continue
            # a branching point: one (core-bath) or two (bath-bath across clusters) projections
            es = [b if ca else a] if (ca or cb) else [a, b]
            branches = [(1.0, cl, list(out))]
            for e in es:
                nb = []
                for pr, cc, oo in branches:
                    p0 = cc[owner0[e]].p0(e)
                    for x, px in ((0, p0), (1, 1 - p0)):
                        if px < 1e-14:
                            continue
                        c2 = [copy.deepcopy(c) if j == owner0[e] else c for j, c in enumerate(cc)]
                        c2[owner0[e]].collapse(e, x)
                        o2 = list(oo)
                        if ca or cb:
                            o2.append(("rz", idx[a if ca else b], g * (1 - 2 * x)))
                        nb.append((pr * px, c2, o2))
                branches = nb
            oi += 1
            for pr, cc, oo in branches[1:]:
                stack.append((oi, [copy.deepcopy(c) for c in cc], prob * pr, oo))
            pr, cl, out = branches[0]
            prob *= pr
        count += 1
        if count > max_histories:
            raise RuntimeError(f"more than {max_histories} histories")
        yield prob, out


# ---------------------------------------------------------------- coherent contacts (S2.2)
def contact_scores(P, core, cls):
    """zeta_j for every core-bath contact (causal relevance x entangling angle) and A_j^(0) frames."""
    F, Bw, zz = influence_arrays(P.ops, P.n, P.probe, P.bflys)
    zpos = {oi: t for t, oi in enumerate(P.zz_idx)}
    cs = set(core)
    cons = contacts(P, core)
    c = np.array([F[zpos[oi], P.ops[oi][1] if P.ops[oi][1] in cs else P.ops[oi][2]]
                  * Bw[zpos[oi] + 1, P.ops[oi][1] if P.ops[oi][1] in cs else P.ops[oi][2]] for oi in cons])
    cmax_ = c.max() if c.size and c.max() > 0 else 1.0
    g = np.array([P.ops[oi][3] for oi in cons])
    zeta = np.abs(np.sin(g)) * np.sqrt(0.05 + 0.95 * c / cmax_)
    return cons, zeta


def _frames0(P, core, cls):
    """Bath frames with no core and no projections: A_j^(0) = F0^dag Z_b F0 per contact (in its cluster)."""
    idx = set(core)
    cl = [_Cluster(c, 0.0, frame=True) for c in cls]
    owner = {a: C for C in cl for a in C.labels}
    A0 = {}
    for oi, o in enumerate(P.ops):
        if o[0] == "1q":
            if o[1] not in idx:
                owner[o[1]].apply1(o[1], o[2])
            continue
        _, a, b, g = o
        ca, cb = a in idx, b in idx
        if ca != cb:
            e = b if ca else a
            C = owner[e]
            Fm = C.frame_matrix()
            A0[oi] = (id(C), Fm.conj().T @ _zop(C, e) @ Fm)
        elif not ca and owner[a] is owner[b]:
            owner[a].applyzz(a, b, g)
    return A0


def _zop(C, e):
    i = C.lab[e]
    z = np.array([1.0])
    for j in range(C.k):
        z = np.kron(z, ZD if j == i else np.ones(2))
    # index order: psi axes (q0..q_{k-1}) flattened C-order -> first label is most significant
    return np.diag(z)


def select_contacts(P, core, cls, L, prescription="connected", K=8):
    cons, zeta = contact_scores(P, core, cls)
    if L <= 0 or not cons:
        return []
    order = list(np.argsort(-zeta, kind="stable"))
    if prescription == "causal" or L == 1:
        return sorted(cons[i] for i in order[:L])
    cand = [cons[i] for i in order[:K]]
    zc = {cons[i]: zeta[i] for i in order[:K]}
    A0 = _frames0(P, core, cls)

    def omega(j, k):
        (cj, Aj), (ck, Ak) = A0[j], A0[k]
        if cj != ck:
            return 0.0  # different clusters: product state, <dA dA'> = 0
        e0 = np.zeros(Aj.shape[0]); e0[0] = 1
        dAj = Aj - (e0 @ Aj @ e0) * np.eye(len(e0)); dAk = Ak - (e0 @ Ak @ e0) * np.eye(len(e0))
        return zc[j] * zc[k] * abs(e0 @ dAj @ dAk @ e0)

    best = max(itertools.combinations(cand, 2), key=lambda p: omega(*p))
    chosen = list(best)
    while len(chosen) < L:
        rest = [c for c in cand if c not in chosen]
        if not rest:
            break
        chosen.append(max(rest, key=lambda c: sum(omega(c, x) for x in chosen)))
    return sorted(chosen)


def _compress(info, dE):
    """Build the retained bath isometry S and compressed couplings A~_j = S^dag A_j S (S2.2)."""
    frames = info["frames"]
    if not frames:
        return {}
    clus = []
    for oi, (C, Fm, e) in frames.items():
        if all(C is not c for c in clus):
            clus.append(C)
    dims = [2 ** C.k for C in clus]
    A = {}
    for oi, (C, Fm, e) in frames.items():
        Aj = Fm.conj().T @ _zop(C, e) @ Fm
        full = np.array([[1.0]])
        for C2, d in zip(clus, dims):
            full = np.kron(full, Aj if C2 is C else np.eye(d))
        A[oi] = full
    dim = int(np.prod(dims))
    e0 = np.zeros(dim, complex); e0[0] = 1
    basis = [e0]
    frontier = [e0]
    while len(basis) < dE and frontier:
        new = []
        for v in frontier:
            for oi in sorted(A):
                w = A[oi] @ v
                for b in basis:
                    w = w - np.vdot(b, w) * b
                nw = np.linalg.norm(w)
                if nw > 1e-10 and len(basis) < dE:
                    w = w / nw; basis.append(w); new.append(w)
        frontier = new
    S = np.array(basis).T
    return {oi: S.conj().T @ Aj @ S for oi, Aj in A.items()}


# ================================================================ core circuits
def build_core(cops, q, compressed=None):
    """q-qubit core (+ ancilla qubits for coherent contacts) as a Qiskit circuit V."""
    na = 0
    if compressed:
        dE = next(iter(compressed.values())).shape[0]
        na = int(np.ceil(np.log2(dE)))
    qc = QuantumCircuit(q + na)
    anc = list(range(q, q + na))
    for o in cops:
        if o[0] == "1q":
            qc.append(UnitaryGate(o[2], check_input=False), [o[1]])
        elif o[0] == "zz":
            qc.rzz(2 * o[3], o[1], o[2])
        elif o[0] == "rz":
            qc.rz(2 * o[2], o[1])
        elif o[0] == "coh":
            At = compressed[o[2]]
            d = 2 ** na
            Ap = np.zeros((d, d), complex); Ap[:At.shape[0], :At.shape[0]] = At
            E0, E1 = expm(-1j * o[3] * Ap), expm(1j * o[3] * Ap)
            M = np.zeros((2 * d, 2 * d), complex)  # index x_a + 2*j
            M[0::2, 0::2] = E0; M[1::2, 1::2] = E1
            qc.append(UnitaryGate(M, check_input=False), [o[1]] + anc)
    return qc


def echo_circuit(V, p, bflys, kind="otoc2"):
    nq = V.num_qubits
    Vd = V.inverse()
    qc = QuantumCircuit(nq)
    qc.compose(V, inplace=True)
    for b in bflys: qc.x(b)
    qc.compose(Vd, inplace=True)
    if kind == "otoc2":
        qc.z(p)
        qc.compose(V, inplace=True)
        for b in bflys: qc.x(b)
        qc.compose(Vd, inplace=True)
    qc.save_expectation_value(Pauli("I" * (nq - 1 - p) + "Z" + "I" * p), list(range(nq)))
    return qc


_SIM = {}


def _sim(precision, threads=0):
    k = (precision, threads)
    if k not in _SIM:
        _SIM[k] = AerSimulator(method="statevector", precision=precision, max_parallel_threads=threads)
    return _SIM[k]


def evaluate(circs, precision="single", threads=0):
    res = _sim(precision, threads).run(circs).result()
    return [float(np.real(res.data(i)["expectation_value"])) for i in range(len(circs))]


class _Jobs:
    """Collect core echoes; evaluate in one Aer batch or one by one on the C engine."""

    def __init__(self, q, cb, kind, backend="aer", precision="single", threads=0):
        self.q, self.cb, self.kind, self.backend = q, cb, kind, backend
        self.precision, self.threads = precision, threads
        self.items = []

    def add(self, cops, compressed=None):
        self.items.append((cops, compressed))

    def values(self):
        if self.backend == "aer":
            circs = [echo_circuit(build_core(c, self.q, x), 0, self.cb, self.kind) for c, x in self.items]
            return evaluate(circs, self.precision, self.threads)
        from engine import run_echo
        return [run_echo(c, self.q, 0, self.cb, self.kind, x, mode=self.backend, threads=self.threads or 12)
                for c, x in self.items]


# ================================================================ driver
def ccs_problem(P, q, H=4, cmax=4, seed=0, no_bath=False, precision="single", core_mode="influence",
                dist=None, threads=0, use_route=True, enumerate_all=False, L=0, dE=4,
                prescription="connected", cond_avg=False, core=None, cls=None, sobol=None, backend="aer"):
    """CCS estimate for a Problem. Returns (mean, per-history values, info)."""
    q = min(q, P.n)
    if core is None:
        core, _ = select_core(P.ops, P.n, P.probe, P.bflys, q, core_mode, dist, seed, use_route)
    bath = [a for a in range(P.n) if a not in core]
    if cls is None:
        cls = clusters(P.ops, bath, cmax)
    cb = [core.index(b) for b in P.bflys]
    info = {"core": core, "clusters": cls}
    jobs = _Jobs(q, cb, P.kind, backend, precision, threads)
    if no_bath or not cls:
        idx = {a: i for i, a in enumerate(core)}
        cops = [(o[0], idx[o[1]], o[2]) if o[0] == "1q" else ("zz", idx[o[1]], idx[o[2]], o[3])
                for o in P.ops if all(x in idx for x in o[1:-1])]
        jobs.add(cops); v = jobs.values()
        return v[0], v, info
    if enumerate_all and not L:
        ws = []
        for pr, cops in enumerate_histories(P, core, cls):
            ws.append(pr); jobs.add(cops)
        vals = jobs.values()
        info["weights"] = ws
        return float(np.dot(ws, vals) / np.sum(ws)), vals, info
    coh = select_contacts(P, core, cls, L, prescription) if L else []
    info["coherent"] = coh
    if enumerate_all:
        # every outcome sequence at the projected (non-coherent) contacts, weighted by its probability
        m = run_history(P, core, cls, np.full(len(cls), 0.5), coh)[1]["n_draws"]
        if 2 ** m > 4096:
            raise RuntimeError(f"2^{m} histories")
        ws = []
        for xs in itertools.product((0, 1), repeat=m):
            cops, inf = run_history(P, core, cls, np.full(len(cls), 0.5), coh, outcomes=xs)
            if inf["prob"] > 0:
                ws.append(inf["prob"]); jobs.add(cops, _compress(inf, dE) if coh else None)
        vals = jobs.values()
        info["weights"] = ws
        return float(np.dot(ws, vals) / np.sum(ws)), vals, info
    R = sobol if sobol is not None else qmc.Sobol(d=len(cls), scramble=True, seed=seed).random(H)
    forced = []
    fc = None
    if cond_avg:
        cons, zeta = contact_scores(P, core, cls)
        cand = [cons[i] for i in np.argsort(-zeta, kind="stable") if cons[i] not in coh]
        fc = cand[0] if cand else None
        info["cond_contact"] = fc
    for h in range(len(R)):
        if fc is None:
            cops, inf = run_history(P, core, cls, R[h][:len(cls)], coh)
            jobs.add(cops, _compress(inf, dE) if coh else None)
        else:
            # rerun forcing each outcome; weight by its conditional probability (Eq. 18)
            for x in (0, 1):
                cops2, inf2 = run_history(P, core, cls, R[h][:len(cls)], coh, force=(fc, x))
                forced.append(inf2["p_forced"])
                jobs.add(cops2, _compress(inf2, dE) if coh else None)
    vals = jobs.values()
    if fc is not None:
        per = []
        for h in range(len(R)):
            v0, v1 = vals[2 * h], vals[2 * h + 1]
            p0, p1 = forced[2 * h], forced[2 * h + 1]
            per.append((p0 * v0 + p1 * v1) / max(p0 + p1, 1e-15))
        return float(np.mean(per)), per, info
    return float(np.mean(vals)), vals, info


def ccs(U, bfly_site, probe, q, H=4, cmax=4, seed=0, no_bath=False, precision="single",
        core_mode="influence", dist=None, threads=0, kind="otoc2", **kw):
    """Back-compatible entry point (fsim_grid look-alikes)."""
    P = Problem(U, bfly_site, probe, kind)
    return ccs_problem(P, q, H=H, cmax=cmax, seed=seed, no_bath=no_bath, precision=precision,
                       core_mode=core_mode, dist=dist, threads=threads, **kw)
