"""Diagonal (Pauli-averaged) part of second-order OTOCs, after Eqs. 21-26 of arXiv:2612.17283.

C4_diag = sum_{R,R'} p_R p_R' f(R, R'),   p_R = a_R^2,   U_s^dag B U_s = sum_R a_R R   (Eq. 24-26)
f(R, R') = <0| B_R M B_R' M B_R' M B_R |0>,  B_R = U_p^dag R U_p.

1. Pauli distribution at the cut. The butterfly is propagated backwards through the suffix U_s with coherent
   blocks of at most kmax qubits: inside a block the Pauli transfer is exact, and a transition R -> R' is
   sampled with probability |T(R', R)|^2 (Eq. 27-like). This gives a pool of Pauli strings at the cut.
2. f(R, R'). Only the light cone of the probe in the prefix matters: Pauli components outside the forward cone
   S of the probe cancel, and prefix gates outside the past cone of S cancel. On the remaining K qubits, with
   |g> = G|0> and M~ = G Z_p G^dag,
       f = <v| R' M~ R' |v>,   v = M~ R |g>,
   so each pair costs one pass of G^dag, and each distinct R two passes.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from willow_io import phx_matrix, fsim_matrix

PAULI = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1, -1])], dtype=complex)


# ---------------------------------------------------------------- gates and coherent blocks
def gate_list(w, start=0, stop=None):
    """[(qubits, matrix)] in time order; matrix basis has qubits[0] as the most significant bit."""
    out = []
    for m in w.moments[start:stop]:
        for op in m:
            if op[0] == "phx":
                out.append(((w.idx[op[1]],), phx_matrix(op[2], op[3])))
            elif op[0] == "fsim":
                out.append(((w.idx[op[1]], w.idx[op[2]]), fsim_matrix(*op[3:])))
            else:
                raise ValueError(op)
    return out


def _embed(qs, G, gq):
    """Matrix of gate G (on gq) inside the space of qubits qs (MSB first)."""
    k, kg = len(qs), len(gq)
    T = np.eye(2 ** k, dtype=complex).reshape((2,) * (2 * k))
    Gt = G.reshape((2,) * (2 * kg))
    ax = [qs.index(q) for q in gq]
    # apply G to the output legs of the identity
    T = np.tensordot(Gt, T, axes=(list(range(kg, 2 * kg)), ax))
    T = np.moveaxis(T, list(range(kg)), ax)
    return T.reshape(2 ** k, 2 ** k)


def blocks(gates, kmax):
    """Group gates (time order) into blocks of at most kmax qubits. Returns [(qubits, unitary)]."""
    B = []          # list of [qubits(list), unitary]
    last = {}       # qubit -> index of the latest block touching it
    for gq, G in gates:
        cand = max((last[q] for q in gq if q in last), default=None)
        if cand is not None:
            qs = B[cand][0]
            new = sorted(set(qs) | set(gq), key=lambda x: (x not in qs, qs.index(x) if x in qs else x))
            if len(new) <= kmax:
                U = B[cand][1]
                if len(new) > len(qs):  # extend the block's space (new qubits as less significant bits)
                    U = np.kron(U, np.eye(2 ** (len(new) - len(qs))))
                B[cand] = [new, _embed(new, G, list(gq)) @ U]
                for q in gq: last[q] = cand
                continue
        B.append([list(gq), G.astype(complex)])
        for q in gq: last[q] = len(B) - 1
    return [(tuple(q), U) for q, U in B]


_PK = {}


def _paulis(k):
    if k not in _PK:
        P = PAULI
        for _ in range(k - 1):
            P = np.einsum("aij,bkl->abikjl", P, PAULI).reshape(-1, P.shape[1] * 2, P.shape[2] * 2)
        _PK[k] = P
    return _PK[k]


def transfer_sq(U):
    """W[r', r] = |2^-k Tr(P_r' U^dag P_r U)|^2 (column-stochastic)."""
    k = int(np.log2(U.shape[0])); P = _paulis(k)
    A = np.einsum("ji,rjk,kl->ril", U.conj(), P, U)            # U^dag P_r U
    C = np.einsum("sij,rji->sr", P, A) / 2 ** k
    return np.abs(C) ** 2


# ---------------------------------------------------------------- 1. Pauli pool at the cut
def pauli_pool(w, d, n_pool=2048, kmax=4, seed=0):
    """Sample n_pool strings (ints 0..3 = I,X,Y,Z, shape (n_pool, n)) from the block-coherent approximation
    of p_R for U_s^dag X_b U_s, U_s = moments [d:] of U."""
    rng = np.random.default_rng(seed)
    S = np.zeros((n_pool, w.n), dtype=np.int64)
    S[:, w.bfly] = 1
    for qs, U in reversed(blocks(gate_list(w, d, None), kmax)):
        k = len(qs)
        W = transfer_sq(U)
        W /= W.sum(axis=0, keepdims=True)
        CW = np.cumsum(W, axis=0)
        r = np.zeros(n_pool, dtype=np.int64)
        for q in qs:
            r = 4 * r + S[:, q]
        u = rng.random(n_pool)
        rp = (u[:, None] > CW[:, r].T).sum(axis=1)
        rp = np.minimum(rp, 4 ** k - 1)
        for j in range(k - 1, -1, -1):
            S[:, qs[j]] = rp % 4; rp //= 4
    return S


# ---------------------------------------------------------------- 2. f(R, R') on the probe's light cone
def probe_cone(w, d):
    """Gates of the prefix that matter, the qubits K they act on, and the forward cone S of the probe."""
    gates = gate_list(w, 0, d)
    S = {w.probe}
    for gq, _ in gates:
        if len(gq) == 2 and (gq[0] in S or gq[1] in S):
            S |= set(gq)
    C, keep = set(S), []
    for gq, G in reversed(gates):
        if any(q in C for q in gq):
            keep.append((gq, G)); C |= set(gq)
    return keep[::-1], sorted(C), sorted(S)


class ConeSim:
    """Batched statevector on the probe's light cone K (numpy)."""

    def __init__(self, w, d, kmax=3, dtype=np.complex64):
        gates, K, S = probe_cone(w, d)
        self.K, self.S = K, S
        self.pos = {q: i for i, q in enumerate(K)}
        self.k = len(K)
        self.p = self.pos[w.probe]
        self.G = [(tuple(self.pos[q] for q in qs), U.astype(dtype)) for qs, U in blocks(gates, kmax)]
        g = np.zeros((1,) + (2,) * self.k, dtype); g[(0,) * (self.k + 1)] = 1
        self.g = self.apply(g, inverse=False)

    def apply(self, X, inverse=False):
        seq = reversed(self.G) if inverse else self.G
        for qs, U in seq:
            M = U.conj().T if inverse else U
            m = len(qs)
            T = M.reshape((2,) * (2 * m))
            X = np.tensordot(T, X, axes=(list(range(m, 2 * m)), [1 + q for q in qs]))
            X = np.moveaxis(X, list(range(m)), [1 + q for q in qs])
        return X

    def pauli(self, X, strings):
        """Apply a different Pauli string (rows of `strings`, columns in K order) to each batch element."""
        X = X.copy()
        for j in range(self.k):
            c = strings[:, j]
            idx = [slice(None)] * (self.k + 1)
            zm = (c == 3) | (c == 2)
            if zm.any():
                idx[0] = zm; idx[1 + j] = 1
                X[tuple(idx)] *= -1
                idx[1 + j] = slice(None)
            xm = (c == 1) | (c == 2)
            if xm.any():
                idx[0] = xm
                X[tuple(idx)] = np.flip(X[tuple(idx)], axis=1 + j)
            ym = c == 2
            if ym.any():
                idx = [slice(None)] * (self.k + 1); idx[0] = ym
                X[tuple(idx)] *= 1j
        return X

    def zsign(self):
        s = np.ones((2,) * self.k, dtype=np.float32); idx = [slice(None)] * self.k; idx[self.p] = 1; s[tuple(idx)] = -1
        return s

    def f_pairs(self, RK, RpK, pairs, batch=64):
        """f(R_i, R'_j) for pairs (i, j); RK, RpK: string arrays restricted to K."""
        zs = self.zsign()
        out = np.zeros(len(pairs))
        pairs = np.asarray(pairs)
        for i in np.unique(pairs[:, 0]):
            sel = np.where(pairs[:, 0] == i)[0]
            chi = self.pauli(self.g, RK[i:i + 1])
            v = self.apply(self.apply(chi, inverse=True) * zs, inverse=False)   # M~ chi
            for b0 in range(0, len(sel), batch):
                ss = sel[b0:b0 + batch]
                wv = self.pauli(np.repeat(v, len(ss), axis=0), RpK[pairs[ss, 1]])
                y = self.apply(wv, inverse=True)
                out[ss] = (np.abs(y).astype(np.float64) ** 2 * zs).reshape(len(ss), -1).sum(axis=1)
        return out


def diag_estimate(w, d, D=4096, n_pool=2048, kmax=2, seed=0, return_all=False, fan=8):
    """Estimate C4_diag with D Pauli pairs drawn from a pool of n_pool block-coherent samples."""
    pool = pauli_pool(w, d, n_pool, kmax, seed)
    sim = ConeSim(w, d)
    rng = np.random.default_rng(seed + 1)
    # each first string gets `fan` second strings: (D/fan) first strings, all uniform on the pool
    first = rng.integers(n_pool, size=max(1, D // fan))
    pairs = np.stack([np.repeat(first, fan)[:D], rng.integers(n_pool, size=len(first) * fan)[:D]], axis=1)
    RK = pool[:, sim.K]
    # repeated pairs are evaluated once (restricted strings), weighted by multiplicity
    keys = np.concatenate([RK[pairs[:, 0]], RK[pairs[:, 1]]], axis=1)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    u_i = uniq[:, :sim.k]; u_j = uniq[:, sim.k:]
    Ri, ii = np.unique(u_i, axis=0, return_inverse=True)
    fu = sim.f_pairs(Ri, u_j, np.stack([ii.ravel(), np.arange(len(uniq))], axis=1))
    f = fu[inv.ravel()]
    if return_all:
        return float(f.mean()), f, dict(K=sim.k, S=len(sim.S), unique=len(uniq))
    return float(f.mean())


# ---------------------------------------------------------------- first-order OTOC from coherent blocks
def pauli_strings(w, t1, n, kmax=3, seed=0):
    """Butterfly evolved back to moment t1 (same block-coherent sampler as the pool)."""
    return pauli_pool(w, t1, n, kmax, seed)


def pick_cut(w, kmax_cone=16):
    """Largest prefix cut whose probe light cone has at most kmax_cone qubits."""
    best = 1
    for t in range(1, len(w.moments)):
        if len(probe_cone(w, t)[1]) <= kmax_cone:
            best = t
        else:
            break
    return best


def otoc1_blocks(w, t1=None, n=65536, kmax=3, kcone=16, seed=0, batch=256):
    """C2 ~ sum_R p_R <0| B_R M B_R M |0>, B_R = U_p^dag R U_p, with p_R from block-coherent transfer through
    moments [t1:], and the probe's light cone of the prefix [0:t1] treated exactly (interference across the
    cut is neglected; interference inside blocks and inside the prefix cone is kept)."""
    t1 = pick_cut(w, kcone) if t1 is None else t1
    S = pauli_strings(w, t1, n, kmax, seed)
    sim = ConeSim(w, t1)
    RK = S[:, sim.K]
    uniq, cnt = np.unique(RK, axis=0, return_counts=True)
    zs = sim.zsign()
    w0 = sim.apply(sim.g, inverse=True) * zs
    w0 = sim.apply(w0, inverse=False)                      # M~ |g>
    h = np.zeros(len(uniq))
    for b0 in range(0, len(uniq), batch):
        Rb = uniq[b0:b0 + batch]
        x = sim.apply(sim.pauli(np.repeat(sim.g, len(Rb), 0), Rb), inverse=True)
        y = sim.apply(sim.pauli(np.repeat(w0, len(Rb), 0), Rb), inverse=True)
        h[b0:b0 + batch] = np.real((x.conj() * y * zs).reshape(len(Rb), -1).sum(axis=1))
    return float(np.dot(cnt, h) / cnt.sum()), dict(t1=t1, K=sim.k, unique=len(uniq))
