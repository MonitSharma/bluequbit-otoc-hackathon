"""Turn Google's Willow OTOC circuits into Qiskit circuits, and build exact echo references.

A Willow circuit (from willow_io) is: U (2*depth moments), butterfly X's, U^-1, [Z probe, U, X's, U^-1], measure.
We keep only U, the butterfly qubits and the probe; every echo is rebuilt here.

    OTOC1      C2 = <0| B M B M |0>           = <Z_p> after  U, X_b, U^dag
    OTOC2      C4 = <0| (B M)^4 |0>           = <Z_p> after  U, X_b, U^dag, Z_p, U, X_b, U^dag
    OTOC2 with Pauli insertion at moment cut d (Google's diagonal estimator, Eq. 23 of the CCS paper):
               B_P = U_p^dag P U_s^dag X_b U_s P U_p,   value <0| B_P M B_P' M B_P' M B_P |0>
"""
import os, sys
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator
sys.path.insert(0, os.path.dirname(__file__))
from willow_io import load, reference, phx_matrix, fsim_matrix, FIG4B_SHIFT

SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


class WillowCircuit:
    def __init__(self, moments, depth):
        qs = sorted({q for m in moments for op in m for q in op[1:] if isinstance(q, tuple)})
        self.qubits = qs
        self.idx = {q: i for i, q in enumerate(qs)}
        self.n = len(qs)
        self.depth = depth
        self.moments = moments[:2 * depth]
        self.bfly = [self.idx[op[1]] for op in moments[2 * depth] if op[0] == "x"]
        self.probe = self.idx[moments[-1][0][1]]
        assert moments[-1][0][0] == "m"

    def U(self, start=0, stop=None):
        """Qiskit circuit for moments [start:stop] of U (all n qubits)."""
        qc = QuantumCircuit(self.n)
        for m in self.moments[start:stop]:
            for op in m:
                if op[0] == "phx":
                    qc.append(UnitaryGate(phx_matrix(op[2], op[3]), check_input=False), [self.idx[op[1]]])
                elif op[0] == "fsim":
                    # cirq basis |q0 q1>, q0 most significant; Qiskit's first qarg is least significant
                    M = SWAP @ fsim_matrix(*op[3:]) @ SWAP
                    qc.append(UnitaryGate(M, check_input=False), [self.idx[op[1]], self.idx[op[2]]])
                else:
                    raise ValueError(op)
        return qc


def circuits(name):
    C, depth = load(name)
    return [WillowCircuit(c, depth) for c in C]


def cut(name, depth):
    """Pauli insertion moment used in Google's run.py for this dataset."""
    if name.startswith("fig4b_"):
        n = int(name[6:-1]); return depth // 2 + FIG4B_SHIFT[n]
    return depth // 2 + {"40q_otoc2": 2, "65q_otoc2": 1}[name]


# ---------------------------------------------------------------- exact (full statevector) echoes
def _z(n, p):
    return Pauli("I" * (n - 1 - p) + "Z" + "I" * p)


def _B(w, P=None, d=None):
    """Butterfly B (or B_P with Pauli string P inserted at moment d), as a circuit."""
    n = w.n
    qc = QuantumCircuit(n)
    if P is None:
        U = w.U(); qc.compose(U, inplace=True)
        for b in w.bfly: qc.x(b)
        qc.compose(U.inverse(), inplace=True)
        return qc
    Up, Us = w.U(0, d), w.U(d, None)
    qc.compose(Up, inplace=True); _pauli(qc, P); qc.compose(Us, inplace=True)
    for b in w.bfly: qc.x(b)
    qc.compose(Us.inverse(), inplace=True); _pauli(qc, P); qc.compose(Up.inverse(), inplace=True)
    return qc


def _pauli(qc, P):
    for i, c in enumerate(P):
        if c == 1: qc.x(i)
        elif c == 2: qc.y(i)
        elif c == 3: qc.z(i)


def echo_otoc1(w):
    qc = _B(w); qc.save_expectation_value(_z(w.n, w.probe), list(range(w.n))); return qc


def echo_otoc2(w, P1=None, P2=None, d=None):
    B1 = _B(w, P1, d); B2 = B1 if P1 is None else _B(w, P2, d)
    qc = QuantumCircuit(w.n)
    qc.compose(B1, inplace=True); qc.z(w.probe); qc.compose(B2, inplace=True)
    qc.save_expectation_value(_z(w.n, w.probe), list(range(w.n)))
    return qc


def run_exact(qcs, precision="double", threads=0):
    sim = AerSimulator(method="statevector", precision=precision, max_parallel_threads=threads)
    res = sim.run(qcs).result()
    return [float(np.real(res.data(i)["expectation_value"])) for i in range(len(qcs))]
