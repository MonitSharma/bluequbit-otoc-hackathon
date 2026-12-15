"""Load Google's Willow OTOC circuits (Zenodo 15640503) without cirq and without executing pickled code.

The binary files are pickled cirq.Circuit objects. Unpickling normally imports and calls whatever the
file names, so we use a restricted Unpickler: an explicit allow-list of (module, name) pairs, each mapped
to an inert stand-in class (or to numpy's own scalar/dtype reconstructors). Anything else raises.
The fig4b/fig4c files are cirq JSON (despite the .pkl suffix) and are parsed with json.

Output: a list of circuits, each a list of moments, each a list of plain tuples
    ("phx", q, exponent, phase_exponent)                 PhasedXPowGate
    ("fsim", q0, q1, theta, zeta, chi, gamma, phi)       PhasedFSimGate
    ("x", q) / ("z", q)                                   Pauli operations
    ("m", q)                                              measurement
with q = (row, col) GridQubit coordinates.
"""
import io, json, os, pickle, re
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = f"{ROOT}/data/willow_raw/OTOC2_circuits"


class _Stub:
    """Inert container: records constructor args and pickled state, never runs anything."""
    def __new__(cls, *args, **kw):  # NEWOBJ passes __getnewargs__ here (e.g. GridQubit(row, col))
        o = object.__new__(cls)
        o._args, o._kw = args, kw
        return o

    def __init__(self, *args, **kw):
        self._args, self._kw = args, kw

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2:  # (dict, slots)
            d = {**(state[0] or {}), **(state[1] or {})}
        else:
            d = state
        self.__dict__.update(d if isinstance(d, dict) else {"_state": d})


def _stub(name):
    return type(name, (_Stub,), {})


_CIRQ = {
    ("cirq.circuits.circuit", "Circuit"), ("cirq.circuits.moment", "Moment"),
    ("cirq.devices.grid_qubit", "GridQubit"), ("cirq.ops.fsim_gate", "PhasedFSimGate"),
    ("cirq.ops.gate_operation", "GateOperation"), ("cirq.ops.measurement_gate", "MeasurementGate"),
    ("cirq.ops.pauli_gates", "_PauliX"), ("cirq.ops.pauli_gates", "_PauliY"), ("cirq.ops.pauli_gates", "_PauliZ"),
    ("cirq.ops.pauli_string", "SingleQubitPauliStringGateOperation"),
    ("cirq.ops.phased_x_gate", "PhasedXPowGate"), ("cirq.value.measurement_key", "MeasurementKey"),
}
_STUBS = {k: _stub(k[1]) for k in _CIRQ}


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _STUBS:
            return _STUBS[(module, name)]
        if (module, name) == ("builtins", "complex"):
            return complex
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if (module, name) in (("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")):
            return np.core.multiarray.scalar if hasattr(np, "core") else np._core.multiarray.scalar
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def _q(obj):
    d = obj.__dict__
    if "_row" in d:
        return (int(d["_row"]), int(d["_col"]))
    a = obj._args
    return (int(a[0]), int(a[1]))


def _f(x):
    return float(np.real(x))


def _op(o):
    d = o.__dict__
    gate = d.get("_gate")
    qs = d.get("_qubits")
    cls = type(o).__name__
    if cls == "SingleQubitPauliStringGateOperation":
        # cirq stores the Pauli in _pauli or inside a pauli mapping; find the Pauli stub anywhere in state
        txt = {type(v).__name__ for v in _walk(o)}
        p = "x" if "_PauliX" in txt else ("z" if "_PauliZ" in txt else ("y" if "_PauliY" in txt else None))
        q = next(_q(v) for v in _walk(o) if type(v).__name__ == "GridQubit")
        return (p, q)
    g = type(gate).__name__
    qs = [_q(x) for x in qs]
    gd = gate.__dict__
    if g == "PhasedXPowGate":
        return ("phx", qs[0], _f(gd["_exponent"]), _f(gd["_phase_exponent"]))
    if g == "PhasedFSimGate":
        return ("fsim", qs[0], qs[1], *(_f(gd[k]) for k in ("_theta", "_zeta", "_chi", "_gamma", "_phi")))
    if g == "MeasurementGate":
        return ("m", qs[0])
    if g in ("_PauliX", "_PauliZ", "_PauliY"):
        return (g[-1].lower(), qs[0])
    raise ValueError(f"unknown gate {g}")


def _walk(o, depth=0):
    if depth > 6:
        return
    if isinstance(o, _Stub):
        yield o
        for v in o.__dict__.values():
            yield from _walk(v, depth + 1)
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(k, depth + 1); yield from _walk(v, depth + 1)
    elif isinstance(o, (list, tuple, frozenset, set)):
        for v in o:
            yield from _walk(v, depth + 1)


def _from_stub_circuit(c):
    moments = c.__dict__["_moments"]
    return [[_op(o) for o in m.__dict__["_operations"]] for m in moments]


def load_pickle(path):
    with open(path, "rb") as fh:
        obj = _Restricted(fh).load()
    return [_from_stub_circuit(c) for c in obj]


# ---------------------------------------------------------------- cirq JSON (fig4b / fig4c)
def _jq(d):
    return (int(d["row"]), int(d["col"]))


def _jop(o):
    if o["cirq_type"] == "SingleQubitPauliStringGateOperation":
        return (o["pauli"]["cirq_type"][-1].lower(), _jq(o["qubit"]))
    g = o["gate"]; t = g["cirq_type"]; qs = [_jq(q) for q in o["qubits"]]
    if t == "PhasedXPowGate":
        return ("phx", qs[0], float(g["exponent"]), float(g["phase_exponent"]))
    if t == "PhasedFSimGate":
        return ("fsim", qs[0], qs[1], *(float(g[k]) for k in ("theta", "zeta", "chi", "gamma", "phi")))
    if t == "MeasurementGate":
        return ("m", qs[0])
    if t in ("_PauliX", "_PauliZ", "_PauliY"):
        return (t[-1].lower(), qs[0])
    raise ValueError(f"unknown gate {t}")


def load_json(path):
    d = json.load(open(path))
    return [[_jop(o) for o in m["operations"]] for m in d["moments"]]


# ---------------------------------------------------------------- datasets
DATASETS = {
    "40q_otoc1": ("fig3d_otoc1_40q27c/circuits_cycle_27_ideal", 27),
    "40q_otoc2": ("fig3e_otoc2_40q22c/circuits_cycle_22_ideal", 22),
    "65q_otoc2": ("fig4a_otoc2_65q23c/circuits_cycle_23_1020_iswaps", 23),
    "95q_otoc1": ("figS8_otoc1_95q29c/circuits_cycle_29_ideal", 29),
}
FIG4B = {18: 14, 23: 16, 27: 17, 31: 18, 36: 20}
FIG4B_SHIFT = {18: 2, 23: 0, 27: 1, 31: 2, 36: 2}


def load(name):
    """Return (circuits, depth). For fig4b sets use name 'fig4b_<n>q'."""
    m = re.match(r"fig4b_(\d+)q", name)
    if m:
        n = int(m.group(1)); depth = FIG4B[n]; d = f"{RAW}/fig4b_otoc2_18q_23q_27q_31q_36q/circuits_{depth}"
        idx = sorted(int(f[8:-4]) for f in os.listdir(d) if f.startswith("circuit_"))
        return [load_json(f"{d}/circuit_{i}.pkl") for i in idx], depth
    path, depth = DATASETS[name]
    return load_pickle(f"{RAW}/{path}"), depth


def reference(name):
    """Reference arrays printed in Google's run.py scripts (exact, finite-Pauli classical, or experiment)."""
    if name.startswith("fig4b_"):
        n = int(re.match(r"fig4b_(\d+)q", name).group(1))
        src = open(f"{RAW}/fig4b_otoc2_18q_23q_27q_31q_36q/run.py").read()
        m = re.search(rf"\b{n}\s*:\s*\[([^\]]*)\]", src)
        return np.array([float(x) for x in m.group(1).split(",")])
    path = {"40q_otoc1": "fig3d_otoc1_40q27c", "40q_otoc2": "fig3e_otoc2_40q22c",
            "65q_otoc2": "fig4a_otoc2_65q23c", "95q_otoc1": "figS8_otoc1_95q29c"}[name]
    src = open(f"{RAW}/{path}/run.py").read()
    key = {"40q_otoc1": "answers_precomputed", "40q_otoc2": "otoc2_subtracted_precomputed",
           "65q_otoc2": "otoc2_subtracted_experiment", "95q_otoc1": "experiment"}[name]
    m = re.search(rf"{key}\s*=\s*np\.array\(\[([^\]]*)\]\)", src)
    return np.array([float(x) for x in m.group(1).split(",")])


# ---------------------------------------------------------------- gate matrices (cirq conventions)
def phx_matrix(t, p):
    """cirq PhasedXPowGate(exponent=t, phase_exponent=p) = Z^p X^t Z^-p, global shift 0."""
    g = np.exp(1j * np.pi * t / 2); c, s = np.cos(np.pi * t / 2), np.sin(np.pi * t / 2)
    X = g * np.array([[c, -1j * s], [-1j * s, c]])
    Z = np.diag([1, np.exp(1j * np.pi * p)])
    return Z @ X @ Z.conj().T


def fsim_matrix(theta, zeta, chi, gamma, phi):
    """cirq PhasedFSimGate unitary, basis |q0 q1> with q0 the most significant bit."""
    return np.array([
        [1, 0, 0, 0],
        [0, np.exp(-1j * (gamma + zeta)) * np.cos(theta), -1j * np.exp(-1j * (gamma - chi)) * np.sin(theta), 0],
        [0, -1j * np.exp(-1j * (gamma + chi)) * np.sin(theta), np.exp(-1j * (gamma - zeta)) * np.cos(theta), 0],
        [0, 0, 0, np.exp(-1j * (2 * gamma + phi))],
    ])
