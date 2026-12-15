"""ctypes wrapper for sv.c (compiled on first use with the system C compiler).

run_echo(cops, q, probe, bflys, kind, compressed=None, mode="fp32"|"int8", threads=N) -> <Z_p>
cops: the core op list from ccs.run_history: ('1q', i, M), ('zz', i, j, g), ('rz', i, t), ('coh', i, key, g)
"""
import ctypes, os, subprocess
import numpy as np
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, LIB = f"{HERE}/sv.c", f"{HERE}/libsv.dylib"


def _build():
    if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
        subprocess.check_call(["cc", "-O3", "-mcpu=native", "-ffast-math", "-shared", "-fPIC", "-o", LIB, SRC, "-lpthread", "-framework", "Accelerate"])
    return ctypes.CDLL(LIB)


class Op(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("a", ctypes.c_int), ("b", ctypes.c_int), ("k", ctypes.c_int),
                ("p", ctypes.c_double * 64)]


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = _build()
        _lib.sv_create.restype = ctypes.c_void_p
        _lib.sv_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _lib.sv_free.argtypes = [ctypes.c_void_p]
        _lib.sv_reset.argtypes = [ctypes.c_void_p]
        _lib.sv_run.argtypes = [ctypes.c_void_p, ctypes.POINTER(Op), ctypes.c_int]
        _lib.sv_run.restype = ctypes.c_int
        _lib.sv_expect_z.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        _lib.sv_expect_z.restype = ctypes.c_double
        assert _lib.sv_op_size() == ctypes.sizeof(Op)
    return _lib


def _u(op, a, M):
    op.type, op.a = 0, a
    for i, v in enumerate(np.asarray(M, complex).reshape(-1)):
        op.p[2 * i], op.p[2 * i + 1] = v.real, v.imag


def _program(cops, na, compressed, inverse=False):
    """C op list for V (or V^dag) with core qubit i on bit i + na, ancilla on bits 0..na-1."""
    seq = list(reversed(cops)) if inverse else cops
    out = (Op * len(seq))()
    for o, c in zip(out, seq):
        if c[0] == "1q":
            _u(o, c[1] + na, c[2].conj().T if inverse else c[2])
        elif c[0] == "zz":
            o.type, o.a, o.b = 1, c[1] + na, c[2] + na; o.p[0] = -c[3] if inverse else c[3]
        elif c[0] == "rz":
            o.type, o.a = 2, c[1] + na; o.p[0] = -c[2] if inverse else c[2]
        elif c[0] == "coh":
            At = compressed[c[2]]; d = 2 ** na
            Ap = np.zeros((d, d), complex); Ap[:At.shape[0], :At.shape[0]] = At
            g = -c[3] if inverse else c[3]
            E0, E1 = expm(-1j * g * Ap), expm(1j * g * Ap)
            o.type, o.a, o.k = 3, c[1] + na, na
            for m, E in enumerate((E0, E1)):
                for i, v in enumerate(E.reshape(-1)):
                    o.p[m * 2 * d * d + 2 * i], o.p[m * 2 * d * d + 2 * i + 1] = v.real, v.imag
    return out


def _paulis(qs, kind):
    arr = (Op * len(qs))()
    X = np.array([[0, 1], [1, 0]], complex)
    for o, a in zip(arr, qs):
        if kind == "x":
            _u(o, a, X)
        else:
            o.type, o.a = 4, a
    return arr


class Engine:
    """Reusable state buffer (allocation of a 2^q state is the expensive part)."""

    def __init__(self, nbits, mode="fp32", threads=12):
        self.L = lib()
        self.nbits, self.mode = nbits, mode
        self.h = self.L.sv_create(max(nbits, 5), 0 if mode == "fp32" else 1, threads)
        if not self.h:
            raise MemoryError(f"cannot allocate {nbits}-qubit state ({mode})")

    def __del__(self):
        if getattr(self, "h", None):
            self.L.sv_free(self.h); self.h = None

    def run(self, prog):
        return self.L.sv_run(self.h, prog, len(prog))

    def echo(self, cops, q, probe, bflys, kind="otoc2", compressed=None):
        na = 0
        if compressed:
            na = int(np.ceil(np.log2(next(iter(compressed.values())).shape[0])))
        V, Vd = _program(cops, na, compressed), _program(cops, na, compressed, inverse=True)
        X = _paulis([b + na for b in bflys], "x")
        self.L.sv_reset(self.h)
        passes = 0
        for part in ([V, X, Vd, _paulis([probe + na], "z"), V, X, Vd] if kind == "otoc2" else [V, X, Vd]):
            passes += self.run(part)
        nrm = ctypes.c_double()
        z = self.L.sv_expect_z(self.h, probe + na, ctypes.byref(nrm))
        self.passes = passes
        return z, nrm.value


_ENGINES = {}


def run_echo(cops, q, probe, bflys, kind="otoc2", compressed=None, mode="fp32", threads=12):
    na = int(np.ceil(np.log2(next(iter(compressed.values())).shape[0]))) if compressed else 0
    key = (q + na, mode, threads)
    if key not in _ENGINES:
        _ENGINES.clear()  # keep one state buffer alive at a time
        _ENGINES[key] = Engine(q + na, mode, threads)
    return _ENGINES[key].echo(cops, q, probe, bflys, kind, compressed)[0]
