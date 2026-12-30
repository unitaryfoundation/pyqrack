# (C) Daniel Strano and the Qrack contributors 2017-2026. All rights reserved.
#
# QrackBridge: bridged patching, backed by Qrack's native QBridge.
#
# By (Anthropic) Claude and Dan Strano
#
# The qubits are split into `patches` contiguous blocks (equal up to the remainder; the last
# qubit_count % patches blocks get one more), each simulated exactly by its own Qrack engine. Patches
# sit on a 1D chain (a ring with wrap=True and 3+ patches) and share "bond" qubits only with their
# nearest neighbours: the state is a matrix-product state whose sites are whole state-vector simulators.
# Gates within a patch, including multiply-controlled gates and arithmetic, run natively, and leave every bond as it
# was. A two-qubit gate between patches is split exactly into at most 4 products of
# one-qubit operators and applied to the patch tensors on the host, growing the bonds there; a multiply-controlled
# gate or an addition over any number of patches is a sum of 2 products at each cut (4, for a controlled addition),
# so it costs about as much as a CNOT over the same cuts. Each cut is
# then recompressed to at most 2^max_bonds Schmidt components (greedy, or Born-rule groups) before being
# written back, so patch engines never need ancilla qubits beyond their bonds.
#
# Same API as the pure-Python reference implementation (pyqrack.QrackPyBridge), plus pauli_expectation()
# and run_qiskit_circuit() (needs the optional Qiskit dependency).
# If the loaded Qrack library predates QBridge, pyqrack.QrackBridge is QrackPyBridge instead.
#
# Use of this source code is governed by an MIT-style license that can be
# found in the LICENSE file or at https://opensource.org/licenses/MIT.

import cmath
import contextlib
import ctypes
import math
import os

import numpy as np

from .qrack_system import Qrack
from .qrack_gate_alu import QrackGateAlu
from .qrack_simulator import QrackSimulator

_IS_QISKIT_AVAILABLE = True
try:
    from qiskit.circuit import ClassicalRegister, ControlledGate, QuantumCircuit
    from qiskit.quantum_info import Operator
except ImportError:
    _IS_QISKIT_AVAILABLE = False

_SQ = 1 / math.sqrt(2)
_X = [0, 1, 1, 0]
_Y = [0, -1j, 1j, 0]
_Z = [1, 0, 0, -1]
_H = [_SQ, _SQ, _SQ, -_SQ]
_S = [1, 0, 0, 1j]
_ADJS = [1, 0, 0, -1j]
_T = [1, 0, 0, complex(_SQ, _SQ)]
_ADJT = [1, 0, 0, complex(_SQ, -_SQ)]


def _mtrx_byref(m):
    flat = []
    for c in m:
        c = complex(c)
        flat += [c.real, c.imag]
    return (ctypes.c_double * 8)(*flat)


def _ulonglong_byref(a):
    return (ctypes.c_ulonglong * len(a))(*a)


# Does the loaded Qrack library have QBridge's multi-qubit gates, and its ALU?
_HAS_NATIVE_MULTI = hasattr(Qrack.qrack_lib, "qbridge_ucmtrx")
_HAS_NATIVE_ALU = hasattr(Qrack.qrack_lib, "qbridge_mcadd")


class QrackBridge(QrackGateAlu):
    """Bridged patching on native Qrack patches (see module docstring).

    Has QrackSimulator's ALU API (add, mul, muln, pown, lda, ...). A call whose qubits all share one patch runs on
    that patch's native ALU, without affecting any bond. add, sub, mcadd and mcsub are also native across patches,
    in one sweep, if the register runs through its patches in order (its controls can be anywhere). Every other call
    is decomposed (see pyqrack.qrack_gate_alu) into those additions and multiply-controlled gates. Set
    alu_deferred = True to run each decomposed call as one deferred() block, which truncates once, at its end.
    (With a Qrack library that predates QBridge's ALU, every call is decomposed into Toffolis and CNOTs.)

    For expected XEB across different 2D nearest-neighbor experiments, see the data set, regression model,
    and calculator at https://tinyurl.com/qrackacexeb.

    Args:
        qubit_count: number of logical qubits
        max_bonds: bond qubits per cut (bond dimension 2^max_bonds)
        seed: sampler seed (None: random)
        truncation: "greedy" (keep the largest Schmidt values) or "born" (Born-rule group selection)
        patches: number of patches (default 2: one cut, all-to-all coupling)
        wrap: close the patch chain into a ring (3+ patches)
        lazy_bonds: extra bond qubits a cut may buffer before a truncating sweep (0 = eager)
        fit_sweeps: after a sweep truncates 2 cuts or more, refit the patches to the state from before it, in up to
            this many round trips (0 = off). Use it with lazy_bonds, and 3 or more patches: one cut alone is already
            truncated optimally. The state from before truncation stays in host memory for it.
        max_patch_qubits: optional cap on any patch's total width that also forces a sweep
        is_*: engine layers for every patch, as for QrackSimulator
    """

    def __init__(
        self,
        qubit_count,
        max_bonds=6,
        seed=None,
        truncation="greedy",
        patches=2,
        wrap=False,
        lazy_bonds=0,
        max_patch_qubits=None,
        _clone=None,
        is_tensor_network=True,
        is_schmidt_decompose=True,
        is_schmidt_decompose_multi=False,
        is_stabilizer_hybrid=False,
        is_binary_decision_tree=False,
        is_paged=True,
        is_cpu_gpu_hybrid=True,
        is_gpu=True,
        fit_sweeps=0,
    ):
        self.bid = None
        if _clone is not None:
            self.bid = Qrack.qrack_lib.init_qbridge_clone(_clone.bid)
            for k in ("n", "P", "ring", "max_bonds", "lazy_bonds", "max_patch_qubits", "truncation", "fit_sweeps"):
                setattr(self, k, getattr(_clone, k))
            self._throw_if_error()
            self._partition()
            return
        if truncation not in ("greedy", "born"):
            raise ValueError("truncation must be 'greedy' or 'born'")
        if not 1 <= patches <= qubit_count:
            raise ValueError("need 1 <= patches <= qubit_count")
        if lazy_bonds < 0:
            raise ValueError("lazy_bonds must be >= 0")
        if fit_sweeps < 0:
            raise ValueError("fit_sweeps must be >= 0")
        if fit_sweeps and not hasattr(Qrack.qrack_lib, "qbridge_set_fit_sweeps"):
            raise RuntimeError("fit_sweeps needs a newer Qrack library.")
        self.fit_sweeps = fit_sweeps
        self.n = qubit_count
        self.P = patches
        self.ring = bool(wrap) and patches >= 3
        self.max_bonds = max_bonds
        self.lazy_bonds = lazy_bonds
        self.max_patch_qubits = max_patch_qubits
        self.truncation = truncation
        if seed is None:
            seed = int.from_bytes(os.urandom(8), "little")
        self.bid = Qrack.qrack_lib.init_qbridge(
            qubit_count,
            max_bonds,
            patches,
            bool(wrap),
            truncation == "born",
            lazy_bonds,
            max_patch_qubits or 0,
            seed & ((1 << 64) - 1),
            is_tensor_network,
            is_schmidt_decompose_multi,
            is_schmidt_decompose,
            is_stabilizer_hybrid,
            is_binary_decision_tree,
            is_paged,
            is_cpu_gpu_hybrid,
            is_gpu,
        )
        self._throw_if_error()
        if fit_sweeps:
            Qrack.qrack_lib.qbridge_set_fit_sweeps(self.bid, fit_sweeps)
            self._throw_if_error()
        self._partition()

    def _partition(self):
        base, rem = divmod(self.n, self.P)
        sizes = [base + (1 if p >= self.P - rem else 0) for p in range(self.P)]
        self.start = [sum(sizes[:p]) for p in range(self.P)]
        self.part = [list(range(self.start[p], self.start[p] + sizes[p])) for p in range(self.P)]
        self.side = {q: (p, i) for p, qs in enumerate(self.part) for i, q in enumerate(qs)}

    def __del__(self):
        if getattr(self, "bid", None) is not None:
            Qrack.qrack_lib.destroy_qbridge(self.bid)
            self.bid = None

    def _throw_if_error(self):
        if Qrack.qrack_lib.get_qbridge_error(self.bid) != 0:
            raise RuntimeError("QrackBridge C++ library raised exception.")

    def clone(self):
        return QrackBridge(None, _clone=self)

    def num_qubits(self):
        return self.n

    # --- statistics ----------------------------------------------------------

    @property
    def fidelity_estimate(self):
        return Qrack.qrack_lib.qbridge_get_fidelity_estimate(self.bid)

    @property
    def truncations(self):
        return Qrack.qrack_lib.qbridge_get_truncations(self.bid)

    @property
    def flushes(self):
        return Qrack.qrack_lib.qbridge_get_flushes(self.bid)

    @property
    def peak_bonds(self):
        return Qrack.qrack_lib.qbridge_get_peak_bonds(self.bid)

    @property
    def peak_patch_qubits(self):
        """Widest patch engine allocated so far (data + bond qubits). Bridged gates grow bonds on the
        host, so this stays at most data qubits + max_bonds per cut, except when an in-patch gate
        lands inside an open deferred() block or lazy buffer."""
        return Qrack.qrack_lib.qbridge_get_peak_patch_qubits(self.bid)

    @property
    def bond(self):
        """Live bond qubits per cut (cut c joins patch c to patch c + 1, mod P on a ring)."""
        c = Qrack.qrack_lib.qbridge_get_cut_count(self.bid)
        out = (ctypes.c_ulonglong * max(c, 1))()
        Qrack.qrack_lib.qbridge_get_bonds(self.bid, out)
        return [int(out[i]) for i in range(c)]

    # --- single-qubit gates --------------------------------------------------

    def mtrx(self, m, q):
        Qrack.qrack_lib.qbridge_mtrx(self.bid, _mtrx_byref(m), q)
        self._throw_if_error()

    def u(self, q, th, ph, lm):
        Qrack.qrack_lib.qbridge_u(self.bid, q, th, ph, lm)
        self._throw_if_error()

    def x(self, q):
        self.mtrx(_X, q)

    def y(self, q):
        self.mtrx(_Y, q)

    def z(self, q):
        self.mtrx(_Z, q)

    def h(self, q):
        self.mtrx(_H, q)

    def s(self, q):
        self.mtrx(_S, q)

    def adjs(self, q):
        self.mtrx(_ADJS, q)

    def t(self, q):
        self.mtrx(_T, q)

    def adjt(self, q):
        self.mtrx(_ADJT, q)

    # --- controlled gates, local or bridged ----------------------------------
    # Any number of controls, in any patches (with older Qrack libraries, one control across patches).

    def mcmtrx(self, c, m, t):
        Qrack.qrack_lib.qbridge_mcmtrx(self.bid, len(c), _ulonglong_byref(c), _mtrx_byref(m), t)
        self._throw_if_error()

    def macmtrx(self, c, m, t):
        Qrack.qrack_lib.qbridge_macmtrx(self.bid, len(c), _ulonglong_byref(c), _mtrx_byref(m), t)
        self._throw_if_error()

    def mcx(self, c, t): self.mcmtrx(c, _X, t)
    def mcy(self, c, t): self.mcmtrx(c, _Y, t)
    def mcz(self, c, t): self.mcmtrx(c, _Z, t)
    def macx(self, c, t): self.macmtrx(c, _X, t)
    def macy(self, c, t): self.macmtrx(c, _Y, t)
    def macz(self, c, t): self.macmtrx(c, _Z, t)

    def mch(self, c, t): self.mcmtrx(c, _H, t)
    def mcs(self, c, t): self.mcmtrx(c, _S, t)
    def mct(self, c, t): self.mcmtrx(c, _T, t)
    def mcadjs(self, c, t): self.mcmtrx(c, _ADJS, t)
    def mcadjt(self, c, t): self.mcmtrx(c, _ADJT, t)
    def mach(self, c, t): self.macmtrx(c, _H, t)
    def macs(self, c, t): self.macmtrx(c, _S, t)
    def mact(self, c, t): self.macmtrx(c, _T, t)
    def macadjs(self, c, t): self.macmtrx(c, _ADJS, t)
    def macadjt(self, c, t): self.macmtrx(c, _ADJT, t)

    @staticmethod
    def _cu_mtrx(th, ph, la, gm):
        c, s = math.cos(th / 2), math.sin(th / 2)
        g = cmath.exp(1j * gm)
        return [g * c, -g * s * cmath.exp(1j * la), g * s * cmath.exp(1j * ph), g * c * cmath.exp(1j * (ph + la))]

    def mcu(self, c, t, th, ph, la, gm=0.0): self.mcmtrx(c, QrackBridge._cu_mtrx(th, ph, la, gm), t)
    def macu(self, c, t, th, ph, la, gm=0.0): self.macmtrx(c, QrackBridge._cu_mtrx(th, ph, la, gm), t)

    def ccx(self, a, b, t): self.mcx([a, b], t)
    def ccz(self, a, b, t): self.mcz([a, b], t)

    def _native_multi(self, name, *args):
        if not _HAS_NATIVE_MULTI:
            raise RuntimeError("The loaded Qrack library predates QBridge's %s." % name)
        getattr(Qrack.qrack_lib, "qbridge_" + name)(self.bid, *args)
        self._throw_if_error()

    def ucmtrx(self, c, m, t, p):
        """Apply m to t where controls c match permutation p (bit i of p: required value of c[i])."""
        self._native_multi("ucmtrx", len(c), _ulonglong_byref(c), _mtrx_byref(m), t, p)

    def multiplex1_mtrx(self, c, t, m):
        """Apply the 2x2 matrix m[4 * p : 4 * p + 4] to t, for each permutation p of the controls c."""
        if len(m) < (4 << len(c)):
            raise ValueError("Multiplex matrix 'm' must contain at least (4 * 2 ** len(c)) elements.")
        flat = [x for z in m for x in (complex(z).real, complex(z).imag)]
        self._native_multi("multiplex1_mtrx", len(c), _ulonglong_byref(c), t, (ctypes.c_double * len(flat))(*flat))

    def cswap(self, c, a, b):
        """Swap a and b, controlled on all of c."""
        self._native_multi("cswap", len(c), _ulonglong_byref(c), a, b)

    def acswap(self, c, a, b):
        """Swap a and b, if all of c are |0>."""
        self._native_multi("acswap", len(c), _ulonglong_byref(c), a, b)

    def phase_parity(self, la, q):
        """Relative phase e^(i * la) on odd parity of qubits q (in any patches; one sweep)."""
        self._native_multi("phase_parity", la, len(q), _ulonglong_byref(q))

    def qft(self, qs):
        """Quantum Fourier transform, as QrackSimulator.qft() (across patches: at most one sweep per qubit)."""
        self._native_multi("qft", len(qs), _ulonglong_byref(qs))

    def iqft(self, qs):
        """Inverse of qft()."""
        self._native_multi("iqft", len(qs), _ulonglong_byref(qs))

    def cx(self, a, b): self.mcx([a], b)
    def cy(self, a, b): self.mcy([a], b)
    def cz(self, a, b): self.mcz([a], b)

    # --- two-qubit gates (ship-and-return across patches: 2 bonds per cut, one sweep) ----------

    def swap(self, a, b):
        Qrack.qrack_lib.qbridge_swap(self.bid, a, b)
        self._throw_if_error()

    def iswap(self, a, b):
        Qrack.qrack_lib.qbridge_iswap(self.bid, a, b)
        self._throw_if_error()

    def adjiswap(self, a, b):
        Qrack.qrack_lib.qbridge_adjiswap(self.bid, a, b)
        self._throw_if_error()

    def fsim(self, th, ph, a, b):
        Qrack.qrack_lib.qbridge_fsim(self.bid, th, ph, a, b)
        self._throw_if_error()

    # --- ALU host hooks (see pyqrack.qrack_gate_alu) ---------------------------

    # Run each decomposed ALU call as one deferred() block? (Bonds then grow without limit until its end.)
    alu_deferred = False

    # Use the patch engines' native ALU? (False decomposes every call other than additions, e.g. for A/B timing: on a CPU,
    # gates can be faster for registers of a few qubits.)
    alu_native = True

    def _alu_context(self):
        return self.deferred() if self.alu_deferred else contextlib.nullcontext()

    def _alu_patch_of(self, q):
        return self.side[q][0]

    def _alu_is_ordered(self, q):
        """Does register q run through its patches in order, so its carry crosses each cut at most once?"""
        p = [self.side[x][0] for x in q]
        if self.ring and len(set(p)) > 1:
            # The library takes the shortest arc; accept only what cannot depend on that.
            return len(set(p)) == 2 and sum(x != y for x, y in zip(p, p[1:])) == 1
        return p == sorted(p) or p == sorted(p, reverse=True)

    @staticmethod
    def _alu_trim(a, bits):
        a %= 1 << len(bits)
        low = (a & -a).bit_length() - 1 if a else len(bits)
        return a >> low, list(bits[low:])

    def _alu_native(self, method, qubits, args):
        if not _HAS_NATIVE_ALU or not qubits:
            return False
        is_add = method in ("add", "sub", "mcadd", "mcsub")
        if is_add:
            # Bits below the lowest set bit of the constant are not involved.
            a, bits = self._alu_trim(int(args[0]), args[-1])
            controls = list(args[1]) if method.startswith("mc") else []
            if not a:
                return True
            qubits, args = controls + bits, (a, controls, bits)
        elif not self.alu_native:
            return False
        if len({self.side[q][0] for q in qubits}) > 1 and not (is_add and self._alu_is_ordered(args[-1])):
            return False

        def reg(q):
            return len(q), _ulonglong_byref(q)

        def longs(*v):
            n = max(1, max((x.bit_length() + 63) // 64 for x in v))
            return (n, *[_ulonglong_byref([(x >> (64 * i)) & ((1 << 64) - 1) for i in range(n)]) for x in v])

        def table(qv, t, n_index):
            if len(t) < (1 << n_index):
                raise ValueError("%s() needs a table of %d entries." % (method, 1 << n_index))
            mask = (1 << len(qv)) - 1
            return QrackSimulator._to_ubyte(len(qv), [int(x) & mask for x in t])

        name = method
        if is_add:
            a, c, q = args
            name = method if method.startswith("mc") else "mc" + method
            out = (*longs(a), *reg(c), *reg(q))
        elif method in ("adds", "subs"):
            a, s, q = args
            out = (*longs(int(a) % (1 << len(q))), s, *reg(q))
        elif method in ("mul", "div", "mcmul", "mcdiv"):
            a, c, q, o = args if method.startswith("mc") else (args[0], [], *args[1:])
            name = method if method.startswith("mc") else "mc" + method
            if a < 0:
                return False
            out = (*longs(int(a)), *reg(c), *reg(q), _ulonglong_byref(o))
        elif method in ("muln", "divn", "pown", "mcmuln", "mcdivn", "mcpown"):
            a, c, m, q, o = args if method.startswith("mc") else (args[0], [], *args[1:])
            name = method if method.startswith("mc") else "mc" + method
            QrackGateAlu._alu_check_modn(m, o)
            aa, mm = int(a) % int(m), int(m)
            if a == 1:
                aa = 1  # (As QrackSimulator, even if m == 1)
            na, pa, pm = longs(aa, mm)
            out = (na, pa, *reg(c), pm, *reg(q), _ulonglong_byref(o))
        elif method == "lda":
            qi, qv, t = args
            out = (*reg(qi), *reg(qv), table(qv, t, len(qi)))
        elif method in ("adc", "sbc"):
            s, qi, qv, t = args
            out = (s, *reg(qi), *reg(qv), table(qv, t, len(qi)))
        elif method == "hash":
            q, t = args
            out = (*reg(q), table(q, t, len(q)))
        else:
            return False
        getattr(Qrack.qrack_lib, "qbridge_" + name)(self.bid, *out)
        self._throw_if_error()
        return True

    def _alu_add_const(self, a, bits, controls=(), perm=None):
        # The building block of every decomposed ALU call: one native controlled addition, if possible.
        controls = list(controls)
        a, bits = self._alu_trim(a, bits)
        if not a:
            return
        if not _HAS_NATIVE_ALU or not self._alu_is_ordered(bits):
            super()._alu_add_const(a, bits, controls, perm)
            return
        flips = [] if perm is None else [c for i, c in enumerate(controls) if not ((perm >> i) & 1)]
        for q in flips:
            self.x(q)
        self._alu_native("mcadd", controls + bits, (a, controls, bits))
        for q in flips:
            self.x(q)

    def _alu_phase(self, theta, q):
        self.mtrx([1, 0, 0, cmath.exp(1j * theta)], q)

    def _alu_mcx_native(self, c, t):
        # QBridge runs any multiply-controlled gate as one operation. (Older versions: only within one patch.)
        if _HAS_NATIVE_MULTI:
            self.mcx(c, t)
            return True
        p = self.side[t][0]
        if len(c) > 1 and all(self.side[x][0] == p for x in c):
            self.mcx(c, t)
            return True
        return False

    def _alu_ccx(self, c1, c2, t):
        if self._alu_mcx_native([c1, c2], t):
            return
        # Exact Toffoli from CNOTs, H and T
        self.h(t)
        self.cx(c2, t)
        self.adjt(t)
        self.cx(c1, t)
        self.t(t)
        self.cx(c2, t)
        self.adjt(t)
        self.cx(c1, t)
        self.t(t)
        self.h(t)
        self.t(c2)
        self.cx(c1, c2)
        self.t(c1)
        self.adjt(c2)
        self.cx(c1, c2)

    # --- truncation control --------------------------------------------------

    @contextlib.contextmanager
    def deferred(self):
        """Truncate once, after the whole block, never inside it (e.g. around a transversal logical
        gate); inside, bridged gates are recompressed only exactly. Nests."""
        Qrack.qrack_lib.qbridge_begin_deferred(self.bid)
        try:
            yield self
        finally:
            Qrack.qrack_lib.qbridge_end_deferred(self.bid)
            self._throw_if_error()

    def flush(self):
        """Truncate any buffered bonds back to max_bonds now (readout does this automatically)."""
        Qrack.qrack_lib.qbridge_flush(self.bid)
        self._throw_if_error()

    # --- readout -----------------------------------------------------------------

    def measure_shots(self, qubits, shots):
        """Exact samples of the stored state (not collapsed); bit j of each result is qubits[j].

        Any number of qubits: past 64, results are Python ints assembled from 64-bit words.
        """
        qubits = list(qubits)
        if len(qubits) > 64:
            words = (len(qubits) + 63) >> 6
            out = (ctypes.c_ulonglong * (shots * words))()
            Qrack.qrack_lib.qbridge_measure_shots_words(self.bid, len(qubits), _ulonglong_byref(qubits), shots, out)
            self._throw_if_error()
            results = []
            for s in range(shots):
                v = 0
                for k in range(words):
                    v |= int(out[s * words + k]) << (64 * k)
                results.append(v)
            return results
        out = (ctypes.c_ulonglong * shots)()
        Qrack.qrack_lib.qbridge_measure_shots(self.bid, len(qubits), _ulonglong_byref(qubits), shots, out)
        self._throw_if_error()
        return list(out)

    # --- mid-circuit measurement ---------------------------------------------------

    def prob(self, q):
        """Exact probability that qubit q measures |1> (flushes buffered bonds)."""
        result = Qrack.qrack_lib.qbridge_prob(self.bid, q)
        self._throw_if_error()
        return result

    def m(self, q):
        """Measure qubit q in the Z basis and collapse the stored state; returns the result (0 or 1)."""
        result = Qrack.qrack_lib.qbridge_m(self.bid, q)
        self._throw_if_error()
        return int(result)

    def force_m(self, q, r):
        """Post-select result r on qubit q, collapsing the stored state (error if r has zero probability)."""
        result = Qrack.qrack_lib.qbridge_force_m(self.bid, q, bool(r))
        self._throw_if_error()
        return int(result)

    def pauli_expectation(self, q, b):
        """Exact <P> for the Pauli product with basis b[i] (pyqrack.Pauli) on qubit q[i]."""
        if len(q) != len(b):
            raise RuntimeError("pauli_expectation argument lengths do not match.")
        result = Qrack.qrack_lib.qbridge_pauli_expectation(
            self.bid, len(q), _ulonglong_byref(q), _ulonglong_byref([int(x) for x in b])
        )
        self._throw_if_error()
        return result

    def out_ket(self):
        """Dense contracted state (2^n), little-endian over logical qubits; for testing."""
        real = ctypes.c_float if Qrack.fppow < 6 else ctypes.c_double
        buf = (real * (2 << self.n))()
        Qrack.qrack_lib.qbridge_out_ket(self.bid, buf)
        self._throw_if_error()
        a = np.frombuffer(buf, dtype=np.float32 if Qrack.fppow < 6 else np.float64)
        return a[0::2].astype(float) + 1j * a[1::2].astype(float)

    # --- Qiskit (optional dependency) ------------------------------------------------
    # Duck-typed like QrackSimulator.run_qiskit_circuit(). Circuits whose measurements are all terminal are run
    # once and sampled. Anything else (a gate or reset after a measurement, a reset of a touched qubit, if_else, or a
    # legacy c_if condition) runs the gates before the first such operation once, then one collapsing trajectory per
    # shot on a clone. Resets on untouched qubits are no-ops.

    _QISKIT_SKIP = frozenset(("id", "barrier", "delay", "global_phase"))
    _QISKIT_CONTROL_FLOW = frozenset(("if_else", "while_loop", "for_loop", "switch_case", "box", "break_loop", "continue_loop"))

    def patch_of(self, q):
        """Index of the patch holding logical qubit q."""
        return self.side[q][0]

    @staticmethod
    def _qiskit_check_bound(op):
        if getattr(op, "is_parameterized", lambda: False)():
            raise RuntimeError(
                'QrackBridge cannot run "%s" with unbound parameters; call assign_parameters() first.' % op.name
            )

    @staticmethod
    def _qiskit_float_params(op):
        QrackBridge._qiskit_check_bound(op)
        return [float(p) for p in op.params]

    @staticmethod
    def _qiskit_1q_matrix(op):
        try:
            m = op.to_matrix()
        except Exception:
            m = Operator(op).data
        return [complex(x) for x in np.asarray(m).flatten()]

    def _qiskit_controlled(self, op, qubits):
        """Apply a controlled single-qubit gate natively, if the bridge supports its qubits; else False."""
        if not isinstance(op, ControlledGate) or op.base_gate.num_qubits != 1:
            return False
        controls, target = qubits[:-1], qubits[-1]
        if len(controls) != op.num_ctrl_qubits:
            return False
        if not _HAS_NATIVE_MULTI and len(controls) > 1 and len({self.patch_of(q) for q in qubits}) > 1:
            # Older versions of QBridge accept several controls only when every qubit shares one patch.
            return False
        QrackBridge._qiskit_check_bound(op)
        m = self._qiskit_1q_matrix(op.base_gate)
        if op.name == "cu":
            # CUGate.base_gate drops gamma, the phase on the controlled subspace.
            g = complex(math.cos(float(op.params[3])), math.sin(float(op.params[3])))
            m = [g * x for x in m]
        full = (1 << len(controls)) - 1
        state = op.ctrl_state
        if state == full:
            self.mcmtrx(controls, m, target)
        elif state == 0:
            self.macmtrx(controls, m, target)
        else:
            # Mixed control state: flip the open controls locally around a closed-control gate.
            opens = [q for i, q in enumerate(controls) if not ((state >> i) & 1)]
            for q in opens:
                self.x(q)
            self.mcmtrx(controls, m, target)
            for q in opens:
                self.x(q)
        return True

    def _apply_qiskit_op(self, op, qubits):
        name = op.name
        if name in QrackBridge._QISKIT_SKIP:
            return
        if name in QrackBridge._QISKIT_CONTROL_FLOW:
            raise RuntimeError(
                'QrackBridge supports if_else control flow only, not "%s".' % name
            )
        if len(qubits) == 1:
            q = qubits[0]
            if name == "x":
                self.x(q)
            elif name == "y":
                self.y(q)
            elif name == "z":
                self.z(q)
            elif name == "h":
                self.h(q)
            elif name == "s":
                self.s(q)
            elif name == "sdg":
                self.adjs(q)
            elif name == "t":
                self.t(q)
            elif name == "tdg":
                self.adjt(q)
            elif name in ("u", "u3"):
                self.u(q, *QrackBridge._qiskit_float_params(op))
            elif name == "u2":
                ph, lm = QrackBridge._qiskit_float_params(op)
                self.u(q, math.pi / 2, ph, lm)
            elif name in ("u1", "p"):
                self.u(q, 0.0, 0.0, QrackBridge._qiskit_float_params(op)[0])
            elif name == "reset":
                if self.m(q):
                    self.x(q)
            else:
                QrackBridge._qiskit_check_bound(op)
                self.mtrx(QrackBridge._qiskit_1q_matrix(op), q)
            return
        if name == "swap":
            self.swap(*qubits)
        elif name == "iswap":
            self.iswap(*qubits)
        elif name in ("iswap_dg", "adjiswap"):
            self.adjiswap(*qubits)
        elif name == "fsim":
            th, ph = QrackBridge._qiskit_float_params(op)
            self.fsim(th, ph, *qubits)
        elif name == "cswap" and _HAS_NATIVE_MULTI and op.ctrl_state == 1:
            self.cswap(qubits[:1], *qubits[1:])
        elif self._qiskit_controlled(op, qubits):
            pass
        elif op.definition is not None:
            self._run_qiskit_definition(op, qubits)
        else:
            raise RuntimeError('QrackBridge encountered unrecognized operation "%s"' % name)

    def _run_qiskit_definition(self, op, qubits):
        QrackBridge._qiskit_check_bound(op)
        d = op.definition
        for inst in d.data:
            if inst.operation.name == "measure" or inst.clbits:
                raise RuntimeError('QrackBridge cannot expand "%s": its definition measures.' % op.name)
            self._apply_qiskit_op(inst.operation, [qubits[d.find_bit(b).index] for b in inst.qubits])

    @staticmethod
    def _qiskit_condition(op):
        """Legacy c_if condition of a non-control-flow op (Qiskit < 2), or None."""
        try:
            return getattr(op, "condition", None) if op.name != "if_else" else None
        except Exception:
            return None

    @staticmethod
    def _qiskit_is_dynamic(experiment):
        """True if any measurement is not terminal, a touched qubit is reset, or classical control appears."""
        touched = set()
        measured = set()
        for inst in experiment.data:
            op = inst.operation
            if op.name in QrackBridge._QISKIT_SKIP:
                continue
            qubits = [experiment.find_bit(q).index for q in inst.qubits]
            if op.name in QrackBridge._QISKIT_CONTROL_FLOW or QrackBridge._qiskit_condition(op) is not None:
                return True
            if op.name == "measure":
                measured.update(qubits)
                continue
            if set(qubits) & measured:
                return True
            if op.name == "reset":
                if set(qubits) & touched:
                    return True
                continue
            touched.update(qubits)
        return False

    @staticmethod
    def _qiskit_eval_condition(circuit, condition, clbits, cmap):
        target, value = condition
        if isinstance(target, ClassicalRegister):
            # Register: little-endian over its bits
            v = 0
            for i, bit in enumerate(target):
                v |= clbits[cmap[circuit.find_bit(bit).index]] << i
            return v == int(value)
        return clbits[cmap[circuit.find_bit(target).index]] == int(bool(value))

    def _run_qiskit_dynamic(self, circuit, data, qmap, cmap, clbits, touched):
        """One trajectory over instructions `data` of `circuit`, collapsing on measurement.

        qmap/cmap map the circuit's own qubit/clbit indices to the bridge's qubits and the outer clbits.
        """
        for inst in data:
            op = inst.operation
            name = op.name
            if name in QrackBridge._QISKIT_SKIP:
                continue
            qubits = [qmap[circuit.find_bit(q).index] for q in inst.qubits]
            cond = QrackBridge._qiskit_condition(op)
            if cond is not None:
                if not hasattr(cond, "__len__") or len(cond) != 2:
                    raise RuntimeError('QrackBridge supports only (bit or register, value) conditions on "%s".' % name)
                if not QrackBridge._qiskit_eval_condition(circuit, cond, clbits, cmap):
                    continue
            if name == "measure":
                for q, c in zip(qubits, inst.clbits):
                    clbits[cmap[circuit.find_bit(c).index]] = self.m(q)
                continue
            if name == "reset":
                for q in qubits:
                    if q in touched and self.m(q):
                        self.x(q)
                continue
            if name == "if_else":
                cond = op.condition
                if not isinstance(cond, tuple):
                    raise RuntimeError("QrackBridge supports if_else on (bit or register, value) conditions only.")
                inner_cmap = [cmap[circuit.find_bit(c).index] for c in inst.clbits]
                body = op.blocks[0] if QrackBridge._qiskit_eval_condition(circuit, cond, clbits, cmap) else (
                    op.blocks[1] if len(op.blocks) > 1 else None
                )
                if body is not None:
                    # The condition's bits are among inst.clbits; the body's bits are positional over them.
                    self._run_qiskit_dynamic(body, body.data, qubits, inner_cmap, clbits, touched)
                continue
            if name in QrackBridge._QISKIT_CONTROL_FLOW:
                raise RuntimeError('QrackBridge supports if_else control flow only, not "%s".' % name)
            touched.update(qubits)
            self._apply_qiskit_op(op, qubits)

    def run_qiskit_circuit(self, experiment, shots=1):
        """Apply a Qiskit QuantumCircuit to this bridge and sample its measurements.

        Gates run natively where QrackBridge has a coupler: any single-qubit gate; any controlled
        single-qubit gate, with any number of open or closed controls in any patches; cswap, swap, iswap,
        iswap_dg and fsim between any qubits. Anything else is expanded through its Qiskit definition.
        (Older Qrack libraries also expand multi-control gates that span patches.) The circuit
        qubit i is logical qubit i. Use qiskit.providers.qrack.QrackBridgeSimulator for transpilation.

        Terminal measurements only: the circuit is applied to this bridge once and its measured qubits
        are sampled exactly (any number of them); the bridge keeps the pre-measurement state.

        Mid-circuit measurement, reset of touched qubits, if_else and c_if: the operations before the first
        of these are applied to this bridge once; then each shot runs the rest on a clone, collapsing at
        every measurement. The bridge keeps the state from before that point.

        Args:
            experiment: QuantumCircuit (parameters bound); at most num_qubits() qubits
            shots: number of samples of the measured clbits

        Returns:
            list of bit strings (one per shot, clbit 0 rightmost, width = experiment.num_clbits);
            empty if the circuit measures nothing.
        """
        if not _IS_QISKIT_AVAILABLE:
            raise RuntimeError(
                "Before trying to run_qiskit_circuit() with QrackBridge, you must install Qiskit!"
            )
        if not isinstance(experiment, QuantumCircuit):
            raise RuntimeError('Unrecognized "experiment" argument specified for run_qiskit_circuit().')
        if experiment.num_qubits > self.n:
            raise RuntimeError(
                "Circuit has %d qubits, but this QrackBridge has %d." % (experiment.num_qubits, self.n)
            )
        width = experiment.num_clbits

        if QrackBridge._qiskit_is_dynamic(experiment):
            data = list(experiment.data)
            # Preamble: everything before the first measurement, touched reset, or classically controlled op.
            touched = set()
            split = len(data)
            for k, inst in enumerate(data):
                op = inst.operation
                if op.name in QrackBridge._QISKIT_SKIP:
                    continue
                qubits = [experiment.find_bit(q).index for q in inst.qubits]
                if (
                    op.name == "measure"
                    or op.name in QrackBridge._QISKIT_CONTROL_FLOW
                    or QrackBridge._qiskit_condition(op) is not None
                    or (op.name == "reset" and (set(qubits) & touched))
                ):
                    split = k
                    break
                if op.name == "reset":
                    continue
                touched.update(qubits)
                self._apply_qiskit_op(op, qubits)
            if width == 0 or shots < 1:
                return []
            qmap = list(range(experiment.num_qubits))
            cmap = list(range(width))
            out = []
            for _ in range(shots):
                traj = self.clone()
                clbits = [0] * width
                traj._run_qiskit_dynamic(experiment, data[split:], qmap, cmap, clbits, set(touched))
                word = 0
                for c, v in enumerate(clbits):
                    word |= v << c
                out.append(bin(word)[2:].zfill(width))
            return out

        touched = set()
        measured = {}  # clbit -> qubit; the last measurement into a clbit wins
        for inst in experiment.data:
            op = inst.operation
            qubits = [experiment.find_bit(q).index for q in inst.qubits]
            if op.name == "measure":
                for q, c in zip(qubits, inst.clbits):
                    measured[experiment.find_bit(c).index] = q
                continue
            if op.name in QrackBridge._QISKIT_SKIP:
                continue
            if op.name == "reset" and not (set(qubits) & touched):
                continue
            touched.update(qubits)
            self._apply_qiskit_op(op, qubits)

        if not measured or shots < 1:
            return []
        sample_qubits = sorted(set(measured.values()))
        bit_of = {q: j for j, q in enumerate(sample_qubits)}
        out = []
        for sample in self.measure_shots(sample_qubits, shots):
            word = 0
            for c, q in measured.items():
                word |= ((sample >> bit_of[q]) & 1) << c
            out.append(bin(word)[2:].zfill(width))
        return out

    @staticmethod
    def get_qiskit_basis_gates():
        """Gate names QrackBridge.run_qiskit_circuit() runs without expanding definitions."""
        return [
            "id", "u", "u1", "u2", "u3", "p", "rx", "ry", "rz", "r", "h", "x", "y", "z",
            "s", "sdg", "sx", "sxdg", "t", "tdg",
            "cx", "cy", "cz", "ch", "cp", "crx", "cry", "crz", "cu", "cu1", "cu3", "csx",
            "ccx", "ccz", "mcx", "mcp", "cswap", "swap", "iswap", "iswap_dg", "fsim", "measure", "reset",
        ]
