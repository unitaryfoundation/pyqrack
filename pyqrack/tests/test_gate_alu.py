"""Tests for the gate-decomposition ALU (pyqrack.qrack_gate_alu) and its use in QrackAceBackend and QrackBridge.

Each op is checked against an independent reference model of Qrack's native ALU kernels: a map from basis state to
(basis state, sign) on the op's valid domain (e.g. carry or output registers |0> where the native op assumes it).
"""

import cmath
import math

import numpy as np
import pytest

from pyqrack import QrackAceBackend, QrackBridge, QrackSimulator
from pyqrack.qrack_bridge import _HAS_NATIVE_ALU
from pyqrack.qrack_gate_alu import QrackGateAlu


# --- reference model ---------------------------------------------------------------------------------------------

def _bits(p, qs):
    return sum(((p >> q) & 1) << i for i, q in enumerate(qs))


def _put(p, qs, v):
    for i, q in enumerate(qs):
        p = (p & ~(1 << q)) | (((v >> i) & 1) << q)
    return p


def _overflow(x, a, n):
    sign, lp = 1 << (n - 1), 1 << n
    if x & a & sign:
        return ((((~x) & (lp - 1)) + 1) + (((~a) & (lp - 1)) + 1)) > sign
    if (~x) & (~a) & sign:
        return (x + a) >= sign
    return False


def _on(p, c):
    return all((p >> q) & 1 for q in c)


def _ref(name, args):
    if name in ("add", "sub", "mcadd", "mcsub"):
        a, c, q = (args[0], [], args[1]) if name in ("add", "sub") else args
        v = (a if "add" in name else -a) % (1 << len(q))
        return lambda p: (_put(p, q, (_bits(p, q) + v) % (1 << len(q))) if _on(p, c) else p, 1)
    if name in ("adds", "subs"):
        a, s, q = args
        n = len(q)
        v = (a if name == "adds" else -a) % (1 << n)
        return lambda p: (
            _put(p, q, (_bits(p, q) + v) % (1 << n)),
            -1 if (v and _overflow(_bits(p, q), v, n) and ((p >> s) & 1)) else 1,
        )
    if name in ("mul", "mcmul"):
        a, c, q, o = (args[0], [], args[1], args[2]) if name == "mul" else args
        n = len(q)

        def f(p):
            if not _on(p, c) or a == 1:
                return p, 1
            r = (_bits(p, q) * a) & ((1 << (2 * n)) - 1)
            return _put(_put(p, q, r & ((1 << n) - 1)), o, r >> n), 1

        return f
    if name in ("div", "mcdiv"):
        a, c, q, o = (args[0], [], args[1], args[2]) if name == "div" else args
        n = len(q)
        inv = {((x * a) & ((1 << (2 * n)) - 1)): x for x in range(1 << n)}

        def f(p):
            if not _on(p, c) or a == 1:
                return p, 1
            return _put(_put(p, q, inv[_bits(p, q) | (_bits(p, o) << n)]), o, 0), 1

        return f
    if name in ("muln", "mcmuln", "divn", "mcdivn"):
        a, c, m, q, o = (args[0], [], args[1], args[2], args[3]) if name in ("muln", "divn") else args
        fwd = "mul" in name
        return lambda p: (_put(p, o, ((_bits(p, q) * a) % m) if fwd else 0) if _on(p, c) else p, 1)
    if name in ("pown", "mcpown"):
        a, c, m, q, o = (args[0], [], args[1], args[2], args[3]) if name == "pown" else args
        return lambda p: (_put(p, o, pow(a, _bits(p, q), m)) if _on(p, c) else p, 1)
    if name == "lda":
        qi, qv, t = args
        return lambda p: (_put(p, qv, t[_bits(p, qi)]), 1)
    if name in ("adc", "sbc"):
        s, qi, qv, t = args
        n = len(qv)

        def f(p):
            carry, x, tv = (p >> s) & 1, _bits(p, qv), t[_bits(p, qi)]
            r = (x + tv + carry) if name == "adc" else (x + (1 << n) - (tv + (1 - carry)))
            return _put(_put(p, qv, r % (1 << n)), [s], int(r >= (1 << n))), 1

        return f
    if name == "hash":
        q, t = args
        return lambda p: (_put(p, q, t[_bits(p, q)]), 1)
    raise KeyError(name)


def _apply_ref(name, args, ket):
    f = _ref(name, args)
    out = np.zeros_like(ket)
    for i, amp in enumerate(ket):
        if amp != 0:
            j, sg = f(i)
            out[j] += sg * amp
    return out


# --- a gate-only host on a QrackSimulator ------------------------------------------------------------------------

class _GateHost(QrackGateAlu):
    """Only X, H, CNOT, Toffoli, phase, SWAP and M: exercises every lowering path of the mixin."""

    def __init__(self, n):
        self.s = QrackSimulator(n)
        self.n = n

    def num_qubits(self):
        return self.n

    def x(self, q):
        self.s.x(q)

    def h(self, q):
        self.s.h(q)

    def cx(self, c, t):
        self.s.mcx([c], t)

    def ccx(self, c1, c2, t):
        self.s.mcx([c1, c2], t)

    def swap(self, a, b):
        self.s.swap(a, b)

    def m(self, q):
        return self.s.m(q)

    def _alu_phase(self, theta, q):
        self.s.mtrx([1, 0, 0, cmath.exp(1j * theta)], q)


def _random_ket(n, domain, rng):
    v = np.zeros(1 << n, dtype=complex)
    for i in range(1 << n):
        if domain(i):
            v[i] = rng.normal() + 1j * rng.normal()
    return v / np.linalg.norm(v)


def _assert_matches(got, want):
    k = int(np.argmax(abs(want)))
    phase = got[k] / want[k]
    assert abs(abs(phase) - 1) < 1e-3
    assert np.max(abs(got - phase * want)) < 1e-3


def _run_host(name, args, n, domain, rng, **kw):
    v = _random_ket(n, domain, rng)
    host = _GateHost(n)
    host.s.in_ket(list(v))
    getattr(host, name)(*args, **kw)
    _assert_matches(np.array(host.s.out_ket()), _apply_ref(name, args, v))


@pytest.mark.parametrize("n,extra", [(1, 0), (3, 0), (3, 2), (4, 0)])
def test_mixin_adders(n, extra):
    # extra == 0: no idle qubit at all, so the ancilla-free lowering is used
    rng = np.random.default_rng(n * 10 + extra)
    q = list(range(n))
    for a in (1, (1 << n) - 1, int(rng.integers(0, 4 << n))):
        _run_host("add", (a, q), n + extra, lambda p: True, rng)
        _run_host("sub", (a, q), n + extra, lambda p: True, rng)
        _run_host("adds", (a, n, q), n + 1 + extra, lambda p: True, rng)
        _run_host("mcsub", (a, [n], q), n + 1 + extra, lambda p: True, rng)


def test_mixin_mul_div():
    rng = np.random.default_rng(1)
    q, c, o = [0, 1, 2], [3], [4, 5, 6]
    for a in (3, 5, 6):
        _run_host("mul", (a, q, o), 8, lambda p: _bits(p, o) == 0, rng)
        _run_host("mcmul", (a, c, q, o), 8, lambda p: _bits(p, o) == 0, rng)
        img = {(x * a) % 64 for x in range(8)}
        _run_host("div", (a, q, o), 8, lambda p: (_bits(p, q) | (_bits(p, o) << 3)) in img, rng)


@pytest.mark.parametrize("ancilla", [None, [7]])
def test_mixin_modn(ancilla):
    rng = np.random.default_rng(2)
    q, c, o = [0, 1, 2], [3], [4, 5, 6]
    for m in (3, 5, 7, 8):
        for a in (2, 3, m + 1):
            clean = lambda p: (ancilla is None) or not ((p >> 7) & 1)
            f = lambda p: (_bits(p, q) * a) % m
            _run_host("muln", (a, m, q, o), 9, lambda p: _bits(p, o) == 0 and clean(p), rng, ancilla=ancilla)
            _run_host("divn", (a, m, q, o), 9, lambda p: _bits(p, o) == f(p) and clean(p), rng, ancilla=ancilla)
            _run_host("mcmuln", (a, c, m, q, o), 9, lambda p: _bits(p, o) == 0 and clean(p), rng, ancilla=ancilla)


@pytest.mark.parametrize("ancilla", [None, [7, 8, 9, 10]])
def test_mixin_pown(ancilla):
    rng = np.random.default_rng(3)
    q, c, o = [0, 1, 2], [3], [4, 5, 6]
    zero = lambda p: _bits(p, o) == 0 and not any((p >> x) & 1 for x in (ancilla or []))
    n = 12 if ancilla else 8
    for m in (5, 6, 7):
        for a in (2, 3, 4):
            _run_host("pown", (a, m, q, o), n, zero, rng, ancilla=ancilla)
            _run_host("mcpown", (a, c, m, q, o), n, zero, rng, ancilla=ancilla)


def test_mixin_indexed_and_hash():
    rng = np.random.default_rng(4)
    qi, qv, s = [0, 1], [2, 3, 4], 5
    for _ in range(3):
        t = [int(x) for x in rng.integers(0, 8, 4)]
        _run_host("lda", (qi, qv, t), 7, lambda p: _bits(p, qv) == 0, rng)
        for cin in (0, 1):
            _run_host("adc", (s, qi, qv, t), 7, lambda p: ((p >> s) & 1) == cin, rng)
            _run_host("sbc", (s, qi, qv, t), 7, lambda p: ((p >> s) & 1) == cin, rng)
        _run_host("hash", ([1, 2, 4], [int(x) for x in rng.permutation(8)]), 6, lambda p: True, rng)


# --- QrackAceBackend: routing, and exact classical results -------------------------------------------------------

def _ace_run(kwargs, name, args, x):
    ace = QrackAceBackend(**kwargs)
    n = ace.num_qubits()
    calls = []
    for sim in ace.sim:
        orig = getattr(sim, name)
        setattr(sim, name, lambda *a, orig=orig: (calls.append(1), orig(*a)))
    for q in range(n):
        if (x >> q) & 1:
            ace.x(q)
    getattr(ace, name)(*args)
    got = 0
    for q in range(n):
        p = ace.prob(q)
        assert p < 1e-3 or p > 1 - 1e-3
        got |= int(p > 0.5) << q
    assert got == _ref(name, args)(x)[0]
    return bool(calls)


def test_ace_routes_in_patch_calls_natively():
    single = dict(qubit_count=6)
    chain = dict(qubit_count=8, is_1d_chain=True, long_range_columns=2)  # patches {0,1,2*} {3,4,5*} {6,7*}
    assert _ace_run(single, "add", (5, [0, 1, 2]), 0b011)
    assert _ace_run(single, "muln", (3, 7, [0, 1, 2], [3, 4, 5]), 0b101)
    assert _ace_run(chain, "add", (3, [0, 1]), 0b10)


def test_ace_decomposes_cross_patch_calls():
    chain = dict(qubit_count=8, is_1d_chain=True, long_range_columns=2)
    assert not _ace_run(chain, "add", (5, [0, 3, 6]), 0b1001)
    assert not _ace_run(chain, "adds", (3, 2, [1, 4, 7]), 0b10010)
    assert not _ace_run(chain, "mul", (3, [0, 3], [4, 6]), 0b1001)
    assert not _ace_run(chain, "muln", (3, 7, [0, 1, 3], [4, 6, 7]), 0b1011)
    assert not _ace_run(chain, "lda", ([0, 3], [4, 6], [1, 2, 3, 0]), 0b1001)


# --- QrackBridge: exact kets across patches ----------------------------------------------------------------------

def _bridge_case(name, args, free, seed):
    rng = np.random.default_rng(seed)
    b = QrackBridge(9, max_bonds=9, patches=3)
    for q in free:
        b.u(q, *rng.uniform(0, 2 * math.pi, 3))
    for i in range(len(free) - 1):
        b.cx(free[i], free[i + 1])
    before = np.array(b.out_ket())
    getattr(b, name)(*args)
    want = _apply_ref(name, args, before)
    got = np.array(b.out_ket())
    assert abs(np.vdot(want, got)) ** 2 > 1 - 1e-3


def test_bridge_cross_patch():
    q3, o3 = [1, 4, 7], [2, 5, 8]
    every = list(range(9))
    for seed, a in enumerate((1, 3, 5)):
        _bridge_case("add", (a, q3), every, seed)
        _bridge_case("adds", (a, 0, q3), every, seed)
        _bridge_case("mcadd", (a, [3, 6], q3), every, seed)
        _bridge_case("mcpown", (a + 1, [3], 7, q3, o3), [0, 1, 3, 4, 6, 7], seed)
    _bridge_case("hash", ([2, 3, 6], [3, 6, 0, 7, 1, 5, 2, 4]), every, 9)


# --- QrackBridge: native multi-qubit gates and ALU ----------------------------------------------------------------

_native = pytest.mark.skipif(not _HAS_NATIVE_ALU, reason="the Qrack library predates QBridge's ALU")


def _entangled_bridge(rng, free, n=12, **kwargs):
    b = QrackBridge(n, max_bonds=n // 2, seed=5, **kwargs)
    for _ in range(2):
        for q in free:
            b.u(q, *rng.uniform(0, 2 * math.pi, 3))
        for i in range(len(free) - 1):
            b.cx(free[i], free[i + 1])
    return b


@_native
@pytest.mark.parametrize("name,args,zero", [
    ("add", (5, [11, 6, 8]), []),
    ("sub", (6, [9, 7, 8, 10]), []),
    ("adds", (3, 10, [6, 7, 8]), []),
    ("mcadd", (3, [11, 6], [8, 7, 10]), []),
    ("mul", (3, [6, 7], [8, 9]), [8, 9]),
    ("mcmul", (3, [10], [7, 6], [11, 9]), [11, 9]),
    ("muln", (3, 4, [6, 8], [7, 9]), [7, 9]),
    ("mcmuln", (2, [10], 3, [6, 8], [7, 9]), [7, 9]),
    ("pown", (2, 5, [6, 7, 8], [9, 10, 11]), [9, 10, 11]),
    ("lda", ([7, 6], [8, 10, 9], [3, 0, 7, 5]), [8, 10, 9]),
    ("adc", (11, [7, 6], [8, 10, 9], [3, 0, 7, 5]), [11]),
    ("sbc", (11, [7, 6], [8, 10, 9], [3, 0, 7, 5]), [11]),
    ("hash", ([10, 6, 9], [3, 6, 0, 7, 1, 5, 2, 4]), []),
])
def test_bridge_in_patch_leaves_bonds(name, args, zero):
    b = _entangled_bridge(np.random.default_rng(3), [q for q in range(12) if q not in zero])
    before, stats = np.array(b.out_ket()), (b.bond, b.flushes, b.truncations)
    getattr(b, name)(*args)
    assert (b.bond, b.flushes, b.truncations) == stats
    want = _apply_ref(name, args, before)
    assert abs(np.vdot(want, b.out_ket())) ** 2 > 1 - 1e-3
    # Later bridged gates need an intact canonical form.
    ref = QrackSimulator(12)
    ref.in_ket([complex(x) for x in want])
    for c, t in ((2, 9), (7, 0)):
        b.cx(c, t)
        ref.mcx([c], t)
    assert abs(np.vdot(np.array(ref.out_ket()), b.out_ket())) ** 2 > 1 - 1e-3


@_native
@pytest.mark.parametrize("patches,wrap", [(2, False), (3, False), (3, True)])
def test_bridge_multi_qubit_gates(patches, wrap):
    rng = np.random.default_rng(patches)
    b, s = QrackBridge(8, max_bonds=8, patches=patches, wrap=wrap, seed=1), QrackSimulator(8)
    phase = [1, 0, 0, cmath.exp(0.7j)]
    for name, args in (
        ("mcx", ([0, 5], 3)), ("mcz", ([7, 1, 4], 2)), ("macy", ([6, 0], 7)), ("ucmtrx", ([0, 3, 6], phase, 5, 5)),
        ("mch", ([1, 7], 4)), ("mcu", ([2, 6], 0, 0.3, 1.1, -0.4, 0.2)), ("cswap", ([0], 3, 7)),
        ("acswap", ([5, 1], 0, 6)), ("phase_parity", (0.9, [0, 2, 3, 7])), ("qft", ([6, 1, 0, 4, 3],)),
        ("iqft", ([0, 1, 2, 3, 4, 5, 6, 7],)), ("multiplex1_mtrx", ([1, 6], 3, [1, 0, 0, 1] + phase * 3)),
    ):
        for q in range(8):
            a = rng.uniform(0, 2 * math.pi, 3)
            b.u(q, *a)
            s.u(q, *a)
        getattr(b, name)(*args)
        getattr(s, name)(*args)
    assert abs(np.vdot(np.array(s.out_ket()), b.out_ket())) ** 2 > 1 - 1e-3


@_native
def test_bridge_deferred_alu():
    b = _entangled_bridge(np.random.default_rng(4), list(range(9)), n=9, patches=3)
    b.prob(8)
    b.alu_deferred = True
    before = np.array(b.out_ket())
    args = ([2, 3, 6], [3, 6, 0, 7, 1, 5, 2, 4])
    b.hash(*args)
    assert abs(np.vdot(_apply_ref("hash", args, before), b.out_ket())) ** 2 > 1 - 1e-3
