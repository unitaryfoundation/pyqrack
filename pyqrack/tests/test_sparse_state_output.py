"""State vector and probability output from the sparse simulator (issue #48)."""

import math

import numpy as np
import pytest

from pyqrack import QrackSimulator


def _run(gates, n, is_sparse):
    s = QrackSimulator(n, is_gpu=False, is_sparse=is_sparse)
    for g in gates:
        if g[0] == "u":
            s.u(*g[1:])
        else:
            s.mcx([g[1]], g[2])
    return s


def _gates(n, depth, rng):
    gates = []
    for _ in range(depth):
        gates += [("u", q, *rng.uniform(0, 2 * math.pi, 3)) for q in range(n) if rng.random() < 0.6]
        c, t = rng.permutation(n)[:2]
        gates.append(("cx", int(c), int(t)))
    return gates


def test_issue_48():
    s = QrackSimulator(4, is_gpu=False, is_sparse=True)
    s.h(0)
    s.mcx([0], 1)
    expected = np.zeros(16)
    expected[[0, 3]] = 0.5
    assert np.abs(s.out_ket()) ** 2 == pytest.approx(expected, abs=1e-5)
    assert np.array(s.out_probs()) == pytest.approx(expected, abs=1e-5)


def test_sparse_matches_dense():
    # (Few gates leave some qubits separable, which was the condition for the crash.)
    rng = np.random.default_rng(48)
    n = 5
    for depth in (1, 2, 3, 6):
        for _ in range(4):
            gates = _gates(n, depth, rng)
            sparse, dense = _run(gates, n, True), _run(gates, n, False)
            assert abs(np.vdot(dense.out_ket(), sparse.out_ket())) == pytest.approx(1, abs=1e-3)
            assert np.array(sparse.out_probs()) == pytest.approx(np.array(dense.out_probs()), abs=1e-3)


def test_sparse_clone_and_allocate():
    s = QrackSimulator(4, is_gpu=False, is_sparse=True)
    s.h(0)
    s.mcx([0], 1)
    c = QrackSimulator(clone_sid=s.sid)
    c.mcx([1], 3)
    probs = c.out_probs()
    assert probs[0] == pytest.approx(0.5, abs=1e-5)
    assert probs[11] == pytest.approx(0.5, abs=1e-5)
    # The original is unaffected.
    assert s.out_probs()[3] == pytest.approx(0.5, abs=1e-5)

    s.allocate_qubit(4)
    s.mcx([1], 4)
    probs = s.out_probs()
    assert len(probs) == 32
    assert probs[0b10011] == pytest.approx(0.5, abs=1e-5)
