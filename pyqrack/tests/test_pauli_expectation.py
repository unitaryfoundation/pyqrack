"""Pauli expectation values and variances with identities in the string (issue #49)."""

import itertools
import math

import numpy as np
import pytest

from pyqrack import Pauli, QrackSimulator

_M = {
    Pauli.PauliI: np.eye(2),
    Pauli.PauliX: np.array([[0, 1], [1, 0]]),
    Pauli.PauliY: np.array([[0, -1j], [1j, 0]]),
    Pauli.PauliZ: np.diag([1, -1]),
}


def test_issue_49():
    s = QrackSimulator(3, is_gpu=False)
    s.x(1)
    assert s.pauli_expectation([0], [Pauli.PauliZ]) == pytest.approx(1, abs=1e-5)
    assert s.pauli_expectation([0, 1, 2], [Pauli.PauliZ, Pauli.PauliI, Pauli.PauliI]) == pytest.approx(1, abs=1e-5)


def test_every_pauli_string():
    n = 3
    rng = np.random.default_rng(49)
    s = QrackSimulator(n, is_gpu=False)
    for _ in range(2):
        for q in range(n):
            s.u(q, *rng.uniform(0, 2 * math.pi, 3))
        for q in range(n - 1):
            s.mcx([q], q + 1)
    ket = np.array(s.out_ket())
    for string in itertools.product(_M, repeat=n):
        op = np.eye(1)
        for p in string:
            op = np.kron(_M[p], op)
        mean = np.vdot(ket, op @ ket).real
        assert s.pauli_expectation(list(range(n)), list(string)) == pytest.approx(mean, abs=1e-3)
        assert s.pauli_variance(list(range(n)), list(string)) == pytest.approx(1 - mean**2, abs=2e-3)
