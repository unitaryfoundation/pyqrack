# Tests of QrackAceBackend sampling, and of measurement results wider than 32 and 64 qubits
#
# By (Anthropic) Claude and Dan Strano

import random

import pytest

from pyqrack import QrackAceBackend, QrackSimulator


def ace(n=16, **kwargs):
    opts = dict(long_range_columns=1, long_range_rows=4, is_gpu=False)
    opts.update(kwargs)
    return QrackAceBackend(n, **opts)


def scrambled(seed, **kwargs):
    rng = random.Random(seed)
    b = ace(**kwargs)
    for _ in range(3):
        for i in range(16):
            b.u(i, *(rng.uniform(0, 6.28) for _ in range(3)))
        for i in range(0, 15, 2):
            b.cx(i, i + 1)
        for i in range(0, 12):
            if rng.random() < 0.3:
                b.cz(i, i + 4)
    return b


@pytest.mark.parametrize("n_trees", [1, 16, 1000])
def test_subset_order_and_duplicates(n_trees):
    b = ace()
    for i in (0, 1, 5, 10, 15):
        b.x(i)
    assert set(b.measure_shots([15, 2, 1, 1, 0, 9], 40, n_trees)) == {0b011101}


def test_shot_counts():
    b = scrambled(1)
    for s in (0, 1, 15, 16, 17, 100):
        assert len(b.measure_shots(list(range(16)), s)) == s
    assert b.measure_shots([], 3) == [0, 0, 0]


@pytest.mark.parametrize("kwargs", [{}, {"long_range_rows": 1}, {"use_crossbars": False}, {"long_range_columns": 9}])
def test_m_all_collapses(kwargs):
    b = scrambled(2, **kwargs)
    for _ in range(10):
        c = b.clone()
        v = c.m_all()
        assert c.m_all() == v
        assert set(c.measure_shots(list(range(16)), 20)) == {v}


def test_measure_shots_does_not_change_state():
    b = scrambled(3)

    def probs():
        return [sim.prob(i) for sim in b.sim for i in range(sim.num_qubits())]

    before = probs()
    b.measure_shots(list(range(16)), 100)
    assert max(abs(x - y) for x, y in zip(before, probs())) < 1e-5


def test_bulk_correlations():
    # Both Bell pairs are inside of 1 patch, so correlation within a pair is exact, and pairs are independent.
    b = ace()
    bulk = [q for q in range(16) if len(b.qubits[q]) == 1 and b.qubits[q][0][0] == 0]
    q = bulk[:4]
    b.h(q[0])
    b.cx(q[0], q[1])
    b.h(q[2])
    b.cx(q[2], q[3])
    shots = b.measure_shots(q, 2000)
    assert set(shots) == {0b0000, 0b0011, 0b1100, 0b1111}
    assert all(350 < shots.count(x) < 650 for x in set(shots))


@pytest.mark.parametrize("n", [20, 32, 33, 40, 64, 65, 100, 130])
def test_wide_results(n):
    on = {0, n // 2, n - 2, n - 1}
    expected = sum(1 << i for i in on)

    def make():
        sim = QrackSimulator(n, is_gpu=False)
        for i in on:
            sim.x(i)
        return sim

    assert make().m_all() == expected
    assert set(make().measure_shots(list(range(n)), 3)) == {expected}
    assert make().highest_prob_perm() == expected
