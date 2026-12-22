# Tests for QrackShorSeamBackend (deterministic: prob()-based, no sampling)
#
# By (Anthropic) Claude and Dan Strano

import math

import pytest

from pyqrack import QrackShorSeamBackend

AXIS = {
    "+z": (0, 0), "-z": (math.pi, 0), "+x": (math.pi / 2, 0), "-x": (math.pi / 2, math.pi),
    "+y": (math.pi / 2, math.pi / 2), "-y": (math.pi / 2, -math.pi / 2),
}


def bloch(be, q):
    out = []
    for basis in "XYZ":
        c = be.clone()
        if basis == "X":
            c.h(q)
        elif basis == "Y":
            c.adjs(q)
            c.h(q)
        out.append(1 - 2 * c.prob(q))
    return out


def ideal(th, ph):
    return [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]


@pytest.mark.parametrize(
    "grid,torus,patches,seams",
    [((2,), False, 2, 1), ((3,), True, 3, 3), ((2, 2), False, 4, 4), ((3, 3), True, 9, 18), ((2, 2, 2), False, 8, 12),
     ((2, 2), True, 4, 4)],
)
def test_topology(grid, torus, patches, seams):
    be = QrackShorSeamBackend(grid, bulk_qubits=2, is_torus=torus)
    assert be.num_patches() == patches
    assert len(be.get_seams()) == seams
    assert be.num_qubits() == 2 * patches + seams
    cmap = set(be.get_logical_coupling_map())
    nb = 2 * patches
    for k, (home, nbr, _) in enumerate(be.get_seams()):
        s = nb + k
        for p in (home, nbr):
            for q in (2 * p, 2 * p + 1):
                assert (s, q) in cmap and (q, s) in cmap
    for a in range(nb):
        for b in range(nb):
            if a != b:
                assert ((a, b) in cmap) == (a // 2 == b // 2)  # no cross-patch bulk-bulk pairs


@pytest.mark.parametrize("label", list(AXIS))
def test_seam_single_qubit_gates(label):
    th, ph = AXIS[label]
    be = QrackShorSeamBackend((2,), bulk_qubits=1, is_torus=False)
    s = 2
    be.h(s)
    be.h(s)
    be.u(s, th, ph, 0.3)
    be.t(s)
    be.adjt(s)
    for got, want in zip(bloch(be, s), ideal(th, ph)):
        assert abs(got - want) < 1e-3


@pytest.mark.parametrize("grid", [(2,), (2, 2), (2, 2, 2)])
def test_classical_transfer_through_seam(grid):
    for direction in (0, 1):
        be = QrackShorSeamBackend(grid, bulk_qubits=1, is_torus=False)
        home, nbr, _ = be.get_seams()[0]
        s = be.num_patches()
        a, b = (home, nbr) if direction == 0 else (nbr, home)
        be.x(a)
        be.cx(a, s)
        be.cx(s, b)
        be.cx(a, s)
        assert be.prob(b) > 1 - 1e-3
        assert be.prob(s) < 1e-3


@pytest.mark.parametrize("grid", [(2,), (2, 2)])
@pytest.mark.parametrize("use_swap", [True, False])
def test_product_state_transport(grid, use_swap):
    # Arbitrary single-qubit states cross a seam exactly (no entanglement across patches is needed).
    for direction in (0, 1):
        for th, ph in AXIS.values():
            be = QrackShorSeamBackend(grid, bulk_qubits=1, is_torus=False)
            home, nbr, _ = be.get_seams()[0]
            s = be.num_patches()
            src, dst = (home, nbr) if direction == 0 else (nbr, home)
            be.u(src, th, ph, 0)
            for a, b in ((src, s), (s, dst)):
                if use_swap:
                    be.swap(a, b)
                else:
                    be.cx(a, b)
                    be.cx(b, a)
                    be.cx(a, b)
            for got, want in zip(bloch(be, dst), ideal(th, ph)):
                assert abs(got - want) < 1e-3


def test_seam_to_seam_through_shared_patch():
    # 1D chain of 3 patches: seams (0|1) and (1|2) meet at patch 1.
    be = QrackShorSeamBackend((3,), bulk_qubits=1, is_torus=False)
    s0, s1 = 3, 4
    be.u(0, 1.1, 0.4, 0)
    be.swap(0, s0)
    be.swap(s0, s1)
    be.swap(s1, 2)
    for got, want in zip(bloch(be, 2), ideal(1.1, 0.4)):
        assert abs(got - want) < 1e-3


def test_clone_independence():
    be = QrackShorSeamBackend((2,), bulk_qubits=1, is_torus=False)
    c = be.clone()
    c.x(2)
    assert be.prob(2) < 1e-3
    assert c.prob(2) > 1 - 1e-3


def test_alu_native_in_patch():
    be = QrackShorSeamBackend((2,), bulk_qubits=4, is_torus=False)
    be.x(0)  # register [0..3] = 1 in patch 0
    be.add(5, [0, 1, 2, 3])
    assert [round(be.prob(q)) for q in range(4)] == [0, 1, 1, 0]  # 6


def test_multi_control_requires_one_patch():
    be = QrackShorSeamBackend((2,), bulk_qubits=2, is_torus=False)
    with pytest.raises(RuntimeError):
        be.mcx([0, 4], 1)
    be.x(0)
    be.x(1)
    be.ccx(0, 1, 4)  # seam target: decomposed
    assert be.prob(4) > 1 - 1e-3
