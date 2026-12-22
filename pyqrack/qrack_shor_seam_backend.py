# (C) Daniel Strano and the Qrack contributors 2017-2026. All rights reserved.
#
# QrackShorSeamBackend: tiled patches joined by one Shor 9-qubit code per seam
#
# By (Anthropic) Claude and Dan Strano
#
# Use of this source code is governed by an MIT-style license that can be
# found in the LICENSE file or at https://opensource.org/licenses/MIT.
import math
import os
import random

from .qrack_ace_backend import QrackAceBackend, LHVQubit
from .qrack_gate_alu import QrackGateAlu
from .qrack_system import Qrack
from .pauli import Pauli

_IS_QISKIT_AVAILABLE = True
try:
    from qiskit.transpiler import Target, InstructionProperties
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import (
        IGate, UGate, U3Gate, U2Gate, U1Gate,
        XGate, YGate, ZGate, HGate,
        RXGate, RYGate, RZGate,
        SGate, SdgGate, TGate, TdgGate,
        CXGate, CYGate, CZGate, SwapGate, iSwapGate,
        CCXGate, CCZGate, CSwapGate,
        Measure, Reset,
    )
except ImportError:
    _IS_QISKIT_AVAILABLE = False


# --- 2x2 helpers ------------------------------------------------------------------------------------------------

_SQRT1_2 = 1 / math.sqrt(2)
_I2 = [1, 0, 0, 1]


def _mm(a, b):
    """2x2 product a.b, matrices as row-major [m00, m01, m10, m11]."""
    return [
        a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3],
    ]


def _dag(a):
    return [a[0].conjugate(), a[2].conjugate(), a[1].conjugate(), a[3].conjugate()]


def _u_mtrx(th, ph, lm):
    c, s = math.cos(th / 2), math.sin(th / 2)
    eph, elm = complex(math.cos(ph), math.sin(ph)), complex(math.cos(lm), math.sin(lm))
    return [complex(c), -elm * s, eph * s, eph * elm * c]


def _mtrx_to_u(m):
    """(theta, phi, lambda) with U(theta, phi, lambda) equal to m up to global phase."""
    a, b, c = abs(m[0]), abs(m[1]), abs(m[2])
    th = 2 * math.atan2(c, a)
    if a > 1e-12:
        alpha = math.atan2(m[0].imag, m[0].real)
        ph = (math.atan2(m[2].imag, m[2].real) - alpha) if c > 1e-12 else 0.0
        lm = (math.atan2((-m[1]).imag, (-m[1]).real) - alpha) if b > 1e-12 else (
            math.atan2(m[3].imag, m[3].real) - alpha - ph
        )
    else:
        ph = 0.0
        alpha = math.atan2(m[2].imag, m[2].real)
        lm = math.atan2((-m[1]).imag, (-m[1]).real) - alpha
    return th, ph, lm


def _pauli_rot_mtrx(p, th):
    """exp(-i th/2 P), the convention of QrackSimulator.r()."""
    c, s = math.cos(th / 2), math.sin(th / 2)
    if p == Pauli.PauliX:
        return [complex(c), complex(0, -s), complex(0, -s), complex(c)]
    if p == Pauli.PauliY:
        return [complex(c), complex(-s), complex(s), complex(c)]
    if p == Pauli.PauliZ:
        return [complex(c, -s), 0j, 0j, complex(c, s)]
    return list(_I2)


_GATES = {
    "h": [_SQRT1_2, _SQRT1_2, _SQRT1_2, -_SQRT1_2],
    "x": [0, 1, 1, 0],
    "y": [0, -1j, 1j, 0],
    "z": [1, 0, 0, -1],
    "s": [1, 0, 0, 1j],
    "adjs": [1, 0, 0, -1j],
    "t": [1, 0, 0, complex(_SQRT1_2, _SQRT1_2)],
    "adjt": [1, 0, 0, complex(_SQRT1_2, -_SQRT1_2)],
    "sx": [complex(0.5, 0.5), complex(0.5, -0.5), complex(0.5, -0.5), complex(0.5, 0.5)],
    "adjsx": [complex(0.5, -0.5), complex(0.5, 0.5), complex(0.5, 0.5), complex(0.5, -0.5)],
}


# --- engine: ACE with an explicit replica map --------------------------------------------------------------------


class _ShorSeamEngine(QrackAceBackend):
    """QrackAceBackend whose replica structure is given explicitly instead of derived from a row/column grid.

    Every pseudo-QEC mechanism of QrackAceBackend is inherited: real gates where replicas share a simulator,
    (witness-conditioned) classical shadow gates where they don't, correct()'s replica decoder with the
    authority/lineage record, LHV proxies, crossbar replicas, per-patch detection ancillae and SDRP. Replaced: the
    geometry-dependent parts (constructor, num_qubits(), m_all(), the witness distance in _shadow_witnesses()), and
    two corrections:

    * Crossbars are one small simulator PER SEAM (so their size does not grow with the number of seams), and
      QrackAceBackend's crossbar-authority rule is off (_crossbar_sim stays None). That rule makes a clean crossbar
      pair the sole authority because ACE's single shared crossbar is the one copy that sees every seam-to-seam
      coupling; a per-seam crossbar is just a third copy of one code and sees no more history than the home copy.
      With the rule on, the initial encoding made the crossbar the authority of all 9 code qubits, and every later
      re-encoding moved authority back to it, discarding the home copy's real entanglement with home-side bulk
      qubits (measured: H(a); CX(a, seam) read the seam as P(1) = 1.000).
    * _get_bloch_angles()/_rotate_to_bloch(): see their comments (the replica reconciliation rotation was not the
      rotation onto the target direction).
    """

    def __init__(
        self,
        qubits=None,
        sim_counts=None,
        lhv_lqs=(),
        coords=None,
        is_torus=True,
        is_error_detection=True,
        is_boundary_repetition_code=True,
        use_crossbars=True,
        shadow_condition_depth=3,
        sim_kwargs=None,
        to_clone=None,
    ):
        if to_clone:
            qubits = to_clone.qubits[: to_clone._n]
            coords = to_clone._coords
            is_torus = to_clone.is_torus
            is_error_detection = to_clone.is_error_detection
            is_boundary_repetition_code = to_clone.is_boundary_repetition_code
            use_crossbars = to_clone.use_crossbars
            shadow_condition_depth = to_clone.shadow_condition_depth

        # Attributes QrackAceBackend methods read
        self.is_1d_chain = False
        self.is_transpose = False
        self.long_range_columns = None
        self.long_range_rows = None
        self.is_torus = is_torus
        self.is_error_detection = is_error_detection
        self.is_boundary_repetition_code = is_boundary_repetition_code
        self.use_crossbars = use_crossbars
        self.shadow_condition_depth = max(0, int(shadow_condition_depth))
        self._replica_owner = None
        self._coupling_map = None
        self._crossbar_sim = None  # crossbar-authority rule off: see the class docstring
        self._coords = list(coords)
        self._n = len(qubits)
        self._row_length = max(1, self._n)
        self._col_length = 1 if self._n else 0
        self._in_gadget_capture = False
        self.rep_code_ancilla_lq = []

        # Tie tolerance ("is this probability 1/2?"): QrackAceBackend's is a few ulps, but every seam operation is a
        # Shor decode/encode (~25 gates), so rounding accumulates quickly: in single precision the home copy of a
        # seam maximally entangled with a bulk qubit was measured at P(1) - 1/2 = -1.8e-7 after one cycle, growing
        # ~linearly (-4.5e-7 after 5), past ACE's 6e-8. correct() then "decided" from noise and overwrote the
        # other patch's copy. The post-selection tolerance is used for ties instead.
        if Qrack.fppow < 5:
            self._epsilon = self._ps_epsilon = 2**-6
        elif Qrack.fppow > 5:
            self._epsilon = self._ps_epsilon = 2**-27
        else:
            self._epsilon = self._ps_epsilon = 2**-12
        self._rot_epsilon = (1.0 - 1.0 / math.sqrt(2)) / 2

        if to_clone:
            self.qubits = [list(hq) for hq in to_clone.qubits]
            self.detect_ancilla_lq = list(to_clone.detect_ancilla_lq)
            self.lhv = {k: type(v)(to_clone=v) for k, v in to_clone.lhv.items()}
            self._authority = {k: set(v) for k, v in to_clone._authority.items()}
            self._sdrp = to_clone._sdrp
            self.sim = [s.clone() for s in to_clone.sim]
            return

        self.qubits = [list(hq) for hq in qubits]
        self.lhv = {lq: LHVQubit() for lq in lhv_lqs}
        self._authority = {}

        sim_counts = list(sim_counts)
        detect_ancilla = []
        if self.is_error_detection:
            for i in range(len(sim_counts)):
                detect_ancilla.append(sim_counts[i])
                sim_counts[i] += 1
        self.detect_ancilla_lq = []
        for sim_id, phys_idx in enumerate(detect_ancilla):
            self.detect_ancilla_lq.append(len(self.qubits))
            self.qubits.append([(sim_id, phys_idx)])

        if "QRACK_QUNIT_SEPARABILITY_THRESHOLD" in os.environ:
            self._sdrp = min(1, float(os.environ["QRACK_QUNIT_SEPARABILITY_THRESHOLD"]))
        else:
            self._sdrp = 0.0

        sim_kwargs = sim_kwargs or {}
        self.sim = [self._new_patch_sim(max(1, c), sim_kwargs) for c in sim_counts]

    def num_qubits(self):
        return self._n

    def m_all(self):
        result = 0
        order = list(range(self._n))
        random.shuffle(order)
        for lq in order:
            if self.m(lq):
                result |= 1 << lq
        return result

    def _get_bloch_angles(self, hq):
        # As QrackAceBackend._get_bloch_angles(), except that the azimuth is 0 (not atan2 of floating-point noise,
        # which differs from one read to the next) when the replica is within 1e-4 of a pole. Callers compute
        # rotations from (target - current) angle differences, which need a repeatable "current".
        sim = self.sim[hq[0]].clone()
        q = hq[1]
        z = 1 - 2 * sim.prob(q)
        sim.h(q)
        x = 1 - 2 * sim.prob(q)
        sim.h(q)
        sim.adjs(q)
        sim.h(q)
        y = 1 - 2 * sim.prob(q)
        rxy = math.sqrt(x**2 + y**2)
        inclination = math.atan2(rxy, z)
        azimuth = math.atan2(y, x) if rxy > 1e-4 else 0.0
        one_minus_r = 1.0 - math.sqrt(x**2 + y**2 + z**2)
        return azimuth, inclination, one_minus_r

    def _rotate_to_bloch(self, hq, delta_azimuth, delta_inclination):
        # Every caller passes (target - current) angles, with "current" just read by _get_bloch_angles(hq).
        # QrackAceBackend applies those differences directly as one rotation matrix, which maps the replica onto
        # the target only when it starts exactly at |0> with azimuth exactly 0. At either pole the azimuth is
        # atan2(~0, ~0), i.e. floating-point noise, so the rotation axis is effectively random (measured: a stale
        # |0> replica "rotated toward" |+> landed on -Y). Here the target direction is reconstructed from the
        # replica's own current angles and the exact SU(2) rotation from current to target vector is applied.
        a, i, one_minus_r = self._get_bloch_angles(hq)
        if one_minus_r >= 1 - self._epsilon:
            return  # maximally mixed: no direction to rotate
        at, it = a + delta_azimuth, i + delta_inclination
        u = (math.sin(i) * math.cos(a), math.sin(i) * math.sin(a), math.cos(i))
        v = (math.sin(it) * math.cos(at), math.sin(it) * math.sin(at), math.cos(it))
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        sn = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
        dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
        if sn < 1e-12:
            if dot > 0:
                return  # already there
            # antiparallel: any axis perpendicular to u
            p = (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 1.0, 0.0)
            n = (u[1] * p[2] - u[2] * p[1], u[2] * p[0] - u[0] * p[2], u[0] * p[1] - u[1] * p[0])
            sn = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
        nx, ny, nz = n[0] / sn, n[1] / sn, n[2] / sn
        th = math.atan2(sn, dot)
        c, s = math.cos(th / 2), math.sin(th / 2)
        # exp(-i th/2 n.sigma)
        m = [complex(c, -s * nz), complex(-s * ny, -s * nx), complex(s * ny, -s * nx), complex(c, s * nz)]
        self.sim[hq[0]].mtrx(m, hq[1])

    def _shadow_witnesses(self, c, t):
        # As QrackAceBackend._shadow_witnesses(), with distance measured between explicit coordinates.
        lq_c = self._owner_of(c)
        lq_t = self._owner_of(t)
        if (lq_c is None) or (lq_c >= self._n):
            return []
        s1, s2 = c[0], t[0]
        pc = self._coords[lq_c]
        found = []
        for lq in range(self._n):
            if lq in (lq_c, lq_t):
                continue
            hq = self.qubits[lq]
            if len(hq) < 2:
                continue
            i1 = next((i for i, b in enumerate(hq) if b[0] == s1), None)
            i2 = next((i for i, b in enumerate(hq) if b[0] == s2), None)
            if (i1 is None) or (i2 is None):
                continue
            fresh = self._authority.get(lq)
            if fresh and ((i1 not in fresh) or (i2 not in fresh)):
                continue
            dist = sum(abs(x - y) for x, y in zip(self._coords[lq], pc))
            found.append((dist, lq, hq[i1][1], hq[i2][1]))
        found.sort()
        return [(i1, i2) for _, _, i1, i2 in found[: self.shadow_condition_depth]]


# --- user-facing back end ----------------------------------------------------------------------------------------


class QrackShorSeamBackend(QrackGateAlu):
    """Tiled patches of "bulk" qubits, joined across every patch seam by ONE Shor 9-qubit code.

    Patches tile a 1-, 2- or 3-dimensional grid (patch_grid). Each patch holds bulk_qubits user qubits, which are
    plain, exact qubits of that patch's QrackSimulator. Between every pair of adjacent patches (and, with is_torus,
    across each wrapped edge of length >= 3) there is exactly one "seam" user qubit, and there are no corner seams:
    diagonal patches are connected only through the seams between them.

    Each seam qubit is a Shor 9-qubit code over the QrackAceBackend machinery. As in the 2-patch straddles of
    ace_shor_9_bloch.py, the seam's HOME patch holds a replica of all 9 code qubits, so every encoding gate is real
    there. By default (is_full_seam_replica=True) the NEIGHBOR patch also holds all 9, as does a small per-seam
    crossbar simulator (with LHV proxies), so a seam can be decoded and read out completely on either side.
    With is_full_seam_replica=False, the layout is exactly the script's "vertical 2-patch straddle": block 0 is
    home-only, and blocks 1-2 are replicated (measured worse: a classical |1> crossed a seam with P = 0.83-0.93
    instead of 1). The logical state is stored rotated by RY(pi/4) -- halfway between the Z and X bases -- before
    encoding, as in that script.

    Gates on a seam qubit decode it into one code qubit (a "root"), act there, reconcile the root's replicas with
    QrackAceBackend's decoder, and re-encode. The root has a replica on the partner's side (with
    is_full_seam_replica=False: block 0's leader for the home side, block 1's for the neighbor side).
    Single-qubit gates on a seam are composed classically and applied at the next decode (exact, and free).
    Bulk qubits are never encoded. Freshness (QrackAceBackend's authority record) is tracked per seam: see
    _set_seam_authority().

    Measured behaviour (validation scripts accompany this patch):
      * The seam's own logical state is fully coherent across the patch boundary. ace_shor_9_bloch.py's estimator
        on the 9 code qubits, after decoding and re-encoding through either side's root, gives average fidelity
        1.00 (shot noise) over the six axis states, in 1D, 2D and 3D tilings.
      * Classical bits and arbitrary single-qubit (product) states cross a seam exactly (fidelity 1.000), by SWAP
        or by three CNOTs, in both directions, and seam-to-seam through a shared patch.
      * Cross-patch ENTANGLEMENT is limited as in QrackAceBackend, because each patch is a separate state vector.
        While a seam stays entangled with bulk qubits on both sides, Z correlations reach the readout (seams are
        measured first, which collapses their copies in both patches): GHZ(a, seam, b) gives <Z_a Z_b> = 1.000,
        versus 0.50 for an ACE boundary qubit. But X-basis (phase) coherence across patches is not carried
        (<XXX> ~ 0), a Bell pair whose mediating seam has been uncomputed is lost (fidelity ~0.25, as with ACE),
        and the outcome of a cross-patch correlation is fixed once per prepared state (the shadow decision), so
        statistics must be gathered over independent preparations. A GHZ state spread over several patches keeps
        Z agreement 1.000 along a chain, falling to 0.6-0.75 where a patch fans out to two seams.
      * Memory: a patch's simulator holds 9 code qubits per adjacent seam, which merge into one ket only when those
        seams become mutually entangled (e.g. 38 qubits per patch on a 3x3 torus with bulk_qubits=1).

    User qubit indices: patch p's bulk qubits are p * bulk_qubits ... p * bulk_qubits + bulk_qubits - 1, with patches
    numbered row-major over patch_grid (last axis fastest); seam qubits follow, in get_seams() order.

    QrackSimulator's ALU API (via QrackGateAlu) runs natively when every qubit is a bulk qubit of one patch.

    Args:
        patch_grid(int or tuple): patches per axis, 1 to 3 axes (an int means a 1D chain).
        bulk_qubits(int): bulk (unencoded) qubits per patch.
        is_torus(bool): wrap-around seams on every axis of length >= 3.
        is_error_detection, is_boundary_repetition_code, use_crossbars, shadow_condition_depth: as for
            QrackAceBackend, applied to the code qubits' replicas.
        is_full_seam_replica(bool): neighbor patch holds all 9 code qubits (True, default) or only blocks 1-2.
        is_schmidt_decompose_multi, is_stabilizer_hybrid, is_binary_decision_tree, is_gpu, is_host_pointer,
        is_near_clifford_tableau_writer, noise: passed to every patch's QrackSimulator.
    """

    # Logical storage frame of every seam: R = RY(pi/4) = U(pi/4, 0, 0), applied before encoding.
    _R = _u_mtrx(math.pi / 4, 0, 0)
    _R_DAG = _dag(_u_mtrx(math.pi / 4, 0, 0))

    _BLOCKS = ((0, 1, 2), (3, 4, 5), (6, 7, 8))

    def __init__(
        self,
        patch_grid=(2,),
        bulk_qubits=4,
        is_torus=True,
        is_schmidt_decompose_multi=False,
        is_stabilizer_hybrid=False,
        is_binary_decision_tree=False,
        is_gpu=True,
        is_host_pointer=(True if os.environ.get("PYQRACK_HOST_POINTER_DEFAULT_ON") else False),
        is_near_clifford_tableau_writer=False,
        noise=0,
        is_error_detection=True,
        is_boundary_repetition_code=True,
        use_crossbars=True,
        shadow_condition_depth=3,
        is_full_seam_replica=True,
        to_clone=None,
    ):
        if to_clone:
            patch_grid = to_clone.patch_grid
            bulk_qubits = to_clone.bulk_qubits
            is_torus = to_clone.is_torus
            is_full_seam_replica = to_clone.is_full_seam_replica

        if isinstance(patch_grid, int):
            patch_grid = (patch_grid,)
        patch_grid = tuple(int(d) for d in patch_grid)
        if not (1 <= len(patch_grid) <= 3) or any(d < 1 for d in patch_grid):
            raise ValueError("QrackShorSeamBackend: patch_grid must have 1 to 3 axes, each of length >= 1.")
        bulk_qubits = int(bulk_qubits)
        if bulk_qubits < 0:
            raise ValueError("QrackShorSeamBackend: bulk_qubits must be >= 0.")

        self.patch_grid = patch_grid
        self.bulk_qubits = bulk_qubits
        self.is_torus = is_torus
        self.is_full_seam_replica = is_full_seam_replica
        self._coupling_map = None

        # Patch coordinates, row-major (last axis fastest)
        self._patch_coords = [()]
        for d in patch_grid:
            self._patch_coords = [c + (i,) for c in self._patch_coords for i in range(d)]
        self._patch_index = {c: i for i, c in enumerate(self._patch_coords)}
        n_patches = len(self._patch_coords)

        # Seams: (home patch, neighbor patch, axis). One per adjacent pair, plus torus wraps on axes of length >= 3
        # (on a length-2 axis the wrap would join the same pair twice).
        seams = []
        for p, c in enumerate(self._patch_coords):
            for ax, d in enumerate(patch_grid):
                if c[ax] + 1 < d:
                    nc = c[:ax] + (c[ax] + 1,) + c[ax + 1:]
                elif is_torus and (d >= 3) and (c[ax] == d - 1):
                    nc = c[:ax] + (0,) + c[ax + 1:]
                else:
                    continue
                seams.append((p, self._patch_index[nc], ax))
        self._seams = seams
        n_bulk = n_patches * bulk_qubits
        self._n = n_bulk + len(seams)

        if to_clone:
            self._engine = to_clone._engine.clone()
            self._pending = {k: list(v) for k, v in to_clone._pending.items()}
            self._seam_auth = dict(to_clone._seam_auth)
            return

        # Engine replica map
        sim_counts = [0] * n_patches
        qubits = []
        coords = []
        lhv_lqs = []

        def pcoord(p):
            c = self._patch_coords[p]
            return tuple(10.0 * x for x in c) + (0.0,) * (3 - len(c))

        for p in range(n_patches):
            for _ in range(bulk_qubits):
                qubits.append([(p, sim_counts[p])])
                sim_counts[p] += 1
                coords.append(pcoord(p))

        for k, (home, nbr, ax) in enumerate(seams):
            xbar = None
            if use_crossbars:
                xbar = len(sim_counts)
                sim_counts.append(0)
            base = pcoord(home)
            for blk, members in enumerate(self._BLOCKS):
                for m in members:
                    hq = [(home, sim_counts[home])]
                    sim_counts[home] += 1
                    if is_full_seam_replica or (blk > 0):
                        hq.append((nbr, sim_counts[nbr]))
                        sim_counts[nbr] += 1
                        if xbar is not None:
                            hq.append((xbar, sim_counts[xbar]))
                            sim_counts[xbar] += 1
                        lhv_lqs.append(len(qubits))
                    qubits.append(hq)
                    # Witness geometry: code qubits sit on the seam, block 0 nearest home
                    cc = list(base)
                    cc[ax] += 3.0 + 2.0 * blk
                    coords.append(tuple(cc))

        self._engine = _ShorSeamEngine(
            qubits=qubits,
            sim_counts=sim_counts,
            lhv_lqs=lhv_lqs,
            coords=coords,
            is_torus=is_torus,
            is_error_detection=is_error_detection,
            is_boundary_repetition_code=is_boundary_repetition_code,
            use_crossbars=use_crossbars,
            shadow_condition_depth=shadow_condition_depth,
            sim_kwargs=dict(
                is_schmidt_decompose_multi=is_schmidt_decompose_multi,
                is_stabilizer_hybrid=is_stabilizer_hybrid,
                is_binary_decision_tree=is_binary_decision_tree,
                is_gpu=is_gpu,
                is_host_pointer=is_host_pointer,
                is_near_clifford_tableau_writer=is_near_clifford_tableau_writer,
                noise=noise,
            ),
        )

        # Pending single-qubit gates per seam (user frame), applied at the next decode
        self._pending = {}
        # Seam-level authority (see _set_seam_authority)
        self._seam_auth = {}

        # Every seam starts in encoded |0>: R|0> on the home root, then encode.
        for k in range(len(seams)):
            root = self._member(k, 0, 0)
            self._engine.u(root, math.pi / 4, 0, 0)
            self._encode(k, 0)

    # --- structure ----------------------------------------------------------------------------------------------

    def clone(self):
        return type(self)(to_clone=self)

    def num_qubits(self):
        return self._n

    def get_seams(self):
        """[(home patch, neighbor patch, axis)] for seam user qubits num_patches() * bulk_qubits + k."""
        return list(self._seams)

    def num_patches(self):
        return len(self._patch_coords)

    def get_patch_coordinates(self, patch):
        return self._patch_coords[patch]

    @property
    def sim(self):
        """The patch (and crossbar) QrackSimulators of the underlying engine."""
        return self._engine.sim

    def set_sdrp(self, sdrp):
        self._engine.set_sdrp(sdrp)

    def _seam_of(self, q):
        k = q - self.num_patches() * self.bulk_qubits
        return k if k >= 0 else None

    def patches_of(self, q):
        """Patches user qubit q can couple within: (patch,) for bulk, (home, neighbor) for a seam."""
        k = self._seam_of(q)
        if k is None:
            return (self._engine.qubits[q][0][0],)
        home, nbr, _ = self._seams[k]
        return (home, nbr)

    def _member(self, k, blk, i):
        return self.num_patches() * self.bulk_qubits + 9 * k + self._BLOCKS[blk][i]

    # --- Shor-9 encode / decode (on engine qubits) --------------------------------------------------------------

    def _encode(self, k, root_blk):
        e = self._engine
        leads = [self._member(k, b, 0) for b in range(3)]
        a = leads[root_blk]
        others = [x for x in leads if x != a]
        for o in others:
            e.cx(a, o)
        for x in leads:
            e.h(x)
        for b in range(3):
            e.cx(leads[b], self._member(k, b, 1))
            e.cx(leads[b], self._member(k, b, 2))

    def _decode(self, k, root_blk):
        e = self._engine
        leads = [self._member(k, b, 0) for b in range(3)]
        for b in range(3):
            e.cx(leads[b], self._member(k, b, 2))
            e.cx(leads[b], self._member(k, b, 1))
        for x in leads:
            e.h(x)
        a = leads[root_blk]
        others = [x for x in leads if x != a]
        for o in reversed(others):
            e.cx(a, o)
        return a

    def _engine_mtrx(self, m, lq):
        # Skip (exactly) identity-up-to-global-phase, which is common after composing a gate with its inverse.
        if (abs(m[1]) < 1e-12) and (abs(m[2]) < 1e-12) and (abs(m[3] - m[0]) < 1e-12):
            return
        th, ph, lm = _mtrx_to_u(m)
        self._engine.u(lq, th, ph, lm)

    # Seam-level authority. QrackAceBackend's authority record says which replica(s) of a boundary qubit are fresh
    # (received the last REAL gate). Inside a seam every gate between code qubits is a matched real gate in every
    # simulator, so freshness is a property of a whole COPY of the code -- the copy in one patch -- not of single
    # code qubits. Left to per-qubit lineage, re-encoding a root whose fresh copy is the neighbor's (after a gate
    # with a neighbor-side bulk qubit) among code qubits whose fresh copy is the home one finds no common fresh
    # simulator and falls back to "every copy is fresh": the record is erased, and the decoder then blends a stale
    # copy into readout. So the record is kept per seam, as a set of simulators (None: every copy is fresh), and
    # written onto all 9 code qubits after each decode and re-encode.

    def _set_seam_authority(self, k, sims):
        e = self._engine
        self._seam_auth[k] = None if sims is None else frozenset(sims)
        for blk in range(3):
            for i in range(3):
                lq = self._member(k, blk, i)
                hq = e.qubits[lq]
                if len(hq) < 2:
                    continue
                fresh = set(range(len(hq))) if sims is None else {j for j, b in enumerate(hq) if b[0] in sims}
                if (not fresh) or (len(fresh) == len(hq)):
                    e._authority.pop(lq, None)
                else:
                    e._authority[lq] = fresh

    def _open(self, k, root_blk):
        """Decode seam k into the leader of block root_blk, holding the user state (pending gates applied)."""
        root = self._decode(k, root_blk)
        self._set_seam_authority(k, self._seam_auth.get(k))
        m = self._R_DAG
        p = self._pending.pop(k, None)
        if p is not None:
            m = _mm(p, m)
        self._engine_mtrx(m, root)
        return root

    def _close(self, k, root_blk):
        e = self._engine
        root = self._member(k, root_blk, 0)
        # Reconcile the root's replicas (QrackAceBackend's decoder: authority copy, crossbar, LHV) before
        # re-encoding. A gate with a partner on one side leaves the other patch's copy stale, and the encoding
        # gates below never trigger correct() themselves: all 9 code qubits share the same simulators, so every
        # encoding CNOT takes _apply_coupling()'s exact, matched-replica path.
        e.correct(root)
        fresh = e._authority.get(root)
        hq = e.qubits[root]
        sims = None if not fresh else {hq[i][0] for i in fresh}
        self._engine_mtrx(self._R, root)
        self._encode(k, root_blk)
        self._set_seam_authority(k, sims)

    def _root_blk(self, k, patch):
        """Block whose leader has a replica in `patch`. With full seam replicas every block does (use 0);
        otherwise block 0 is home-only, so the neighbor side decodes into block 1."""
        if self.is_full_seam_replica:
            return 0
        home, nbr, _ = self._seams[k]
        return 1 if (patch == nbr and patch != home) else 0

    def _shared_patch(self, qs):
        common = None
        for q in qs:
            ps = set(self.patches_of(q))
            common = ps if common is None else (common & ps)
        if not common:
            return None
        # Prefer a patch that is home to the most seams involved (more code qubits single-replica there).
        def score(p):
            return sum(1 for q in qs if (self._seam_of(q) is not None) and self._seams[self._seam_of(q)][0] == p)
        return max(sorted(common), key=score)

    def _with_access(self, qs, fn):
        """Run fn(*engine_qubits) with every seam among user qubits qs decoded into a root on the shared side."""
        patch = self._shared_patch(qs)
        opened = []
        internal = []
        for q in qs:
            k = self._seam_of(q)
            if k is None:
                internal.append(q)
                continue
            blk = 0 if patch is None else self._root_blk(k, patch)
            internal.append(self._open(k, blk))
            opened.append((k, blk))
        try:
            return fn(*internal)
        finally:
            for k, blk in reversed(opened):
                self._close(k, blk)

    # --- single-qubit gates ------------------------------------------------------------------------------------

    def _1q(self, q, m, engine_fn):
        k = self._seam_of(q)
        if k is None:
            engine_fn()
            return
        p = self._pending.get(k)
        self._pending[k] = list(m) if p is None else _mm(m, p)

    def mtrx(self, m, q):
        m = [complex(x) for x in m]
        self._1q(q, m, lambda: self._engine_mtrx(m, q))

    def u(self, q, th, ph, lm):
        self._1q(q, _u_mtrx(th, ph, lm), lambda: self._engine.u(q, th, ph, lm))

    def r(self, p, th, q):
        self._1q(q, _pauli_rot_mtrx(p, th), lambda: self._engine.r(p, th, q))

    def h(self, q):
        self._1q(q, _GATES["h"], lambda: self._engine.h(q))

    def x(self, q):
        self._1q(q, _GATES["x"], lambda: self._engine.x(q))

    def y(self, q):
        self._1q(q, _GATES["y"], lambda: self._engine.y(q))

    def z(self, q):
        self._1q(q, _GATES["z"], lambda: self._engine.z(q))

    def s(self, q):
        self._1q(q, _GATES["s"], lambda: self._engine.s(q))

    def adjs(self, q):
        self._1q(q, _GATES["adjs"], lambda: self._engine.adjs(q))

    def t(self, q):
        self._1q(q, _GATES["t"], lambda: self._engine.t(q))

    def adjt(self, q):
        self._1q(q, _GATES["adjt"], lambda: self._engine.adjt(q))

    def sx(self, q):
        self._1q(q, _GATES["sx"], lambda: self._engine.sx(q))

    def adjsx(self, q):
        self._1q(q, _GATES["adjsx"], lambda: self._engine.adjsx(q))

    # --- two-qubit gates ---------------------------------------------------------------------------------------

    def _2q(self, a, b, name):
        if a == b:
            raise ValueError("QrackShorSeamBackend: a two-qubit gate needs two distinct qubits.")
        if (self._seam_of(a) is None) and (self._seam_of(b) is None):
            getattr(self._engine, name)(a, b)
            return
        self._with_access([a, b], lambda x, y: getattr(self._engine, name)(x, y))

    def cx(self, a, b):
        self._2q(a, b, "cx")

    def cy(self, a, b):
        self._2q(a, b, "cy")

    def cz(self, a, b):
        self._2q(a, b, "cz")

    def acx(self, a, b):
        self._2q(a, b, "acx")

    def acy(self, a, b):
        self._2q(a, b, "acy")

    def acz(self, a, b):
        self._2q(a, b, "acz")

    def _engine_swap(self, x, y):
        e = self._engine
        sx = {b[0] for b in e.qubits[x]}
        sy = {b[0] for b in e.qubits[y]}
        if sx.isdisjoint(sy) and ((len(e.qubits[x]) > 1) or (len(e.qubits[y]) > 1)):
            # QrackAceBackend.swap() would relabel replica lists here, which would move a code qubit out of its
            # seam's layout; use 3 CNOTs instead.
            e.cx(x, y)
            e.cx(y, x)
            e.cx(x, y)
        else:
            e.swap(x, y)

    def swap(self, a, b):
        if a == b:
            return
        if (self._seam_of(a) is None) and (self._seam_of(b) is None):
            self._engine.swap(a, b)
            self._coupling_map = None  # (a bulk-bulk swap across patches relabels which patch each lives in)
            return
        self._with_access([a, b], self._engine_swap)

    def iswap(self, a, b):
        self.swap(a, b)
        self.cz(a, b)
        self.s(a)
        self.s(b)

    def adjiswap(self, a, b):
        self.adjs(b)
        self.adjs(a)
        self.cz(a, b)
        self.swap(a, b)

    def _mc(self, controls, t, name, anti=False):
        if len(controls) == 1:
            (getattr(self, ("a" if anti else "") + name))(controls[0], t)
            return
        qs = list(controls) + [t]
        if any(self._seam_of(q) is not None for q in qs):
            raise RuntimeError(
                "QrackShorSeamBackend.m" + ("a" if anti else "") + name
                + "() supports more than 1 control only for bulk qubits of one patch!"
            )
        getattr(self._engine, "m" + ("a" if anti else "") + name)(list(controls), t)

    def mcx(self, c, t):
        self._mc(c, t, "cx")

    def mcy(self, c, t):
        self._mc(c, t, "cy")

    def mcz(self, c, t):
        self._mc(c, t, "cz")

    def macx(self, c, t):
        self._mc(c, t, "cx", True)

    def macy(self, c, t):
        self._mc(c, t, "cy", True)

    def macz(self, c, t):
        self._mc(c, t, "cz", True)

    def cswap(self, c, a, b):
        if any(self._seam_of(q) is not None for q in list(c) + [a, b]):
            raise RuntimeError("QrackShorSeamBackend.cswap() supports only bulk qubits of one patch!")
        self._engine.cswap(list(c), a, b)

    def _ccx_decomp(self, c1, c2, t):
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

    def ccx(self, c1, c2, t):
        if all(self._seam_of(q) is None for q in (c1, c2, t)):
            self._engine.ccx(c1, c2, t)
        else:
            self._ccx_decomp(c1, c2, t)

    def ccz(self, c1, c2, t):
        self.h(t)
        self.ccx(c1, c2, t)
        self.h(t)

    def ccy(self, c1, c2, t):
        self.adjs(t)
        self.ccx(c1, c2, t)
        self.s(t)

    # --- measurement -------------------------------------------------------------------------------------------

    def _seam_read(self, k, fn):
        """Decode seam k (home root, a single-replica code qubit), run fn(root), re-encode."""
        root = self._open(k, 0)
        try:
            return fn(root)
        finally:
            self._close(k, 0)

    def prob(self, q):
        k = self._seam_of(q)
        if k is None:
            return self._engine.prob(q)
        return self._seam_read(k, self._engine.prob)

    def m(self, q):
        k = self._seam_of(q)
        if k is None:
            return self._engine.m(q)
        return self._seam_read(k, self._engine.m)

    def force_m(self, q, result):
        k = self._seam_of(q)
        if k is None:
            return self._engine.force_m(q, result)
        return self._seam_read(k, lambda root: self._engine.force_m(root, result))

    def _m_seam_discard(self, k):
        """Measure seam k for a copy that will be discarded: no re-encoding afterwards, and (with full seam
        replicas) the decode is applied directly in each simulator holding a copy of the code. Every decoding gate
        is a matched real gate in every such simulator, which is what QrackAceBackend does for it too; skipped are
        only its per-gate bookkeeping (lineage, which _set_seam_authority() overrides anyway, and the code qubits'
        LHV proxies, which matter to no later operation on a discarded copy). Measured ~3x faster per shot."""
        e = self._engine
        root = self._member(k, 0, 0)
        if not self.is_full_seam_replica:
            root = self._open(k, 0)
            return e.m(root)
        leads = [self._member(k, b, 0) for b in range(3)]
        for slot in range(len(e.qubits[root])):
            sim = e.sim[e.qubits[root][slot][0]]
            idx = lambda lq: e.qubits[lq][slot][1]  # noqa: E731
            for b in range(3):
                sim.mcx([idx(leads[b])], idx(self._member(k, b, 2)))
                sim.mcx([idx(leads[b])], idx(self._member(k, b, 1)))
            for x in leads:
                sim.h(idx(x))
            for o in reversed(leads[1:]):
                sim.mcx([idx(root)], idx(o))
        self._set_seam_authority(k, self._seam_auth.get(k))
        m = self._R_DAG
        p = self._pending.pop(k, None)
        if p is not None:
            m = _mm(p, m)
        self._engine_mtrx(m, root)
        return e.m(root)

    def m_all(self):
        # Seams first: a seam readout force-collapses its code qubits' replicas in BOTH patches, which is the only
        # channel by which a correlation the seam carries across the patch boundary reaches the readout. Measuring
        # a bulk qubit first would collapse only its own patch's copy. Within each group, random order (as in
        # QrackAceBackend, to amortize error).
        return self._m_all(discard=False)

    def _m_all(self, discard):
        nb = self.num_patches() * self.bulk_qubits
        seams = list(range(nb, self._n))
        bulk = list(range(nb))
        random.shuffle(seams)
        random.shuffle(bulk)
        result = 0
        for q in seams:
            if self._m_seam_discard(q - nb) if discard else self.m(q):
                result |= 1 << q
        for q in bulk:
            if self._engine.m(q):
                result |= 1 << q
        return result

    def measure_shots(self, q, s):
        # Every qubit is measured (m_all), not only those requested: see m_all(). Each shot measures a clone that is
        # then discarded (see _m_seam_discard()).
        samples = []
        for _ in range(s):
            _sample = self.clone()._m_all(discard=True)
            sample = 0
            for i in range(len(q)):
                if (_sample >> q[i]) & 1:
                    sample |= 1 << i
            samples.append(sample)
        return samples

    # --- ALU host hooks (see pyqrack.qrack_gate_alu) -----------------------------------------------------------

    def _alu_native(self, method, qubits, args):
        if any(self._seam_of(q) is not None for q in qubits):
            return False
        return self._engine._alu_native(method, list(qubits), args)

    def _alu_mcx_native(self, c, t):
        if any(self._seam_of(q) is not None for q in list(c) + [t]):
            return False
        return self._engine._alu_mcx_native(c, t)

    def _alu_patch_of(self, q):
        return self.patches_of(q)[0]

    def _alu_phase(self, theta, q):
        self.u(q, 0.0, 0.0, theta)

    # --- coupling map / Qiskit ---------------------------------------------------------------------------------

    def get_logical_coupling_map(self):
        """Pairs (a, b) that share a patch: bulk-bulk in one patch, seam-bulk on either side of the seam, and
        seam-seam where two seams meet at a patch."""
        if self._coupling_map:
            return self._coupling_map
        by_patch = {}
        for q in range(self._n):
            for p in self.patches_of(q):
                by_patch.setdefault(p, set()).add(q)
        cmap = set()
        for qs in by_patch.values():
            for a in qs:
                for b in qs:
                    if a != b:
                        cmap.add((a, b))
        self._coupling_map = sorted(cmap)
        return self._coupling_map

    def get_target(self, description=None):
        """qiskit Target: 1-qubit gates on all qubits; 2-qubit gates on the coupling map; ccx/ccz/cswap on bulk
        triples of one patch. No error rates are attached (the seam couplers have not been characterised)."""
        if not _IS_QISKIT_AVAILABLE:
            raise RuntimeError("QrackShorSeamBackend.get_target() requires Qiskit to be installed!")
        n = self._n
        tgt = Target(num_qubits=n, description=description)
        theta, phi, lam = Parameter("theta"), Parameter("phi"), Parameter("lam")
        one = lambda: {(q,): InstructionProperties() for q in range(n)}
        for g in (
            IGate(), UGate(theta, phi, lam), U3Gate(theta, phi, lam), U2Gate(phi, lam), U1Gate(lam),
            RXGate(theta), RYGate(theta), RZGate(theta), HGate(), XGate(), YGate(), ZGate(),
            SGate(), SdgGate(), TGate(), TdgGate(),
        ):
            tgt.add_instruction(g, one())
        pairs = self.get_logical_coupling_map()
        for g in (CXGate(), CYGate(), CZGate(), SwapGate(), iSwapGate()):
            tgt.add_instruction(g, {pr: InstructionProperties() for pr in pairs})
        ccx_props, cswap_props = {}, {}
        for p in range(self.num_patches()):
            bulk = [q for q in range(self.num_patches() * self.bulk_qubits) if self.patches_of(q) == (p,)]
            for pivot in bulk:
                others = [q for q in bulk if q != pivot]
                for i in others:
                    for j in others:
                        if i != j:
                            ccx_props[(i, j, pivot)] = InstructionProperties()
                            cswap_props[(pivot, i, j)] = InstructionProperties()
        if ccx_props:
            tgt.add_instruction(CCXGate(), ccx_props)
            tgt.add_instruction(CCZGate(), ccx_props)
        if cswap_props:
            tgt.add_instruction(CSwapGate(), cswap_props)
        tgt.add_instruction(Measure(), one())
        tgt.add_instruction(Reset(), one())
        return tgt

    # Qiskit circuit execution is QrackAceBackend's, unchanged: it only calls this class's own gate methods.
    _apply_op = QrackAceBackend._apply_op
    _add_sample_measure = QrackAceBackend._add_sample_measure
    run_qiskit_circuit = QrackAceBackend.run_qiskit_circuit
    get_qiskit_basis_gates = staticmethod(QrackAceBackend.get_qiskit_basis_gates)
