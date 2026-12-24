# (C) Daniel Strano and the Qrack contributors 2017-2025. All rights reserved.
#
# Use of this source code is governed by an MIT-style license that can be
# found in the LICENSE file or at https://opensource.org/licenses/MIT.
#
# Produced with input from (OpenAI) ChatGPT and (Anthropic) Claude
import math
import os
import random

from .qrack_system import Qrack
from .qrack_simulator import QrackSimulator
from .qrack_gate_alu import QrackGateAlu
from .pauli import Pauli


_IS_QISKIT_AVAILABLE = True
try:
    from qiskit.circuit.quantumcircuit import QuantumCircuit
    from qiskit.compiler import transpile
    from qiskit.quantum_info.operators.symplectic.clifford import Clifford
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

_IS_QISKIT_AER_AVAILABLE = True
try:
    from qiskit_aer.noise import NoiseModel, depolarizing_error, pauli_error
except ImportError:
    _IS_QISKIT_AER_AVAILABLE = False


# Initial stub and concept produced through conversation with Elara
# (the custom OpenAI GPT)
class LHVQubit:
    def __init__(self, to_clone=None):
        # Initial state in "Bloch vector" terms, defaults to |0⟩
        if to_clone:
            self.bloch = to_clone.bloch.copy()
        else:
            self.reset()

    def reset(self):
        self.bloch = [0.0, 0.0, 1.0]

    # Exact Bloch-vector actions (each Pauli is a pi rotation about its own
    # axis, flipping the other two components; H swaps X and Z and flips Y).
    # The previous versions flipped only one component (and h() was a
    # 45-degree rotation that is not its own inverse), so correct()'s
    # h()...h() phase sandwich did not restore the proxy.

    def h(self):
        x, y, z = self.bloch
        self.bloch = [z, -y, x]

    def x(self):
        x, y, z = self.bloch
        self.bloch = [x, -y, -z]

    def y(self):
        x, y, z = self.bloch
        self.bloch = [-x, y, -z]

    def z(self):
        x, y, z = self.bloch
        self.bloch = [-x, -y, z]

    def rx(self, theta):
        # Rotate Bloch vector around X-axis by angle theta
        x, y, z = self.bloch
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)
        new_y = cos_theta * y - sin_theta * z
        new_z = sin_theta * y + cos_theta * z
        self.bloch = [x, new_y, new_z]

    def ry(self, theta):
        # Rotate Bloch vector around Y-axis by angle theta
        x, y, z = self.bloch
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)
        new_x = cos_theta * x + sin_theta * z
        new_z = -sin_theta * x + cos_theta * z
        self.bloch = [new_x, y, new_z]

    def rz(self, theta):
        # Rotate Bloch vector around Z-axis by angle theta (in radians)
        x, y, z = self.bloch
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)
        new_x = cos_theta * x - sin_theta * y
        new_y = sin_theta * x + cos_theta * y
        self.bloch = [new_x, new_y, z]

    def u(self, theta, phi, lam):
        # Apply general single-qubit unitary gate
        self.rz(lam)
        self.ry(theta)
        self.rz(phi)

    def s(self):
        self.rz(math.pi / 2)

    def adjs(self):
        self.rz(-math.pi / 2)

    def sx(self):
        self.u(
            math.pi / 2,
            -math.pi / 2,
            math.pi / 2
        )

    def adjsx(self):
        self.u(
            -math.pi / 2,
            -math.pi / 2,
            math.pi / 2
        )

    def t(self):
        self.rz(math.pi / 4)

    def adjt(self):
        self.rz(-math.pi / 4)

    # Provided verbatim by Elara (the custom OpenAI GPT):
    def mtrx(self, matrix):
        """
        Apply a 2x2 unitary matrix to the LHV Bloch vector using only standard math/cmath.
        Matrix format: [a, b, c, d] for [[a, b], [c, d]]
        """
        a, b, c, d = matrix

        # Current Bloch vector
        x, y, z = self.bloch

        # Convert to density matrix ρ = ½ (I + xσx + yσy + zσz)
        rho = [[(1 + z) / 2, (x - 1j * y) / 2], [(x + 1j * y) / 2, (1 - z) / 2]]

        # Compute U * ρ
        u_rho = [
            [a * rho[0][0] + b * rho[1][0], a * rho[0][1] + b * rho[1][1]],
            [c * rho[0][0] + d * rho[1][0], c * rho[0][1] + d * rho[1][1]],
        ]

        # Compute (U * ρ) * U†
        rho_prime = [
            [
                u_rho[0][0] * a.conjugate() + u_rho[0][1] * b.conjugate(),
                u_rho[0][0] * c.conjugate() + u_rho[0][1] * d.conjugate(),
            ],
            [
                u_rho[1][0] * a.conjugate() + u_rho[1][1] * b.conjugate(),
                u_rho[1][0] * c.conjugate() + u_rho[1][1] * d.conjugate(),
            ],
        ]

        # Extract Bloch components: Tr(ρ'σi) = 2 * Re[...]
        new_x = 2 * rho_prime[0][1].real + 2 * rho_prime[1][0].real
        new_y = 2 * (rho_prime[0][1].imag - rho_prime[1][0].imag)
        new_z = 2 * rho_prime[0][0].real - 1  # since Tr(ρ') = 1

        p = math.sqrt(new_x**2 + new_y**2 + new_z**2)

        new_x /= p
        new_y /= p
        new_z /= p

        self.bloch = [new_x, new_y, new_z]

    def prob(self, basis=Pauli.PauliZ):
        """Sample a classical outcome from the current 'quantum' state"""
        if basis == Pauli.PauliZ:
            prob_1 = (1 - self.bloch[2]) / 2
        elif basis == Pauli.PauliX:
            prob_1 = (1 - self.bloch[0]) / 2
        elif basis == Pauli.PauliY:
            prob_1 = (1 - self.bloch[1]) / 2
        else:
            raise ValueError(f"Unsupported basis: {basis}")
        return prob_1

    def m(self):
        result = random.random() < self.prob()
        self.reset()
        if result:
            self.x()
        return result


# Provided by Elara (the custom OpenAI GPT)
def _cpauli_lhv(prob, targ, axis, anti, theta=math.pi):
    """
    Apply a 'soft' controlled-Pauli gate: rotate target qubit
    proportionally to control's Z expectation value.

    theta: full rotation angle if control in |1⟩
    """
    # Control influence is (1 - ctrl.bloch[2]) / 2 = P(|1⟩)
    # BUT we avoid collapse by using the expectation value:
    control_influence = (1 - prob) if anti else prob
    control_influence = min(1.0, max(0.0, control_influence))

    # Angle that reproduces the controlled-Pauli's mixture, not a linear
    # fraction of theta. Applying the Pauli with probability p scales the
    # target's Bloch components off the Pauli's axis by (1 - 2p); a rotation
    # by phi about that axis scales the component it starts in by cos(phi).
    # So cos(phi) = 1 - 2p, i.e. phi = 2*asin(sqrt(p)): e.g. a fresh |0>
    # target ends at P(1) = p exactly, where the old linear rule
    # (phi = p*pi) gave sin^2(p*pi/2) (0.146 at p = 0.25), matching only at
    # p = 0, 1/2, 1. (Exact for theta = pi, the only value ever passed;
    # other theta scale proportionally.)
    effective_theta = 2 * math.asin(math.sqrt(control_influence)) * (theta / math.pi)

    # Apply partial rotation to target qubit:
    if axis == Pauli.PauliX:
        targ.rx(effective_theta)
    elif axis == Pauli.PauliY:
        targ.ry(effective_theta)
    elif axis == Pauli.PauliZ:
        targ.rz(effective_theta)

class QrackAceBackend(QrackGateAlu):
    """A back end for elided quantum error correction

    This back end uses elided repetition code on a nearest-neighbor topology (but fully-connected
    within "patches") to emulate a utility-scale superconducting chip quantum computer in very little memory.

    The backend was originally designed assuming an (orbifolded) 2D qubit grid like 2019 Sycamore.
    However, it quickly became apparent that users can basically design their own connectivity topologies,
    without breaking the concept. (Not all will work equally well.)

    Consider distributing the different "patches" to different GPUs with self.sim[sim_id].set_device(gpu_id)!
    (If you have 3+ patches, maybe your discrete GPU can do multiple patches in the time it takes an Intel HD
    to do one patch worth of work!)

    Raw state-vector qubits can be directly manipulated through "sim" and "qubits" properties (with boundary
    "tie-breaker" local hidden variables qubits in "lhv"). "sim" entries in the "qubits" map expose the full
    QrackSimulator gate API.

    For irregularly shaped "cutout geometries," allocate a super set of the geometric layout with this class,
    and simply do not use unneeded qubits (and strike them from the Qiskit coupling map, for transpilation).
    Qrack will not allocate space for any qubit that never actually becomes involved in any entangling gate.

    For expected XEB across different 2D nearest-neighbor experiments, see the data set, regression model,
    and calculator at https://tinyurl.com/qrackacexeb.

    QrackSimulator's ALU API (add, mul, muln, pown, lda, ...) is available too. A call whose qubits are all
    single-replica (bulk) qubits of one QrackSimulator patch runs natively there, through Qrack's C++ ALU;
    otherwise it is decomposed into this back end's gates (see pyqrack.qrack_gate_alu), and so carries the
    usual approximations of any cross-patch coupling.

    Attributes:
        sim(QrackSimulator): Array of simulators corresponding to "patches" between boundary rows.
        long_range_columns(int): How many ideal rows between QEC boundary rows?
        is_transpose(bool): Rows are long if False, columns are long if True
    """

    def __init__(
        self,
        qubit_count=1,
        long_range_columns=4,
        long_range_rows=4,
        is_transpose=False,
        is_schmidt_decompose_multi=False,
        is_stabilizer_hybrid=False,
        is_binary_decision_tree=False,
        is_gpu=True,
        is_host_pointer=(True if os.environ.get("PYQRACK_HOST_POINTER_DEFAULT_ON") else False),
        is_near_clifford_tableau_writer=False,
        noise=0,
        is_torus=True,
        is_1d_chain=False,
        is_error_detection=True,
        is_boundary_repetition_code=True,
        use_crossbars=True,
        shadow_condition_depth=3,
        is_transversal_coupler=True,
        to_clone=None,
    ):
        if to_clone:
            qubit_count = to_clone.num_qubits()
            long_range_columns = to_clone.long_range_columns
            long_range_rows = to_clone.long_range_rows
            is_transpose = to_clone.is_transpose
            is_torus = to_clone.is_torus
            is_1d_chain = to_clone.is_1d_chain
            is_error_detection = to_clone.is_error_detection
            is_boundary_repetition_code = to_clone.is_boundary_repetition_code
            use_crossbars = to_clone.use_crossbars
            shadow_condition_depth = to_clone.shadow_condition_depth
            is_transversal_coupler = to_clone.is_transversal_coupler
        if qubit_count < 0:
            qubit_count = 0
        if long_range_columns < 0:
            long_range_columns = 0

        self.is_1d_chain = is_1d_chain
        self._factor_width(qubit_count, is_transpose)
        self.long_range_columns = long_range_columns
        self.long_range_rows = long_range_rows
        self.is_transpose = is_transpose
        self.is_torus = is_torus
        self.is_error_detection = is_error_detection
        # Opt-in revival of the shared boundary "crossbar" QrackSimulator
        # (see the note just below, at the qubit-allocation loop) that was
        # previously removed outright for not scaling with patch count.
        # Off by default -- same topology/behavior as before this option
        # existed. On, it gives every boundary qubit one extra REAL replica
        # in a single simulator shared by every boundary site in the whole
        # grid, which is itself an un-scalable idea (that one simulator's
        # qubit count grows with total boundary-qubit count, not with
        # patch count) -- but for a small number of patches (e.g. 3-4,
        # fitting on one GPU) it was measured to add real, genuine
        # connectivity value on top of the classical LHV proxy, so it's
        # kept available for exactly that regime rather than discarded.
        self.use_crossbars = use_crossbars
        # Conditional shadow coupling (see _pauli_shadow): how many "witness"
        # qubits a cross-simulator shadow gate may condition its control on.
        # Default 3, the depth Rudolph & Holmes found best for accuracy per
        # cost; 0 restores the original marginal-threshold shadow exactly.
        self.shadow_condition_depth = max(0, int(shadow_condition_depth))
        self._replica_owner = None
        self.is_boundary_repetition_code = is_boundary_repetition_code
        # Bulk-to-seam couplers prepare the far-side seam replicas directly
        # from the control's state (see _relay_control), with no shadow gate.
        # Needs the per-simulator ancilla that is_error_detection allocates.
        self.is_transversal_coupler = is_transversal_coupler

        if Qrack.fppow < 5:
            self._epsilon = 2**-11
            self._ps_epsilon = 2**-6
        elif Qrack.fppow > 5:
            self._epsilon = 2**-54
            self._ps_epsilon = 2**-27
        else:
            self._epsilon = 2**-24
            self._ps_epsilon = 2**-12

        # Boundary, on a single qubit's one_minus_r (see _get_bloch_angles),
        # between "more separable" (rotation toward consensus is real,
        # useful reconciliation) and "more entangled" (rotation only
        # scrambles a real correlation with another logical qubit's
        # replica -- see correct). Default is the point where a single
        # qubit's linear entropy is half its maximum.
        self._rot_epsilon = (1.0 - 1.0 / math.sqrt(2)) / 2

        self._coupling_map = None

        # If there's only one or zero "False" columns or rows,
        # the entire simulator is connected, anyway.
        len_col_seq = long_range_columns + 1
        col_patch_count = (self._row_length + len_col_seq - 1) // len_col_seq
        if (self._row_length < 3) or ((long_range_columns + 1) >= self._row_length):
            self._is_col_long_range = [True] * self._row_length
        else:
            col_seq = [True] * long_range_columns + [False]
            self._is_col_long_range = (col_seq * col_patch_count)[: self._row_length]
            # This forced False at the last column is SPECIFICALLY what
            # makes the grid's true right edge a boundary at all, which is
            # what lets the "+1 % sim_count" neighbor-patch step below wrap
            # back to the first column-patch of the row -- i.e. this is the
            # torus connection itself. Making it conditional on is_torus,
            # rather than surgically suppressing the wrap step further
            # down (which was tried and reverted -- it produced replica
            # counts, e.g. 2, that the rest of the class was never built
            # to handle, via _get_qb_lhv_indices/correct, which assume
            # counts of 1, 3, or 5 only), means every code path that fires
            # for is_torus=False is one that already exists and is already
            # tested for is_torus=True; only WHICH positions take which
            # path changes, never how a given position is processed.
            if self.is_torus and (long_range_columns < self._row_length):
                self._is_col_long_range[-1] = False
        len_row_seq = long_range_rows + 1
        row_patch_count = (self._col_length + len_row_seq - 1) // len_row_seq
        if (self._col_length < 3) or ((long_range_rows + 1) >= self._col_length):
            self._is_row_long_range = [True] * self._col_length
        else:
            row_seq = [True] * long_range_rows + [False]
            self._is_row_long_range = (row_seq * row_patch_count)[: self._col_length]
            # Same reasoning as the column case above, for the true bottom
            # row of the grid.
            if self.is_torus and (long_range_rows < self._col_length):
                self._is_row_long_range[-1] = False
        # Patch assignment by coordinates. A boundary row (column) is the
        # LAST row (column) of its patch and is replicated into the next
        # patch along that axis. So a qubit's patch row is the number of
        # boundary rows strictly before its row, and likewise for columns;
        # its home simulator is (patch row) * col_patch_count + (patch
        # column).
        #
        # This replaces a single running counter that advanced at each
        # column boundary and never reset at the end of a grid row. With it,
        # patch membership did not follow the grid: with one column-patch
        # every row landed in simulator 0 (e.g. the "vertical 2-patch
        # straddle", 3x3 with long_range_rows=1, held all 9 qubits in
        # simulator 0); with two column-patches, consecutive grid rows
        # alternated between simulator pairs (0/1, 2/3) instead of forming
        # row-blocks; without the torus, rows were scrambled (0 0 1 / 1 1 0).
        # A row-boundary qubit was also replicated into the next simulator
        # by index (the COLUMN neighbor) rather than the patch below it.
        #
        # Without the torus, a boundary at the very last row (column) has no
        # patch after it to join (the old counter wrapped it to the first
        # patch anyway, i.e. an unrequested torus edge): it is bulk.
        if not self.is_torus:
            if self._is_col_long_range and (not self._is_col_long_range[-1]):
                self._is_col_long_range[-1] = True
            if self._is_row_long_range and (not self._is_row_long_range[-1]):
                self._is_row_long_range[-1] = True

        def patch_index(long_range):
            idx, n = [], 0
            for lr in long_range:
                idx.append(n)
                if not lr:
                    n += 1
            # With the torus, the last entry is a boundary that closes the
            # final patch (wrapping to patch 0); otherwise the final patch
            # has no closing boundary.
            count = n if (long_range and not long_range[-1]) else n + 1
            return idx, max(1, count)

        col_patch, col_patch_count = patch_index(self._is_col_long_range)
        row_patch, row_patch_count = patch_index(self._is_row_long_range)
        sim_count = col_patch_count * row_patch_count

        # The shared boundary "crossbar" QrackSimulator, self.use_crossbars
        # (see the constructor): every boundary site (row- and/or column-
        # boundary alike) gets one extra real replica in a single
        # simulator shared by ALL boundary qubits, trusting that
        # simulator's own greedy elision (set_sdrp) to automatically
        # factor apart whatever boundary sites turn out to be separable,
        # rather than hand-coding "crossbar intersection" logic. Measured
        # to add real connectivity value, but the single shared simulator
        # grows with total boundary-qubit count rather than patch count,
        # so it doesn't scale -- off by default, and worth turning on only
        # for a handful of patches. Every boundary qubit ALSO still gets
        # its classical LHVQubit proxy (self.lhv, below) regardless, same
        # as when this option is off: with the crossbar on, the proxy
        # drops to being only the last-resort tie-breaker correct() falls
        # back to when even the crossbar replica is itself ambiguous; with
        # it off, the proxy is promoted to cover the crossbar's old
        # tie-breaking role directly.
        boundary_sim_id = sim_count
        boundary_count = 0

        self.qubits = []
        self.lhv = {}
        sim_counts = [0] * sim_count

        def alloc(sid):
            sim_counts[sid] += 1
            return (sid, sim_counts[sid] - 1)

        tot_qubits = 0
        for ri, r in enumerate(self._is_row_long_range):
            for ci, c in enumerate(self._is_col_long_range):
                rp, cp = row_patch[ri], col_patch[ci]
                rp_next = (rp + 1) % row_patch_count
                cp_next = (cp + 1) % col_patch_count
                home = rp * col_patch_count + cp
                col_nbr = rp * col_patch_count + cp_next
                row_nbr = rp_next * col_patch_count + cp
                diag = rp_next * col_patch_count + cp_next

                # Replica order is unchanged: [home, first neighbor,
                # (crossbar), and for a corner: row neighbor, diagonal].
                qubit = [alloc(home)]

                if (not c) or (not r):
                    qubit.append(alloc(col_nbr if not c else row_nbr))

                    if self.use_crossbars:
                        qubit.append((boundary_sim_id, boundary_count))
                        boundary_count += 1

                    if (not to_clone) or (tot_qubits in to_clone.lhv):
                        self.lhv[tot_qubits] = LHVQubit(
                            to_clone=(to_clone.lhv[tot_qubits] if to_clone else None)
                        )

                if (not c) and (not r):
                    qubit.append(alloc(row_nbr))
                    qubit.append(alloc(diag))

                self.qubits.append(
                    list(to_clone.qubits[tot_qubits]) if to_clone else qubit
                )
                tot_qubits += 1

        # The crossbar's size is fixed by how many boundary sites exist.
        # When there are none at all (e.g. a grid small enough, relative
        # to long_range_rows/columns, to be fully connected with no QEC
        # boundary), we must NOT allocate a 0-qubit QrackSimulator for it
        # -- sim_count/sim_counts simply stay exactly as they were,
        # exactly mirroring how every other per-simulator allocation below
        # already guards for "nothing to allocate."
        has_boundary = self.use_crossbars and (boundary_count > 0)
        self._crossbar_sim = boundary_sim_id if has_boundary else None
        if has_boundary:
            sim_counts.append(boundary_count)
            sim_count += 1

        # Error-detection gadget (IBM-style detect-and-post-select, not
        # correction): one shared ancilla per simulator -- one per patch,
        # "a single ancilla per patch, overall" -- reused across every real
        # (same-simulator) coupling
        # gate that touches it, never allocated per-gate or per-qubit.
        # See _apply_coupling for the actual gadget; this block only does
        # the qubit-index bookkeeping, in the same style as every other
        # per-simulator allocation above.
        detect_ancilla = []
        if self.is_error_detection:
            for i in range(len(sim_counts)):
                detect_ancilla.append(sim_counts[i])
                sim_counts[i] += 1

        # Logical-qubit wrapper around each patch's detection ancilla,
        # so it's addressable via the ORDINARY cx()/_cpauli() machinery
        # (self.cx(lq1, anc)), not just raw (sim, idx) tuples. Appended
        # PAST the user-facing qubit range (num_qubits() is computed
        # independently from the grid dimensions, not from len(
        # self.qubits), so these extra entries are never visible or
        # reachable through the normal API) -- a simple, single-replica
        # (bulk-style) logical qubit per simulator, one entry in
        # self.qubits pointing at the same physical qubit _detect_
        # ancilla already allocated there. See _apply_coupling for why
        # this needs to be a genuine logical qubit and not just a raw
        # physical capture: capturing lq1's LOGICAL value via a real,
        # nested cx(lq1, anc) call goes through the full correct()/
        # shadow-coupling machinery robustly, the same way any other
        # logical qubit's value would be determined -- watching one
        # specific physical replica directly (an earlier version of
        # this) isn't a valid invariant, since correct() can
        # legitimately need to change any single replica's own value.
        self.detect_ancilla_lq = []
        if self.is_error_detection:
            for sim_id, phys_idx in enumerate(detect_ancilla):
                lq_idx = len(self.qubits)
                self.qubits.append([(sim_id, phys_idx)])
                self.detect_ancilla_lq.append(lq_idx)
        # Boundary repetition code (zero-ancilla, "authority" decoder).
        #
        # A boundary qubit's replicas ARE already a repetition code: 2-5
        # copies of one logical qubit, one per simulator. Single-qubit gates
        # act on every copy exactly, so the only place the copies can
        # diverge is a coupling with a qubit on some other simulator. In
        # that coupling, exactly the replica(s) sharing a simulator with the
        # partner receive the REAL gate (and any real entanglement it
        # creates); every other copy receives only the classical shadow.
        # So the decoder has side information a hardware repetition code
        # doesn't: it knows WHICH copy is fresh. That is the lesson of the
        # Shor-9 layout experiments (ace_shor_9_one_side.py): a code works
        # on ACE when the state lives in the one simulator that shares the
        # couplings, and the far-side copies are what needs reconciling.
        #
        # With this option on, every multi-replica coupling records which
        # replica slot(s) of each boundary participant were real-gated
        # ("authority"). correct() then treats the authority copy as the
        # decoder's ground truth -- flipping stale copies to match it when
        # it is decisive, rotating them toward its Bloch direction when it
        # is still separable, and never touching the authority copy itself
        # -- instead of the fixed home-slot-first cascade (which is right
        # only when the partner happened to share the home simulator).
        # prob() reads the authority copy's own marginal. No qubits are
        # allocated: qubit overhead is zero. The authority record clears
        # whenever every replica is fresh again (a fully matched coupling,
        # or a measurement).
        self._authority = (
            {k: set(v) for k, v in to_clone._authority.items()} if to_clone else {}
        )
        # Kept (always empty) for compatibility with code that inspected the
        # old per-patch scratch ancillae of the previous on-demand design.
        self.rep_code_ancilla_lq = []

        # capture calls (see _apply_coupling): those calls go through
        # the ordinary _cpauli -> _apply_coupling path themselves, which
        # would otherwise try to wrap ITSELF in another capture,
        # recursing without end.
        self._in_gadget_capture = False

        if "QRACK_QUNIT_SEPARABILITY_THRESHOLD" in os.environ:
            self._sdrp = min(1, float(os.environ["QRACK_QUNIT_SEPARABILITY_THRESHOLD"]))
        else:
            # "Golden value"
            self._sdrp = 0.0

        sim_kwargs = dict(
            is_schmidt_decompose_multi=is_schmidt_decompose_multi,
            is_stabilizer_hybrid=is_stabilizer_hybrid,
            is_binary_decision_tree=is_binary_decision_tree,
            is_gpu=is_gpu,
            is_host_pointer=is_host_pointer,
            is_near_clifford_tableau_writer=is_near_clifford_tableau_writer,
            noise=noise,
        )
        self.sim = []
        for i in range(sim_count):
            self.sim.append(
                to_clone.sim[i].clone()
                if to_clone
                else self._new_patch_sim(sim_counts[i], sim_kwargs)
            )

    def _new_patch_sim(self, qubit_count, sim_kwargs):
        # Factory for one patch's "just-in-time state machine." Nothing
        # else in this class depends on the patch being a QrackSimulator:
        # any object exposing the same gate/prob/m/force_m/clone interface
        # can be substituted by overriding this (see QrackAceMPSBackend).
        return QrackSimulator(qubit_count, **sim_kwargs)

    def clone(self):
        # type(self), not QrackAceBackend, so subclasses survive cloning
        # (measure_shots() and run_qiskit_circuit() clone constantly).
        return type(self)(to_clone=self)

    def set_sdrp(self, sdrp):
        sdrp = min(1, sdrp)
        self._sdrp = sdrp
        for sim in self.sim:
            sim.set_sdrp(sdrp)

    def measure_shots_consensus(self, q, s, n_instances=3, threshold=0.1):
        # Consensus measurement across n_instances independent clones.
        #
        # For each shot, run n_instances clones of the current state and
        # compare their marginal probabilities on every logical qubit via
        # prob(). For each qubit, take the majority vote over all instances:
        # if the average marginal >= 0.5, force_m to |1>; else to |0>.
        #
        # This resolves the parity ambiguity that causes XEB flip-flopping:
        # a bit-flip on a boundary qubit appears as disagreement between
        # instances (one sees p~0.9, another sees p~0.1). The majority vote
        # across n_instances corrects isolated odd-parity errors without
        # requiring a second full circuit run — just cheap prob() queries.
        #
        # threshold: minimum spread in marginals to trigger consensus
        # correction (below threshold, instances agree and no correction needed).
        n_qubits = self.num_qubits()
        samples = []
        for _ in range(s):
            # Run n_instances clones, collect marginals for every qubit
            clones = [self.clone() for _ in range(n_instances)]
            marginals = [
                [c.prob(lq) for lq in range(n_qubits)]
                for c in clones
            ]
            # Majority vote: average marginal across instances per qubit
            avg_marginals = [
                sum(marginals[i][lq] for i in range(n_instances)) / n_instances
                for lq in range(n_qubits)
            ]
            # Force all qubits in first clone to majority-vote outcome
            primary = clones[0]
            for lq in range(n_qubits):
                result = avg_marginals[lq] >= 0.5
                primary.force_m(lq, result)
            # Read out requested qubits
            _sample = primary.m_all()
            sample = 0
            for i in range(len(q)):
                if (_sample >> q[i]) & 1:
                    sample |= 1 << i
            samples.append(sample)
        return samples

    def num_qubits(self):
        return self._row_length * self._col_length

    def get_row_length(self):
        return self._row_length

    def get_column_length(self):
        return self._col_length

    def _factor_width(self, width, is_transpose=False):
        if self.is_1d_chain:
            self._col_length, self._row_length = 1, width
        else:
            col_len = math.floor(math.sqrt(width))
            while ((width // col_len) * col_len) != width:
                col_len -= 1
            row_len = width // col_len

            self._col_length, self._row_length = (
                (row_len, col_len) if is_transpose else (col_len, row_len)
            )

    def _ct_pair_prob(self, q1, q2):
        p1 = self.sim[q1[0]].prob(q1[1]) if isinstance(q1, tuple) else q1.prob()
        p2 = self.sim[q2[0]].prob(q2[1]) if isinstance(q2, tuple) else q2.prob()

        # When p1 and p2 are within floating-point noise of each other
        # (self._epsilon), they carry no real information about which
        # qubit is "more likely 1" -- e.g. a fresh target right after
        # _cx_shadow's H() always reads ~0.5, indistinguishably from a
        # genuinely-mixed control. Resolving every such near-tie to a
        # FIXED qubit's probability (as a plain "<" or "<=" comparison
        # would) reintroduces a systematic bias -- it just moves the bias
        # from "favors q1" to "always favors q2" instead of removing it.
        # The aggregate statistics this shadow is meant to approximate are
        # only reproduced, across many circuit instances, if a genuine
        # tie is broken at random rather than by a fixed rule.
        #
        # IMPORTANT (phase-kickback fix): this randomization applies ONLY
        # to which PROBABILITY VALUE is used for the threshold decision.
        # It must NEVER change which qubit physically receives the
        # resulting Z gate -- that must always be q2 (the actual shadow
        # target), never q1 (the control). The previous version returned
        # (prob, q1_or_q2) and let the caller apply Z to whichever qubit
        # won the coin flip, which meant the CONTROL itself received an
        # unintended Z gate on the near-tie branch roughly half the time
        # (confirmed empirically: ~50% of ties resolved to the control).
        # Since the control typically shares a simulator with other
        # qubits that are supposed to be exactly, coherently entangled
        # with it (e.g. the "home patch" replica of the target), an
        # unintended Z landing on the control corrupts that coherent
        # subsystem directly -- this was the root cause of BSEQ/CHSH
        # correlations collapsing toward zero whenever both qubits in an
        # entangled pair received nonzero measurement-basis rotations.
        if abs(p1 - p2) <= self._epsilon:
            return p1 if random.random() < 0.5 else p2

        return max(p1, p2)

    def _cz_shadow(self, q1, q2):
        p1 = self.sim[q1[0]].prob(q1[1]) if isinstance(q1, tuple) else q1.prob()
        p2 = self.sim[q2[0]].prob(q2[1]) if isinstance(q2, tuple) else q2.prob()
        target = q2

        # 0/1-BALANCE FIX: a near-tie (both readings within epsilon of each
        # other -- the ORDINARY case for a maximally-mixed control paired
        # with a freshly-H'd target, both landing at EXACTLY 0.5) carries
        # no informative signal about which basis state to commit to. The
        # previous logic computed a "prob_max" from this near-tie and
        # compared it against a ">= 0.5 - epsilon" threshold -- but
        # prob_max, drawn from two values both AT 0.5, ALWAYS satisfies
        # that threshold, so the Z gate fired deterministically, every
        # single time, regardless of the random draw upstream. Confirmed
        # empirically: 20/20 trials landed the shadow replica at exactly
        # prob=1.0, never 0.5 or anything reflecting genuine 50/50
        # uncertainty. A real CX from a mixed control onto a fresh target
        # leaves the target's own marginal at a genuine 0.5, not a
        # deterministic bias toward |1>.
        #
        # Fix: when the two readings are genuinely tied, the DECISION of
        # whether to apply Z must itself be the random draw (not merely
        # which value gets compared against the threshold, which never
        # changed the deterministic outcome). When the readings are
        # NOT tied, the existing decisive-threshold logic is unambiguous
        # and unchanged.
        if (abs(p1 - 0.5) <= self._epsilon) and (abs(p2 - 0.5) <= self._epsilon):
            apply = random.random() < 0.5
            target = q1 if (random.random() < 0.5) else q2
        else:
            # Symmetric-in-control-vs-target CZ shadow, by design: pick
            # whichever of p1/p2 is more DECISIVE (further from 0.5, i.e.
            # more polarized), and use THAT reading's own lean to decide.
            # Picking by max(p1,p2) instead (numerically larger) is a
            # different, wrong criterion: it silently prefers an
            # uninformative reading near 0.5 over a maximally-decisive one
            # near 0, whenever the decisive one leans toward 0 -- e.g. a
            # control definitively |0> paired with a freshly-H'd target
            # sitting at p=0.5, where the old logic fired regardless of
            # the control's actual value.
            d1 = abs(p1 - 0.5)
            d2 = abs(p2 - 0.5)
            if d1 >= d2:
                decisive = p1
            else:
                decisive = p2
                target = q1
            apply = decisive >= (0.5 - self._epsilon)

        if apply:
            if isinstance(target, tuple):
                self.sim[target[0]].z(target[1])
            else:
                target.z()

    def _qec_x(self, c):
        if isinstance(c, tuple):
            self.sim[c[0]].x(c[1])
        else:
            c.x()

    def _qec_h(self, t):
        if isinstance(t, tuple):
            self.sim[t[0]].h(t[1])
        else:
            t.h()

    def _qec_s(self, t):
        if isinstance(t, tuple):
            self.sim[t[0]].s(t[1])
        else:
            t.s()

    def _qec_adjs(self, t):
        if isinstance(t, tuple):
            self.sim[t[0]].adjs(t[1])
        else:
            t.adjs()

    def _anti_shadow_wrap(self, c, t, middle_fn):
        self._qec_x(c)
        middle_fn(c, t)
        self._qec_x(c)

    def _anti_cz_shadow(self, c, t):
        self._anti_shadow_wrap(c, t, self._cz_shadow)

    def _shadow_decide(self, p):
        # Marginal-threshold decision, with a genuine tie broken at random.
        if abs(p - 0.5) <= self._epsilon:
            return random.random() < 0.5
        return p > 0.5

    def _owner_of(self, replica):
        # Logical (user-facing) qubit that owns a physical (sim_id, idx)
        # replica. Cached; swap() invalidates the cache when it relabels.
        if self._replica_owner is None:
            self._replica_owner = {}
            for lq in range(self.num_qubits()):
                for b in self.qubits[lq]:
                    self._replica_owner[b] = lq
        return self._replica_owner.get(replica)

    def _shadow_witnesses(self, c, t):
        # Witnesses for conditioning a shadow gate from control replica c (in
        # simulator S1) onto target replica t (in simulator S2): logical
        # qubits, other than the control's and target's own, that have a real
        # replica in BOTH S1 and S2. In S1 a witness's correlation with the
        # control is held exactly; in S2 its replica can carry that
        # correlation over to the target coherently. Nearest witnesses on the
        # grid (to the control) first, up to shadow_condition_depth -- the
        # same "nearest few qubits" rule as the conditional closure of
        # Rudolph & Holmes (see _pauli_shadow).
        lq_c = self._owner_of(c)
        lq_t = self._owner_of(t)
        if lq_c is None:
            return []
        s1, s2 = c[0], t[0]
        rc, cc = lq_c // self._row_length, lq_c % self._row_length
        found = []
        for lq in range(self.num_qubits()):
            if lq in (lq_c, lq_t):
                continue
            hq = self.qubits[lq]
            if len(hq) < 2:
                continue
            i1 = next((i for i, b in enumerate(hq) if b[0] == s1), None)
            i2 = next((i for i, b in enumerate(hq) if b[0] == s2), None)
            if (i1 is None) or (i2 is None):
                continue
            # Both copies must be current: a stale copy (one the authority
            # record excludes) would carry a wrong correlation across.
            fresh = self._authority.get(lq)
            if fresh and ((i1 not in fresh) or (i2 not in fresh)):
                continue
            r1, r2 = hq[i1], hq[i2]
            r, col = lq // self._row_length, lq % self._row_length
            dist = abs(r - rc) + abs(col - cc)
            found.append((dist, lq, r1[1], r2[1]))
        found.sort()
        return [(i1, i2) for _, _, i1, i2 in found[: self.shadow_condition_depth]]

    def _pauli_shadow(self, c, t, pauli):
        # Classical shadow of a controlled-X/Y from control replica c onto a
        # target replica t that shares no simulator with c.
        #
        # Original rule (shadow_condition_depth == 0, and the fallback for
        # LHV operands or when no witness exists): apply the Pauli to t iff
        # the control's MARGINAL P(1) > 1/2.
        #
        # Conditional rule (shadow_condition_depth > 0), adapted from the
        # "conditional closure" of Patchwork Propagation: M. S. Rudolph and
        # Z. Holmes, "Exploiting system geometry and spatial Markovianity to
        # simulate quantum circuits," arXiv:2612.06180
        # (https://github.com/MSRudolph/PatchworkPropagation.jl, MIT License).
        # There, a quantity outside the patches is estimated by its
        # conditional expectation given a few nearby qubits, read from the
        # patch that holds them, falling back to the unconditional value
        # where the conditioning outcome has (nearly) no weight. Here, the
        # control's conditional probability P(c=1 | W=w) is read EXACTLY from
        # the control's own simulator S1, for every outcome w of up to
        # shadow_condition_depth witness qubits W that also have replicas in
        # the target's simulator S2. The yes/no shadow decision is then made
        # separately per witness outcome and applied in S2 as a witness-
        # controlled Pauli on t. So, if the control is correlated with its
        # neighbours, the target's shadow inherits that correlation
        # coherently, instead of a single decision from the bare marginal
        # (which reads 1/2, and coin-flips, for e.g. a control in a Bell pair
        # with a witness). With no correlation, every per-outcome decision
        # equals the marginal decision, and this reduces to the original
        # rule. (ACE's decision stays a hard decision per branch; no code is
        # copied from PatchworkPropagation.jl, only the idea.)
        if isinstance(t, tuple):
            sim_t = self.sim[t[0]]
            gate = sim_t.x if pauli == Pauli.PauliX else sim_t.y
        else:
            gate = t.x if pauli == Pauli.PauliX else t.y

        if not isinstance(c, tuple):
            if self._shadow_decide(c.prob()):
                gate() if not isinstance(t, tuple) else gate(t[1])
            return

        sim_c = self.sim[c[0]]
        p = sim_c.prob(c[1])

        witnesses = []
        if (self.shadow_condition_depth > 0) and isinstance(t, tuple) and (c[0] != t[0]):
            witnesses = self._shadow_witnesses(c, t)

        if not witnesses:
            if self._shadow_decide(p):
                gate(t[1]) if isinstance(t, tuple) else gate()
            return

        w1 = [w[0] for w in witnesses]
        w2 = [w[1] for w in witnesses]
        k = len(witnesses)
        # Conditionals by sequential post-selection on clones, using only
        # single-qubit prob()/force_m(): this keeps QUnit's separable shards
        # apart, where a joint prob_perm() over them merges them into one ket
        # (measured ~4000x slower per seam gate on a 30-qubit grid).
        decisions = []
        for w in range(1 << k):
            p_w = 1.0
            sc = sim_c.clone()
            for j in range(k):
                bit = bool((w >> j) & 1)
                pj = sc.prob(w1[j])
                pj = pj if bit else 1.0 - pj
                p_w *= pj
                if p_w <= self._ps_epsilon:
                    break
                sc.force_m(w1[j], bit)
            if p_w > self._ps_epsilon:
                p_cond = min(1.0, max(0.0, sc.prob(c[1])))
            else:
                # (Nearly) unreachable witness outcome: unconditional value.
                p_cond = p
            del sc
            decisions.append(self._shadow_decide(p_cond))

        if all(decisions):
            gate(t[1])
            return
        if not any(decisions):
            return

        m = [0, 1, 1, 0] if pauli == Pauli.PauliX else [0, -1j, 1j, 0]
        for w, d in enumerate(decisions):
            if d:
                sim_t.ucmtrx(w2, m, t[1], w)

    def _cx_shadow(self, c, t):
        self._pauli_shadow(c, t, Pauli.PauliX)

    def _anti_cx_shadow(self, c, t):
        self._anti_shadow_wrap(c, t, self._cx_shadow)

    def _cy_shadow(self, c, t):
        self._pauli_shadow(c, t, Pauli.PauliY)

    def _anti_cy_shadow(self, c, t):
        self._anti_shadow_wrap(c, t, self._cy_shadow)

    def _ccx_shadow(self, c1, c2, t, lc1, lc2, lt):
        # CCNOT decomposition
        self.h(lt)
        self._cx_shadow(c2, t)
        self.adjt(lt)
        self._cx_shadow(c1, t)
        self.t(lt)
        self._cx_shadow(c2, t)
        self.adjt(lt)
        self._cx_shadow(c1, t)
        self.t(lt)
        self.h(lt)
        self.t(lc2)
        self._cx_shadow(c1, c2)
        self.t(lc1)
        self.adjt(lc2)
        self._cx_shadow(c1, c2)

    def _unpack(self, lq):
        return self.qubits[lq]

    @staticmethod
    def _get_qb_lhv_indices(hq):
        # Every entry of hq is an ordinary (sim_id, idx) tuple into a real
        # physical replica: 1 for a bulk qubit; with use_crossbars=False
        # (default), 2 for an edge-boundary qubit (home + adjacent-patch)
        # or 4 for a corner-boundary qubit (home + adjacent-patch + 2
        # diagonal-patch); with use_crossbars=True, 3 (home + adjacent-
        # patch + shared crossbar) or 5 (home + adjacent-patch + shared
        # crossbar + 2 diagonal-patch). None of them are virtual/LHV-
        # backed slots -- the classical LHVQubit proxy (self.lhv) is
        # tracked entirely separately from hq, not as one of its indices
        # -- so qb is simply every index, in order, regardless of which
        # of those counts applies. We keep this helper's name and
        # signature for minimal call-site churn; "lhv" is always -1 (no
        # index needs special-casing).
        qb = list(range(len(hq)))
        lhv = -1

        return qb, lhv

    def _get_bloch_angles(self, hq):
        sim = self.sim[hq[0]].clone()
        q = hq[1]

        # Z axis
        z = 1 - 2 * sim.prob(q)

        # X axis
        sim.h(q)
        x = 1 - 2 * sim.prob(q)
        sim.h(q)

        # Y axis
        sim.adjs(q)
        sim.h(q)
        y = 1 - 2 * sim.prob(q)
        sim.h(q)
        sim.s(q)

        inclination = math.atan2(math.sqrt(x**2 + y**2), z)
        azimuth = math.atan2(y, x)

        # Separability measure, per QUnit::TrySeparate: a genuinely
        # separable (pure, unentangled) single qubit has Bloch vector
        # length exactly 1 ("on-shell" -- on the surface of the Bloch
        # sphere); a qubit reduced from a larger entangled state has
        # length < 1 ("off-shell interior"). one_minus_r = 1 - |r| is
        # near 0 for a genuinely separable qubit, and grows toward 1 the
        # more entangled (mixed, as seen by this one qubit's reduced
        # density matrix) it actually is.
        one_minus_r = 1.0 - math.sqrt(x**2 + y**2 + z**2)

        return azimuth, inclination, one_minus_r

    def _rotate_to_bloch(self, hq, delta_azimuth, delta_inclination):
        sim = self.sim[hq[0]]
        q = hq[1]

        # Apply rotation as "Azimuth, Inclination" (AI)
        cosA = math.cos(delta_azimuth)
        sinA = math.sin(delta_azimuth)
        cosI = math.cos(delta_inclination / 2)
        sinI = math.sin(delta_inclination / 2)

        m00 = complex(cosI, 0)
        m01 = complex(-cosA, sinA) * sinI
        m10 = complex(cosA, sinA) * sinI
        m11 = complex(cosI, 0)

        sim.mtrx([m00, m01, m10, m11], q)

    def _get_lhv_bloch_angles(sim):
        z = sim.bloch[2]
        x = sim.bloch[0]
        y = sim.bloch[1]
        inclination = math.atan2(math.sqrt(x**2 + y**2), z)
        azimuth = math.atan2(y, x)
        return azimuth, inclination

    def _rotate_lhv_to_bloch(sim, delta_azimuth, delta_inclination):
        cosA = math.cos(delta_azimuth)
        sinA = math.sin(delta_azimuth)
        cosI = math.cos(delta_inclination / 2)
        sinI = math.sin(delta_inclination / 2)

        m00 = complex(cosI, 0)
        m01 = complex(-cosA, sinA) * sinI
        m10 = complex(cosA, sinA) * sinI
        m11 = complex(cosI, 0)

        sim.mtrx([m00, m01, m10, m11])

    def correct(self, lq, phase=False, skip_rotation=False):
        hq = self._unpack(lq)

        if len(hq) == 1:
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        if phase:
            for q in qb:
                b = hq[q]
                self.sim[b[0]].h(b[1])
            if lq in self.lhv:
                self.lhv[lq].h()

        fresh = self._authority.get(lq) if self.is_boundary_repetition_code else None
        if fresh:
            self._correct_by_authority(lq, hq, fresh, skip_rotation)
        elif len(hq) == 4:
            # Corner-boundary qubit: 4 real replicas remain (home,
            # adjacent-patch, and the 2 diagonal-patch shadows) now that
            # the crossbar replica that used to sit at old-index-2 is
            # gone. These are exactly the old "end-cap" set
            # [p0, p1, p3, p4] from before removal -- vote via their own
            # RMS pool first, and consult the LHV proxy only as the
            # last-resort tie-breaker on a genuine 2-2 split (the role the
            # crossbar replica used to fill).
            p0 = self.sim[hq[0][0]].prob(hq[0][1])
            p1 = self.sim[hq[1][0]].prob(hq[1][1])
            p2 = self.sim[hq[2][0]].prob(hq[2][1])
            p3 = self.sim[hq[3][0]].prob(hq[3][1])
            lhv = self.lhv.get(lq)

            end_caps = [p0, p1, p2, p3]
            # Classify each end-cap as decisively high / decisively low /
            # undecided (within epsilon of 0.5), rather than a bare >=0.5
            # check -- a replica reading EXACTLY 0.5  was previously always
            # counted as "high" via this boundary convention alone.
            high_count = sum(1 for x in end_caps if x > (0.5 + self._epsilon))
            low_count = sum(1 for x in end_caps if x < (0.5 - self._epsilon))
            undecided_count = len(end_caps) - high_count - low_count
            # Ambiguous (defer to the LHV tie-breaker) on a genuine 2-2
            # split, OR if any end-cap is undecided -- an undecided value
            # can't safely be counted toward either side.
            end_caps_tied = (high_count == 2 and low_count == 2) or (undecided_count > 0)

            if not end_caps_tied:
                prms = math.sqrt(sum(x**2 for x in end_caps) / 4)
                qrms = math.sqrt(sum((1 - x) ** 2 for x in end_caps) / 4)
                eff_prob = (prms + (1 - qrms)) / 2
                result = (
                    (random.random() < 0.5)
                    if abs(eff_prob - 0.5) <= self._epsilon
                    else (eff_prob >= 0.5)
                )
            elif lhv is not None:
                p_lhv = lhv.prob()
                result = (
                    (random.random() < 0.5)
                    if abs(p_lhv - 0.5) <= self._epsilon
                    else (p_lhv >= 0.5)
                )
            else:
                result = random.random() < 0.5

            p = [p0, p1, p2, p3]
            syndrome = [1 - x for x in p] if result else list(p)
            for q in range(4):
                if syndrome[q] > (0.5 + self._epsilon):
                    self.sim[hq[q][0]].x(hq[q][1])

            if not skip_rotation:
                a, i, w = [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
                a[0], i[0], r0 = self._get_bloch_angles(hq[0])
                a[1], i[1], r1 = self._get_bloch_angles(hq[1])
                a[2], i[2], r2 = self._get_bloch_angles(hq[2])
                a[3], i[3], r3 = self._get_bloch_angles(hq[3])
                w = [1 - r0, 1 - r1, 1 - r2, 1 - r3]

                w_total = sum(w)
                if w_total > self._epsilon:
                    a_target = sum(wx * ax for wx, ax in zip(w, a)) / w_total
                    i_target = sum(wx * ix for wx, ix in zip(w, i)) / w_total
                    # hq[0] is excluded from the rotation itself, by the
                    # same reasoning as the 2-replica case below: it's
                    # allocated identically (unconditionally, first, in
                    # the qubit's home-patch simulator) before any
                    # boundary-extension logic runs, so it's the replica
                    # most likely to carry real, same-simulator coherent
                    # entanglement worth protecting from the decoherence a
                    # physical rotation would cost it. Indices 1-3 are all
                    # boundary-extension slots with no comparable real
                    # entanglement to lose.
                    # Only rotate a replica that is itself reasonably
                    # separable (its own reduced state still has a
                    # meaningfully-defined Bloch direction). A replica
                    # that's picked up genuine entanglement with another
                    # logical qubit's replica (e.g. via a real gate_fn
                    # coupling in _apply_coupling -- not just slot0; any
                    # of slots 1-3 can end up real-coupled depending on
                    # geometry) reads a Bloch vector dominated by
                    # simulator floating-point noise, not real
                    # information. Rotating it "toward consensus" in that
                    # regime doesn't change its own (already ~I/2)
                    # reduced state, but DOES apply an uncontrolled local
                    # unitary to one member of a real entangled pair,
                    # which scrambles the correlation basis the partner
                    # will later be measured against -- marginals stay
                    # near 0.5 (so this doesn't show up as a marginal
                    # bug), but pairwise correlation with the entangled
                    # partner is destroyed. Empirically confirmed via a
                    # boundary-to-boundary Bell-pair test: with
                    # unconditional rotation, Z-correlation between two
                    # coupled boundary qubits was ~0.51 (no better than
                    # uncorrelated) despite marginals reading correctly
                    # at ~0.5; gating this rotation on the replica's own
                    # separability (one_minus_r <= self._rot_epsilon)
                    # restores strong correlation. self._rot_epsilon
                    # defaults to (1 - 1/sqrt(2)) / 2, the point where a
                    # single qubit's linear entropy is half its maximum
                    # (Bloch length 1/sqrt(2)) -- past that point a
                    # replica is "more entangled than separable" and is
                    # left alone; short of it, the rotation still does
                    # real, useful reconciliation work.
                    for x in range(1, 4):
                        if [r0, r1, r2, r3][x] <= self._rot_epsilon:
                            self._rotate_to_bloch(hq[x], a_target - a[x], i_target - i[x])
                # If every replica reads as maximally mixed (w_total ~ 0),
                # there is no well-defined direction to rotate toward at
                # all -- skip the rotation rather than rotate toward an
                # arbitrary/undefined target derived from noise.

        elif len(hq) == 5:
            # Corner-boundary qubit, self.use_crossbars=True: 5 real
            # replicas (home, adjacent-patch, the shared crossbar at
            # slot 2, and the 2 diagonal-patch shadows). Structurally
            # identical to the no-crossbar 4-replica case above -- the 4
            # "end-cap" replicas [p0, p1, p3, p4] vote via their own RMS
            # pool first; a genuine 2-2 split among them defers to the
            # crossbar replica (hq[2], a REAL qubit, not a classical
            # proxy); the classical LHV proxy is consulted only if the
            # crossbar itself also turns out ambiguous.
            p0 = self.sim[hq[0][0]].prob(hq[0][1])
            p1 = self.sim[hq[1][0]].prob(hq[1][1])
            p2 = self.sim[hq[2][0]].prob(hq[2][1])
            p3 = self.sim[hq[3][0]].prob(hq[3][1])
            p4 = self.sim[hq[4][0]].prob(hq[4][1])
            lhv = self.lhv.get(lq)

            end_caps = [p0, p1, p3, p4]
            high_count = sum(1 for x in end_caps if x > (0.5 + self._epsilon))
            low_count = sum(1 for x in end_caps if x < (0.5 - self._epsilon))
            undecided_count = len(end_caps) - high_count - low_count
            end_caps_tied = (high_count == 2 and low_count == 2) or (undecided_count > 0)

            if not end_caps_tied:
                prms = math.sqrt(sum(x**2 for x in end_caps) / 4)
                qrms = math.sqrt(sum((1 - x) ** 2 for x in end_caps) / 4)
                eff_prob = (prms + (1 - qrms)) / 2
                result = (
                    (random.random() < 0.5)
                    if abs(eff_prob - 0.5) <= self._epsilon
                    else (eff_prob >= 0.5)
                )
            elif abs(p2 - 0.5) > self._epsilon:
                result = p2 >= 0.5
            elif lhv is not None:
                p_lhv = lhv.prob()
                result = (
                    (random.random() < 0.5)
                    if abs(p_lhv - 0.5) <= self._epsilon
                    else (p_lhv >= 0.5)
                )
            else:
                result = random.random() < 0.5

            p = [p0, p1, p2, p3, p4]
            syndrome = [1 - x for x in p] if result else list(p)
            for q in range(5):
                if syndrome[q] > (0.5 + self._epsilon):
                    self.sim[hq[q][0]].x(hq[q][1])

            if not skip_rotation:
                a, i, rs = [0] * 5, [0] * 5, [0] * 5
                for idx in range(5):
                    a[idx], i[idx], rs[idx] = self._get_bloch_angles(hq[idx])
                w = [1 - r for r in rs]

                w_total = sum(w)
                if w_total > self._epsilon:
                    a_target = sum(wx * ax for wx, ax in zip(w, a)) / w_total
                    i_target = sum(wx * ix for wx, ix in zip(w, i)) / w_total
                    # Same separability gating as the 4-replica case
                    # above (hq[0] excluded outright, hq[1:] only
                    # rotated while still reasonably separable).
                    for x in range(1, 5):
                        if rs[x] <= self._rot_epsilon:
                            self._rotate_to_bloch(hq[x], a_target - a[x], i_target - i[x])

        elif len(hq) == 3:
            # Edge-boundary qubit, self.use_crossbars=True: 3 real
            # replicas (home, adjacent-patch, and the shared crossbar at
            # slot 2). Same conditional tie-breaking cascade as the
            # no-crossbar 2-replica case below, but with the crossbar
            # (hq[2], a REAL qubit) taking over the role the classical
            # LHV proxy plays there: trust slot1 (adjacent-patch) and
            # slot2 (crossbar) together whenever they agree; fall back
            # to slot0 (home) when they disagree and it has a decisive
            # opinion; consult the classical LHV proxy only as an
            # absolute last resort, if even slot0 is ambiguous.
            p0 = self.sim[hq[0][0]].prob(hq[0][1])
            p1 = self.sim[hq[1][0]].prob(hq[1][1])
            p2 = self.sim[hq[2][0]].prob(hq[2][1])
            lhv = self.lhv.get(lq)

            p1_high = p1 > (0.5 + self._epsilon)
            p1_low = p1 < (0.5 - self._epsilon)
            p2_high = p2 > (0.5 + self._epsilon)
            p2_low = p2 < (0.5 - self._epsilon)
            end_caps_agree = (p1_high and p2_high) or (p1_low and p2_low)
            slot0_disagrees_with_end_caps = (
                end_caps_agree
                and (abs(p0 - 0.5) > self._epsilon)
                and ((p0 >= 0.5) != p1_high)
            )
            if slot0_disagrees_with_end_caps:
                # Same reasoning as the no-crossbar 2-replica case below:
                # the pair agreeing is not, by itself, reliable
                # corroboration if slot0 has a real, decisive, opposing
                # opinion -- that contradiction is the signal the pair is
                # stale, not corroborating.
                result = p0 >= 0.5
            elif end_caps_agree:
                prms = math.sqrt((p1**2 + p2**2) / 2)
                qrms = math.sqrt(((1 - p1) ** 2 + (1 - p2) ** 2) / 2)
                eff_prob = (prms + (1 - qrms)) / 2
                result = (
                    (random.random() < 0.5)
                    if abs(eff_prob - 0.5) <= self._epsilon
                    else (eff_prob >= 0.5)
                )
            elif abs(p0 - 0.5) > self._epsilon:
                # Genuine deadlock between slot1/slot2; slot0 (a real,
                # exactly-entangled qubit in this common topology) has a
                # real opinion, so it breaks the tie.
                result = p0 >= 0.5
            elif lhv is not None:
                # slot0 is itself ambiguous, and so is the crossbar pair
                # above it; only now does the classical LHV's continuous,
                # non-collapsing proxy actually decide, as the last
                # resort.
                p_lhv = lhv.prob()
                result = (
                    (random.random() < 0.5)
                    if abs(p_lhv - 0.5) <= self._epsilon
                    else (p_lhv >= 0.5)
                )
            else:
                result = random.random() < 0.5

            p = [p0, p1, p2]
            syndrome = [1 - x for x in p] if result else list(p)
            for q in range(3):
                if syndrome[q] > (0.5 + self._epsilon):
                    self.sim[hq[q][0]].x(hq[q][1])
            # The LHV proxy is never hard-collapsed via x(); it is only
            # ever updated by its own transversal gate evolution and
            # _cpauli_lhv, same as every other branch here.

            if (not skip_rotation) and (not end_caps_agree):
                a, i, rs = [0, 0, 0], [0, 0, 0], [0, 0, 0]
                a[0], i[0], rs[0] = self._get_bloch_angles(hq[0])
                a[1], i[1], rs[1] = self._get_bloch_angles(hq[1])
                a[2], i[2], rs[2] = self._get_bloch_angles(hq[2])
                w = [1 - r for r in rs]

                w_total = sum(w)
                if w_total > self._epsilon:
                    a_target = sum(wx * ax for wx, ax in zip(w, a)) / w_total
                    i_target = sum(wx * ix for wx, ix in zip(w, i)) / w_total
                    # slot0 (hq[0]) is excluded from the rotation itself,
                    # same reasoning as every other branch here; slot1
                    # and slot2 (the crossbar) are both real, lossy
                    # shadow-style replicas with no comparable
                    # entanglement to protect, so both are eligible,
                    # each gated on its own separability.
                    for x in (1, 2):
                        if rs[x] <= self._rot_epsilon:
                            self._rotate_to_bloch(hq[x], a_target - a[x], i_target - i[x])

        else:
            # Edge-boundary qubit: only 2 real replicas remain (home +
            # adjacent-patch) now that the crossbar replica that used to
            # sit at old-index-2 is gone. The classical LHV proxy takes
            # over the crossbar's old role as "slot2" in the conditional
            # tie-breaking cascade below.
            lhv = self.lhv.get(lq)
            p0 = self.sim[hq[0][0]].prob(hq[0][1])
            p1 = self.sim[hq[1][0]].prob(hq[1][1])

            if lhv is None:
                # No LHV proxy exists (shouldn't normally happen for a
                # boundary qubit, since the constructor always creates
                # one -- handled defensively anyway): fall back to a
                # plain 2-way RMS pool over the two real replicas.
                prms = math.sqrt((p0**2 + p1**2) / 2)
                qrms = math.sqrt(((1 - p0) ** 2 + (1 - p1) ** 2) / 2)
                eff_prob = (prms + (1 - qrms)) / 2
                result = (
                    (random.random() < 0.5)
                    if abs(eff_prob - 0.5) <= self._epsilon
                    else (eff_prob >= 0.5)
                )
                syndrome = [1 - p0, 1 - p1] if result else [p0, p1]
                for q in range(2):
                    if syndrome[q] > (0.5 + self._epsilon):
                        self.sim[hq[q][0]].x(hq[q][1])
                # end_caps_agree is referenced unconditionally below (to
                # decide whether the rotation step is worth doing at all);
                # this branch has no separate "end-caps vs slot0" concept
                # the way the has-LHV branch does, so the analogous check
                # is simply whether both replicas already decisively
                # agree with each other.
                all_high = p0 > (0.5 + self._epsilon) and p1 > (0.5 + self._epsilon)
                all_low = p0 < (0.5 - self._epsilon) and p1 < (0.5 - self._epsilon)
                end_caps_agree = all_high or all_low
            else:
                # Conditional tie-breaking cascade, NOT a fixed-weight pool
                # -- same structure as before the crossbar was removed,
                # with the (now-removed) crossbar replica's old role as
                # "slot2" taken over by the classical LHV proxy: trust
                # slot1 (hq[1], the real adjacent-patch replica) and the
                # LHV together whenever they agree; fall back to slot0
                # (hq[0], home) when they disagree and it has a decisive
                # opinion; consult the LHV alone, as an absolute last
                # resort, only when slot0 is also ambiguous.
                p_lhv = lhv.prob()

                # Same fix as the 4-replica branch above: classify p1/lhv
                # as decisively high / low / undecided rather than a bare
                # >=0.5 check.
                p1_high = p1 > (0.5 + self._epsilon)
                p1_low = p1 < (0.5 - self._epsilon)
                lhv_high = p_lhv > (0.5 + self._epsilon)
                lhv_low = p_lhv < (0.5 - self._epsilon)
                end_caps_agree = (p1_high and lhv_high) or (p1_low and lhv_low)
                slot0_disagrees_with_end_caps = (
                    end_caps_agree
                    and (abs(p0 - 0.5) > self._epsilon)
                    and ((p0 >= 0.5) != p1_high)
                )
                if slot0_disagrees_with_end_caps:
                    # The end-caps agreeing is not, by itself, reliable
                    # corroboration: it can equally well mean both are
                    # stale (e.g. an interior qubit they were shadow-
                    # coupled to has since been measured for real, and
                    # only slot0 -- which shares a simulator with that
                    # interior qubit -- has actually been updated to
                    # reflect it). When slot0 has a real, non-ambiguous
                    # opinion that contradicts the agreeing pair, that
                    # contradiction is itself the signal that the pair's
                    # agreement is stale, not corroborating -- so trust
                    # slot0 directly, overriding the agreement-trusts-
                    # itself default below.
                    result = p0 >= 0.5
                elif end_caps_agree:
                    prms = math.sqrt((p1**2 + p_lhv**2) / 2)
                    qrms = math.sqrt(((1 - p1) ** 2 + (1 - p_lhv) ** 2) / 2)
                    eff_prob = (prms + (1 - qrms)) / 2
                    result = (
                        (random.random() < 0.5)
                        if abs(eff_prob - 0.5) <= self._epsilon
                        else (eff_prob >= 0.5)
                    )
                elif abs(p0 - 0.5) > self._epsilon:
                    # Genuine deadlock between slot1 and the LHV; slot0 (a
                    # real, exactly-entangled qubit in this common
                    # topology) has a real opinion, so it breaks the tie.
                    result = p0 >= 0.5
                else:
                    # slot0 is itself ambiguous; only now does the LHV's
                    # continuous, non-collapsing proxy actually decide.
                    result = (
                        (random.random() < 0.5)
                        if abs(p_lhv - 0.5) <= self._epsilon
                        else (p_lhv >= 0.5)
                    )

                p = [p0, p1]
                syndrome = [1 - x for x in p] if result else list(p)
                for q in range(2):
                    if syndrome[q] > (0.5 + self._epsilon):
                        self.sim[hq[q][0]].x(hq[q][1])
                # The LHV proxy is never hard-collapsed via x(); it is only
                # ever updated by its own transversal gate evolution and
                # _cpauli_lhv, preserving the property that makes it usable
                # as a non-collapsing tie-breaker of last resort.

            if (not skip_rotation) and (not end_caps_agree):
                a, i, w = [0, 0], [0, 0], [0, 0]
                a[0], i[0], r0 = self._get_bloch_angles(hq[0])
                a[1], i[1], r1 = self._get_bloch_angles(hq[1])
                w = [1 - r0, 1 - r1]

                w_total = sum(w)
                if w_total > self._epsilon:
                    a_target = sum(wx * ax for wx, ax in zip(w, a)) / w_total
                    i_target = sum(wx * ix for wx, ix in zip(w, i)) / w_total
                    # slot0 (hq[0]) is excluded from the rotation itself:
                    # it commonly shares a real simulator with another
                    # logical qubit it's still genuinely, coherently
                    # entangled with (e.g. an interior control qubit),
                    # and physically rotating it -- even toward a
                    # well-intentioned averaged target -- is a real
                    # decoherence event on that relationship. slot0's
                    # Bloch angles still inform the target above (so
                    # slot1 reconciles toward a value that accounts for
                    # what slot0 currently shows), but only slot1 (the
                    # lossy shadow replica, which has no comparable real
                    # entanglement to lose) is actually rotated -- the
                    # LHV proxy is never physically rotated either, since
                    # it isn't a real qubit.
                    if r1 <= self._rot_epsilon:
                        self._rotate_to_bloch(hq[1], a_target - a[1], i_target - i[1])

        if phase:
            for q in qb:
                b = hq[q]
                self.sim[b[0]].h(b[1])
            if lq in self.lhv:
                self.lhv[lq].h()

    def apply_magnetic_bias(self, q, b):
        if b == 0:
            return
        b = math.exp(b)
        for x in q:
            hq = self._unpack(x)
            for h in hq:
                a, i, _ = self._get_bloch_angles(h)
                self._rotate_to_bloch(
                    h,
                    math.atan(math.tan(a) * b) - a,
                    math.atan(math.tan(i) * b) - i,
                )

    def u(self, lq, th, ph, lm):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].u(b[1], th, ph, lm)
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].u(b[1], th, ph, lm)

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.u(th, ph, lm)

        # Correction deferred to next 2-qubit gate (_cpauli calls correct)

    def r(self, p, th, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].r(p, th, b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].r(p, th, b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            if p == Pauli.PauliX:
                lhv.rx(th)
            elif p == Pauli.PauliY:
                lhv.ry(th)
            elif p == Pauli.PauliZ:
                lhv.rz(th)

        # Correction deferred to next 2-qubit gate (_cpauli calls correct)

    def h(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].h(b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].h(b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.h()

        # Correction deferred to next 2-qubit gate (_cpauli calls correct)

    def s(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].s(b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].s(b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.s()

    def adjs(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].adjs(b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].adjs(b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.adjs()

    def sx(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].sx(b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].sx(b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.sx()

    def adjsx(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].adjsx(b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].adjsx(b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.adjsx()

    def x(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].x(b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].x(b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.x()

    def y(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].y(b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].y(b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.y()

    def z(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].z(b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].z(b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.z()

    def t(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].t(b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].t(b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.t()

    def adjt(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            self.sim[b[0]].adjt(b[1])
            return

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            self.sim[b[0]].adjt(b[1])

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.adjt()

    def _get_gate(self, pauli, anti, sim_id):
        gate = None
        shadow = None
        if pauli == Pauli.PauliX:
            gate = self.sim[sim_id].macx if anti else self.sim[sim_id].mcx
            shadow = self._anti_cx_shadow if anti else self._cx_shadow
        elif pauli == Pauli.PauliY:
            gate = self.sim[sim_id].macy if anti else self.sim[sim_id].mcy
            shadow = self._anti_cy_shadow if anti else self._cy_shadow
        elif pauli == Pauli.PauliZ:
            gate = self.sim[sim_id].macz if anti else self.sim[sim_id].mcz
            shadow = self._anti_cz_shadow if anti else self._cz_shadow
        else:
            raise RuntimeError("QrackAceBackend._get_gate() should never return identity!")

        return gate, shadow

    def _get_connected(self, i, is_row):
        long_range = self._is_row_long_range if is_row else self._is_col_long_range
        length = self._col_length if is_row else self._row_length

        # BUGFIX: this previously used unconditional modular arithmetic in
        # both directions, always assuming toroidal wraparound regardless
        # of is_torus -- meaning get_logical_coupling_map() (and therefore
        # the noise model and the Qiskit Target/CouplingMap built from it)
        # reported wraparound edges even when is_torus=False means those
        # connections don't actually exist in the real replica structure.
        # When is_torus is False, walking past index 0 (backward) or
        # length-1 (forward) must stop rather than wrap.
        connected = [i]
        c = i - 1
        if c < 0:
            if self.is_torus:
                c %= length
            else:
                c = None
        while c is not None and long_range[c] and (len(connected) < length):
            connected.append(c)
            c -= 1
            if c < 0:
                c = (c % length) if self.is_torus else None
        if c is not None and len(connected) < length:
            connected.append(c)
        boundary = len(connected)
        c = i + 1
        if c >= length:
            c = (c % length) if self.is_torus else None
        while c is not None and long_range[c] and (len(connected) < length):
            connected.append(c)
            c += 1
            if c >= length:
                c = (c % length) if self.is_torus else None
        if c is not None and len(connected) < length:
            connected.append(c)

        return connected, boundary

    def _update_lineage(self, lq1, hq1, lq2, hq2):
        # Lineage-tracking authority: a replica stays "clean" only while every
        # coupling it has taken part in was a REAL gate with a clean replica of
        # the partner. The authority for each participant becomes the clean
        # replicas that just met a clean partner replica in a shared simulator.
        # A replica with an unbroken real-gate history holds the qubit's full
        # coherent state, including entanglement accumulated across several
        # couplings -- e.g. the shared crossbar simulator, which holds a replica
        # of every boundary qubit, keeps a seam-to-seam subcircuit fully
        # coherent across every patch boundary. Only if no clean pair shares a
        # simulator does it fall back to the plain fresh-copy rule.
        if (not self.is_boundary_repetition_code) or self._in_gadget_capture or (lq1 is None) or (lq2 is None):
            return
        if (len(hq1) < 2) and (len(hq2) < 2):
            return

        def clean(lq, hq):
            a = self._authority.get(lq) if len(hq) > 1 else None
            return set(range(len(hq))) if a is None else set(a)

        c1, c2 = clean(lq1, hq1), clean(lq2, hq2)
        new1 = {i for i in c1 if any(hq1[i][0] == hq2[j][0] for j in c2)}
        new2 = {j for j in c2 if any(hq1[i][0] == hq2[j][0] for i in c1)}
        if not new1:
            sims2 = {b[0] for b in hq2}
            new1 = {i for i, b in enumerate(hq1) if b[0] in sims2}
            sims1 = {b[0] for b in hq1}
            new2 = {j for j, b in enumerate(hq2) if b[0] in sims1}
        # When both participants are boundary qubits, their crossbar replicas
        # (one shared simulator for every boundary qubit in the grid) are the
        # only copies guaranteed to see the WHOLE seam-to-seam history; copies
        # in a patch simulator can be left holding a pairwise correlation that
        # a later coupling elsewhere has made stale. So a clean crossbar pair
        # becomes the sole authority.
        cb = self._crossbar_sim
        if (cb is not None) and (len(hq1) > 1) and (len(hq2) > 1):
            i_cb = [i for i in new1 if hq1[i][0] == cb]
            j_cb = [j for j in new2 if hq2[j][0] == cb]
            if i_cb and j_cb:
                new1, new2 = set(i_cb), set(j_cb)
        for lq, hq, new in ((lq1, hq1, new1), (lq2, hq2, new2)):
            if len(hq) < 2 or not new:
                continue
            if len(new) == len(hq):
                self._authority.pop(lq, None)
            else:
                self._authority[lq] = new

    def _set_authority(self, lq, hq, partner_hq):
        # Record which replica slot(s) of boundary qubit lq just received a
        # REAL coupling gate (they share a simulator with the partner). See
        # the constructor for the decoder this feeds. Skipped for the
        # detection gadget's own internal captures, which must not move it.
        if (not self.is_boundary_repetition_code) or self._in_gadget_capture or (lq is None) or (len(hq) < 2):
            return
        partner_sims = {b[0] for b in partner_hq}
        fresh = {i for i, b in enumerate(hq) if b[0] in partner_sims}
        if not fresh:
            # Shadow-only coupling: no copy is fresher than before.
            return
        if len(fresh) == len(hq):
            # Every copy got the real gate: no copy is privileged.
            self._authority.pop(lq, None)
        else:
            self._authority[lq] = fresh

    def _correct_by_authority(self, lq, hq, fresh, skip_rotation):
        # Decode boundary qubit lq's replica repetition code with the
        # fresh copy (or copies) as ground truth. See the constructor.
        auth = sorted(fresh)
        p_auth = sum(self.sim[hq[i][0]].prob(hq[i][1]) for i in auth) / len(auth)
        if abs(p_auth - 0.5) > self._epsilon:
            result = p_auth >= 0.5
            for q, b in enumerate(hq):
                if q in fresh:
                    continue
                p = self.sim[b[0]].prob(b[1])
                if (1 - p if result else p) > (0.5 + self._epsilon):
                    self.sim[b[0]].x(b[1])
        if skip_rotation:
            return
        a0, i0, r0 = self._get_bloch_angles(hq[auth[0]])
        if r0 > self._rot_epsilon:
            # The fresh copy is itself entangled with its partner: it has no
            # well-defined direction to copy, and the stale copies cannot
            # hold that entanglement anyway. prob() reads the fresh copy.
            return
        for q, b in enumerate(hq):
            if q in fresh:
                continue
            a, i, r = self._get_bloch_angles(b)
            if (
                self.is_transversal_coupler
                and (max(r0, r) > self._ps_epsilon)
                and (abs(self.sim[b[0]].prob(b[1]) - p_auth) <= self._ps_epsilon)
            ):
                # One of the copies is partly entangled, so its Bloch vector is
                # missing phase information that the pair still holds. The
                # populations already agree, and rotating here only does harm.
                continue
            if r <= self._rot_epsilon:
                self._rotate_to_bloch(b, a0 - a, i0 - i)

    def _is_relayable(self, control, targets):
        # The relay is exact when the control is separable, and when each far
        # seam replica is still in a Z eigenstate, so there is nothing on it to
        # overwrite. Relaying outside of these conditions measurably lowers
        # random circuit fidelity, so such couplings keep the prior behavior.
        for b in targets:
            p = self.sim[b[0]].prob(b[1])
            if min(p, 1.0 - p) > self._ps_epsilon:
                return False

        return self._get_bloch_angles(control)[2] <= self._ps_epsilon

    def _relay_control(self, angles, anti, targets):
        # Transversal half of a bulk-to-seam CX. The real gate only reaches the
        # seam replica in the control's own simulator. In every OTHER simulator
        # holding a replica, prepare the control's state on the local ancilla,
        # apply a REAL CX from it, and then project the ancilla onto |+>, which
        # disentangles it without revealing the control's Z value. The replica
        # (|0>, say) is left in a|0> + b|1>, as if the state had been prepared
        # on the seam qubit itself, on all replicas.
        for sim_id, idx in targets:
            sim = self.sim[sim_id]
            anc = self.qubits[self.detect_ancilla_lq[sim_id]][0][1]
            sim.u(anc, angles[1], angles[0], 0)
            if anti:
                sim.x(anc)
            sim.mcx([anc], idx)
            sim.h(anc)
            if sim.prob(anc) < (1.0 - self._ps_epsilon):
                sim.force_m(anc, False)
            else:
                sim.force_m(anc, True)
                sim.x(anc)

    def _apply_coupling(self, pauli, anti, qb1, hq1, qb2, hq2, lq1_lr, lq1=None, lq2=None):
        shadow_targets = []

        if len(hq1) == len(hq2) and all(hq1[i][0] == hq2[i][0] for i in range(len(hq1))):
            for i in range(len(hq1)):
                sim_id, idx1 = hq1[i]
                gate_fn, shadow_fn = self._get_gate(pauli, anti, sim_id)
                _, idx2 = hq2[i]
                gate_fn([idx1], idx2)
            self._update_lineage(lq1, hq1, lq2, hq2)
            return

        # Logical-level error-detection gadget: an earlier version of this
        # also captured lq1's own logical value into a dedicated ancilla
        # (via a nested cx()), on the theory that the shadow-coupling
        # machinery might introduce imprecision between two captures of a
        # value that structurally can't change. Instrumented and stress-
        # tested directly, across both the single-participant and N-way
        # (patch + adjacent patch + crossbar replica) majority-vote forms:
        # 0 firings out of 38,400 opportunities in a circuit deliberately
        # built to exercise it hard (many simultaneous, repeated bulk/
        # boundary couplings sharing the same per-patch ancillae). That's
        # consistent with this file's other same-qubit-round-trip
        # invariants (native swap, single-qubit gates) being structurally
        # exact rather than approximate here -- there was nothing left for
        # it to catch. Removed entirely, control-protection ancilla
        # allocation included.
        #
        # The XOR check below is a different invariant and stays: it
        # doesn't ask whether lq1's own value held still, it asks whether
        # the CORRELATION the shadow-coupling step just introduced between
        # lq1 and lq2 matches what a real controlled gate would have
        # produced -- and that did fire non-trivially (773/24,000, ~3.2%)
        # in the same stress test. For CZ specifically, lq2's own
        # population never legitimately changes either, so this doubles as
        # a lq2-invariant check for that gate family, same reasoning as
        # the single-replica CZ dual-check elsewhere.
        anc = None
        if (not self.is_boundary_repetition_code) and self.is_error_detection and (not self._in_gadget_capture) and ((len(hq1) > 1) or (len(hq2) > 1)):
            anc_sim = hq1[0][0]
            t_sims = {y[0] for y in hq2 if y[0] >= 0}
            for x in hq1:
                if x[0] in t_sims:
                    anc_sim = x[0]
                    break
            anc = self.detect_ancilla_lq[anc_sim]
            self._in_gadget_capture = True
            # XOR on target
            self.cx(lq2, anc)
            if anti:
                self.acx(lq1, anc)
            else:
                self.cx(lq1, anc)
            self._in_gadget_capture = False

        if not self._in_gadget_capture:
            self.correct(lq1)
            self.correct(lq2)

        # A target replica (q2) that shares a simulator with ANY control
        # replica in qb1 is going to receive a REAL, exact gate from that
        # control at some point in the loop below (the `b1[0] == b2[0]`
        # branch) -- possibly on a LATER q1 iteration than the current
        # one. If an EARLIER q1 iteration also shadow-couples to that
        # same q2 (purely from an incidental b1[1] == b2[1] index match,
        # unrelated to the real pairing), that shadow write corrupts the
        # target before the authoritative real gate ever touches it: a
        # probabilistic X flip from an independent control replica can
        # invert the correlation sign the real CNOT is about to
        # establish. Confirmed directly: for a boundary-to-boundary
        # coupling, measuring the raw physical replica pairs that DO
        # share a simulator (bypassing all of correct/m's classical
        # reconciliation, and with is_error_detection off) showed near-
        # perfect agreement for the one pair untouched by any earlier
        # shadow write, but only ~50-60% agreement (chance level) for
        # the pairs a prior iteration's shadow write had already
        # perturbed. Precomputing which q2 indices are real-gated by
        # *something* in qb1, and excluding them from shadow_fn
        # entirely (regardless of which q1 the shadow attempt comes
        # from), avoids ever shadow-writing over a target that a real
        # gate elsewhere in this same call is authoritative for.
        real_gated_q2 = {
            q2 for q2 in qb2 if any(hq1[q1][0] == hq2[q2][0] for q1 in qb1)
        }

        # Bulk control, seam target: the far replicas get a real, transversal
        # preparation instead of a shadow gate, if they are free.
        is_relay = (
            self.is_transversal_coupler
            and self.is_error_detection
            and self.is_boundary_repetition_code
            and (pauli == Pauli.PauliX)
            and lq1_lr
            and (len(hq2) > 1)
            and (len(real_gated_q2) > 0)
            and self._is_relayable(hq1[0], [hq2[q2] for q2 in qb2 if q2 not in real_gated_q2])
        )
        if is_relay:
            self._relay_control(
                self._get_bloch_angles(hq1[0]),
                anti,
                [hq2[q2] for q2 in qb2 if q2 not in real_gated_q2],
            )

        for q1 in qb1:
            b1 = hq1[q1]
            gate_fn, shadow_fn = self._get_gate(pauli, anti, b1[0])
            witness = None
            for b2c in hq2:
                if b2c[0] == b1[0]:
                    witness = b2c
                    break
            for q2 in qb2:
                b2 = hq2[q2]
                if b1[0] == b2[0]:
                    gate_fn([b1[1]], b2[1])
                # NOTE: this used to also check
                # `(len(qb1) == 2) and (b1[1] == (b2[1] & 1))` as a
                # parity-matched fallback. _get_qb_lhv_indices only ever
                # returns length 1, 3, or 5 (bulk / edge-boundary /
                # corner-boundary), matching self.qubits' own replica
                # counts by construction -- len(qb1) == 2 is therefore
                # unreachable, and that branch was permanently dead code
                # (harmless, but confusing). Removed rather than kept:
                # there is no length-2 replica structure anywhere in this
                # class for it to ever fire on.
                elif (not is_relay) and (q2 not in real_gated_q2) and (lq1_lr or (b1[1] == b2[1])):
                    shadow_fn(b1, b2)
                    shadow_targets.append(b2)

        self._update_lineage(lq1, hq1, lq2, hq2)

        if not self._in_gadget_capture:
            if pauli != Pauli.PauliZ:
                self.correct(lq2, False, pauli != Pauli.PauliX)
            if pauli != Pauli.PauliX:
                self.correct(lq2, True)

        if anc is not None:
            self._in_gadget_capture = True
            # XOR check
            self.cx(lq2, anc)
            anc_sim, anc_idx = self.qubits[anc][0]
            p = self.sim[anc_sim].prob(anc_idx)
            p = 1.0 - p
            if self._ps_epsilon >= p:
                b = self.m(anc)
            else:
                b = self.force_m(anc, False)
            if b:
                self.x(anc)
                self.x(lq2)
            self._in_gadget_capture = False

    # A "coupled twirling" scheme was tried here -- after every real
    # inter-logical-qubit coupling gate, SWAP which physical qubit is
    # registered as hq[side] with one of its level-0 scratch qubits, to
    # spread the extra gate/noise exposure that coupling gates put on
    # hq[side] (and never on its scratch pair) around the triple instead
    # of always landing on the same physical qubit. Measured head-to-head
    # against scheduled-only correction across a repeated-coupling
    # scenario and multiple noise levels: it made the logical error rate
    # WORSE at every noise level tested, roughly 2x at the low end --
    # each twirl's own 3 extra CNOTs cost more than the exposure
    # asymmetry it was meant to fix, and scheduled-only correction
    # already handles repeated real coupling gates well on its own (most
    # circuits don't leave a boundary qubit persistently entangled with
    # something external all the way into readout the way the theory
    # worried about). Removed rather than kept as an opt-in: it has no
    # regime found so far where it beats scheduled-only, so there's
    # nothing to gate it behind.

    def _cpauli(self, lq1, lq2, anti, pauli):
        lq1_row = lq1 // self._row_length
        lq1_col = lq1 % self._row_length
        lq2_row = lq2 // self._row_length
        lq2_col = lq2 % self._row_length

        hq1 = self._unpack(lq1)
        hq2 = self._unpack(lq2)

        lq1_lr = len(hq1) == 1
        lq2_lr = len(hq2) == 1

        qb1, _ = QrackAceBackend._get_qb_lhv_indices(hq1)

        # Apply cross coupling on every real replica in hq1/h2 (the LHV
        # proxy is coupled separately, just below, via _cpauli_lhv -- it
        # is not one of hq's indices).
        qb2, _ = QrackAceBackend._get_qb_lhv_indices(hq2)
        self._apply_coupling(pauli, anti, qb1, hq1, qb2, hq2, lq1_lr, lq1, lq2)

        if lq2 in self.lhv:
            ctrl_prob = self.sim[hq1[0][0]].prob(hq1[0][1])
            _cpauli_lhv(ctrl_prob, self.lhv[lq2], pauli, anti)

    def cx(self, lq1, lq2):
        self._cpauli(lq1, lq2, False, Pauli.PauliX)

    def cy(self, lq1, lq2):
        if self.is_error_detection and ((len(self._unpack(lq1)) > 1) or (len(self._unpack(lq2)) > 1)):
            self.adjs(lq2)
            self.cx(lq1, lq2)
            self.s(lq2)
        else:
            self._cpauli(lq1, lq2, False, Pauli.PauliY)

    def cz(self, lq1, lq2):
        if self.is_error_detection and ((len(self._unpack(lq1)) > 1) or (len(self._unpack(lq2)) > 1)):
            self.h(lq2)
            self.cx(lq1, lq2)
            self.h(lq2)
        else:
            self._cpauli(lq1, lq2, False, Pauli.PauliZ)

    def acx(self, lq1, lq2):
        self._cpauli(lq1, lq2, True, Pauli.PauliX)

    def acy(self, lq1, lq2):
        if self.is_error_detection and ((len(self._unpack(lq1)) > 1) or (len(self._unpack(lq2)) > 1)):
            self.adjs(lq2)
            self.acx(lq1, lq2)
            self.s(lq2)
        else:
            self._cpauli(lq1, lq2, True, Pauli.PauliY)

    def acz(self, lq1, lq2):
        if self.is_error_detection and ((len(self._unpack(lq1)) > 1) or (len(self._unpack(lq2)) > 1)):
            self.h(lq2)
            self.acx(lq1, lq2)
            self.h(lq2)
        else:
            self._cpauli(lq1, lq2, True, Pauli.PauliZ)

    def mcx(self, lq1, lq2):
        if len(lq1) == 1:
            self.cx(lq1[0], lq2)
            return

        hq = self._unpack(lq2)
        if len(hq) > 1:
            raise RuntimeError(
                "QrackAceBackend.mcx() is provided for syntax convenience and only supports 1 control qubit!"
            )
        s = hq[0][0]
        t = hq[0][1]
        c = []
        for l in lq1:
            hq = self._unpack(l)
            if (len(hq) > 1) or (s != hq[0][0]):
                raise RuntimeError(
                    "QrackAceBackend.mcx() is provided for syntax convenience and only supports 1 control qubit!"
                )
            c.append(hq[0][1])

        # We happen to be able to accommodate this:
        self.sim[s].mcx(c, t)

    def mcy(self, lq1, lq2):
        if len(lq1) == 1:
            self.cy(lq1[0], lq2)
            return

        hq = self._unpack(lq2)
        if len(hq) > 1:
            raise RuntimeError(
                "QrackAceBackend.mcy() is provided for syntax convenience and only supports 1 control qubit!"
            )
        s = hq[0][0]
        t = hq[0][1]
        c = []
        for l in lq1:
            hq = self._unpack(l)
            if (len(hq) > 1) or (s != hq[0][0]):
                raise RuntimeError(
                    "QrackAceBackend.mcy() is provided for syntax convenience and only supports 1 control qubit!"
                )
            c.append(hq[0][1])

        # We happen to be able to accommodate this:
        self.sim[s].mcy(c, t)

    def mcz(self, lq1, lq2):
        if len(lq1) == 1:
            self.cz(lq1[0], lq2)
            return

        hq = self._unpack(lq2)
        if len(hq) > 1:
            raise RuntimeError(
                "QrackAceBackend.mcz() is provided for syntax convenience and only supports 1 control qubit!"
            )
        s = hq[0][0]
        t = hq[0][1]
        c = []
        for l in lq1:
            hq = self._unpack(l)
            if (len(hq) > 1) or (s != hq[0][0]):
                raise RuntimeError(
                    "QrackAceBackend.mcz() is provided for syntax convenience and only supports 1 control qubit!"
                )
            c.append(hq[0][1])

        # We happen to be able to accommodate this:
        self.sim[s].mcz(c, t)

    def macx(self, lq1, lq2):
        if len(lq1) == 1:
            self.acx(lq1[0], lq2)
            return

        hq = self._unpack(lq2)
        if len(hq) > 1:
            raise RuntimeError(
                "QrackAceBackend.macx() is provided for syntax convenience and only supports 1 control qubit!"
            )
        s = hq[0][0]
        t = hq[0][1]
        c = []
        for l in lq1:
            hq = self._unpack(l)
            if (len(hq) > 1) or (s != hq[0][0]):
                raise RuntimeError(
                    "QrackAceBackend.macx() is provided for syntax convenience and only supports 1 control qubit!"
                )
            c.append(hq[0][1])

        # We happen to be able to accommodate this:
        self.sim[s].macx(c, t)

    def macy(self, lq1, lq2):
        if len(lq1) == 1:
            self.acy(lq1[0], lq2)
            return

        hq = self._unpack(lq2)
        if len(hq) > 1:
            raise RuntimeError(
                "QrackAceBackend.macy() is provided for syntax convenience and only supports 1 control qubit!"
            )
        s = hq[0][0]
        t = hq[0][1]
        c = []
        for l in lq1:
            hq = self._unpack(l)
            if (len(hq) > 1) or (s != hq[0][0]):
                raise RuntimeError(
                    "QrackAceBackend.macy() is provided for syntax convenience and only supports 1 control qubit!"
                )
            c.append(hq[0][1])

        # We happen to be able to accommodate this:
        self.sim[s].macy(c, t)

    def macz(self, lq1, lq2):
        if len(lq1) == 1:
            self.acz(lq1[0], lq2)
            return

        hq = self._unpack(lq2)
        if len(hq) > 1:
            raise RuntimeError(
                "QrackAceBackend.macz() is provided for syntax convenience and only supports 1 control qubit!"
            )
        s = hq[0][0]
        t = hq[0][1]
        c = []
        for l in lq1:
            hq = self._unpack(l)
            if (len(hq) > 1) or (s != hq[0][0]):
                raise RuntimeError(
                    "QrackAceBackend.macz() is provided for syntax convenience and only supports 1 control qubit!"
                )
            c.append(hq[0][1])

        # We happen to be able to accommodate this:
        self.sim[s].macz(c, t)

    def cswap(self, lq1, lq2, lq3):
        hq = self._unpack(lq2)
        if len(hq) > 1:
            raise RuntimeError(
                "QrackAceBackend.cswap() is provided for syntax convenience and only supports intra-patch!"
            )
        s = hq[0][0]
        t1 = hq[0][1]
        hq = self._unpack(lq3)
        if (len(hq) > 1) or (s != hq[0][0]):
            raise RuntimeError(
                "QrackAceBackend.cswap() is provided for syntax convenience and only supports intra-patch!"
            )
        t2 = hq[0][1]
        c = []
        for l in lq1:
            hq = self._unpack(l)
            if (len(hq) > 1) or (s != hq[0][0]):
                raise RuntimeError(
                    "QrackAceBackend.cswap() is provided for syntax convenience and only supports intra-patch!"
                )
            c.append(hq[0][1])

        # We happen to be able to accommodate this:
        self.sim[s].cswap(c, t1, t2)

    def swap(self, lq1, lq2):
        hq1 = self._unpack(lq1)
        hq2 = self._unpack(lq2)

        # Fast/exact path: every replica of lq1 lines up, position-for-
        # position, with the corresponding replica of lq2 on the SAME
        # underlying simulator. A native swap() there is pure index
        # relabeling -- no transient entanglement, so no Schmidt
        # decomposition for SDRP to truncate. This is the case the noise
        # model's common-fraction term assumes is error-free.

        # _cpauli normally wraps every coupling gate with correct() before
        # and after, to reconcile multi-replica consensus. This method
        # calls the underlying simulators (and _cx_shadow) directly,
        # bypassing that wrapper entirely -- correct() is a no-op for
        # single-replica (bulk) qubits, so this is always safe to call, and
        # only actually matters (and was being silently skipped) whenever
        # either side is a multi-replica boundary qubit.
        #
        # Deliberately NOT wrapped with the same logical-level gadget
        # _cpauli uses below this branch: unlike a controlled-Pauli gate,
        # where the control is structurally invariant, SWAP genuinely,
        # intentionally exchanges both sides' values -- an independent
        # "did home1/home2 change" check would incorrectly flag a
        # legitimate swap as an error and try to veto it. The correct
        # invariant here is the COMBINED parity (home1 XOR home2), not
        # independent per-side checks, and getting that right when the
        # two sides can land on different simulators (the partial-match
        # branches below) needs separate, careful treatment -- not
        # reused as-is from _cpauli's helper.

        if len(hq1) == len(hq2) and all(hq1[i][0] == hq2[i][0] for i in range(len(hq1))):
            for i in range(len(hq1)):
                sim_id, idx1 = hq1[i]
                _, idx2 = hq2[i]
                self.sim[sim_id].swap(idx1, idx2)
            # No post-swap correction: this branch is a native index
            # relabeling applied identically to every matching replica
            # pair, with zero Schmidt-truncation opportunity -- verified
            # empirically exact either way (~1e-8, floating-point noise,
            # with or without this call).
            return

        sims1 = {r[0] for r in hq1}
        sims2 = {r[0] for r in hq2}

        if sims1.isdisjoint(sims2):
            # Once fully resolved, the swap itself is nothing but a
            # reference exchange: self.qubits[lq] is a reference to the
            # replica-list object, so swapping which index points to
            # which object IS the swap -- no separate content to copy.
            self.qubits[lq1], self.qubits[lq2] = self.qubits[lq2], self.qubits[lq1]
            self._replica_owner = None

            lhv1 = self.lhv.pop(lq1, None)
            lhv2 = self.lhv.pop(lq2, None)
            if lhv2 is not None:
                self.lhv[lq1] = lhv2
            if lhv1 is not None:
                self.lhv[lq2] = lhv1

            auth1 = self._authority.pop(lq1, None)
            auth2 = self._authority.pop(lq2, None)
            if auth2 is not None:
                self._authority[lq1] = auth2
            if auth1 is not None:
                self._authority[lq2] = auth1

            # Boundary repetition code needs no bookkeeping here, unlike
            # self.qubits/self.lhv just above: it's on-demand now, not
            # a permanent, per-logical-index dict of pre-allocated
            # partners -- eligibility is just len(self.qubits[lq]) > 1,
            # computed fresh on every coupling event, so the reference
            # swap of self.qubits above already, automatically carries
            # the right eligibility with it. Nothing else to move.
            return

        # Boundary-to-boundary handling
        if self.is_error_detection and ((len(hq1) > 1) or (len(hq2) > 1)):
            if len(hq1) > 1:
                self.cx(lq1, lq2)
                self.cx(lq2, lq1)
                self.cx(lq1, lq2)
            else:
                self.cx(lq2, lq1)
                self.cx(lq1, lq2)
                self.cx(lq2, lq1)
            return

        self.correct(lq1)
        self.correct(lq2)

        # Partial-match cases: one side is a simple (single-replica) qubit,
        # the other has multiple replicas. For the multi-replica side's
        # non-matching replicas, the correct decomposition (verified
        # empirically against an exact reference) needs TWO shadow calls,
        # not one: a shadow-CX using bulk's ORIGINAL value (mirrors the
        # real 3-CNOT decomposition's first CNOT, which every replica
        # needs, not just the matched one), then the exact atomic swap for
        # whichever replica shares a sim (steps 1+2+3 combined for that
        # one pair), then a second shadow-CX using bulk's now-UPDATED
        # value (mirrors the third CNOT, which requires the SECOND CNOT's
        # update to have already happened -- the matched replica's exact
        # swap provides that update for everyone, not just itself).
        # Skipping the first shadow call (using only the second) measured
        # higher error against an exact reference; this ordering does not.
        if len(hq1) == 1 and any(h[0] == hq1[0][0] for h in hq2):
            _hq1 = hq1[0]
            non_matching = [h for h in hq2 if h[0] != _hq1[0]]
            matching = [h for h in hq2 if h[0] == _hq1[0]]
            for _hq2 in non_matching:
                self._cx_shadow(_hq1, _hq2)
            for _hq2 in matching:
                self.sim[_hq1[0]].swap(_hq1[1], _hq2[1])
            for _hq2 in non_matching:
                self._cx_shadow(_hq1, _hq2)
            # No correction on lq1 (bulk, single-replica): already a
            # structural no-op via correct's own len(hq)==1 guard.
            # lq2 (boundary) DOES take real error here (X-type, verified),
            # so it keeps a correction -- phase=False, not True, since the
            # error is already Z-basis-population-visible and doesn't need
            # an H-rotation first to become detectable.
            self.correct(lq2)
        elif len(hq2) == 1 and any(h[0] == hq2[0][0] for h in hq1):
            _hq2 = hq2[0]
            non_matching = [h for h in hq1 if h[0] != _hq2[0]]
            matching = [h for h in hq1 if h[0] == _hq2[0]]
            for _hq1 in non_matching:
                self._cx_shadow(_hq2, _hq1)
            for _hq1 in matching:
                self.sim[_hq2[0]].swap(_hq2[1], _hq1[1])
            for _hq1 in non_matching:
                self._cx_shadow(_hq2, _hq1)
            self.correct(lq1)
        else:
            # General case: no shared simulator at all (e.g. two simple
            # qubits on entirely different sims -- nothing to anchor an exact
            # swap on, verified the sandwich branches above give WRONG,
            # deterministic results here: 100/100 failures vs 0/15 for this
            # fallback), or both sides multi-replica and not fully matched:
            # cx() already wraps itself with correct() via _cpauli, so no
            # extra wrapping needed here.
            self.cx(lq1, lq2)
            self.cx(lq2, lq1)
            self.cx(lq1, lq2)

    def iswap(self, lq1, lq2):
        self.swap(lq1, lq2)
        self.cz(lq1, lq2)
        self.s(lq1)
        self.s(lq2)

    def adjiswap(self, lq1, lq2):
        self.adjs(lq2)
        self.adjs(lq1)
        self.cz(lq1, lq2)
        self.swap(lq1, lq2)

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
        hq1 = self._unpack(c1)
        hq2 = self._unpack(c2)
        hqt = self._unpack(t)

        if (len(hqt) == 1) and (len(hq1) == 1) and (len(hq2) == 1) and (hqt[0][0] == hq1[0][0]) and (hqt[0][0] == hq2[0][0]):
            self.mcx([c1, c2], t)
            return

        if (len(hq1) > 1) or (len(hq2) > 1):
            self._ccx_decomp(c1, c2, t)

            return

        qb1, _ = QrackAceBackend._get_qb_lhv_indices(hq1)
        qb2, _ = QrackAceBackend._get_qb_lhv_indices(hq2)
        qbt, _ = QrackAceBackend._get_qb_lhv_indices(hqt)

        witnesses = []
        needs_shadow = False
        for qt in qbt:
            bt = hqt[qt]
            witness = None
            for q1 in qb1:
                b1 = hq1[q1]
                for q2 in qb2:
                    b2 = hq2[q2]
                    if bt[0] == b1[0] and bt[0] == b2[0]:
                        witness = (b1, b2, bt)
                        break
                if witness is not None:
                    break
            if witness is None:
                needs_shadow = True
                break
            witnesses.append(witness)

        if needs_shadow:
            self._ccx_decomp(c1, c2, t)

            return

        # (No error-detection gadget here: this path only runs when every
        # target replica shares a simulator with a replica of each control,
        # so the gate below is a real, exact mcx in every case. Measured: the
        # former ancilla check changed nothing, at the sampling floor.)
        self.correct(c1)
        self.correct(c2)

        for (b1, b2, bt) in witnesses:
            self.sim[b1[0]].mcx([b1[1], b2[1]], bt[1])

        self.correct(t)

    def ccz(self, c1, c2, t):
        self.h(t)
        self.ccx(c1, c2, t)
        self.h(t)

    def ccy(self, c1, c2, t):
        self.adjs(t)
        self.ccx(c1, c2, t)
        self.s(t)

    # --- ALU host hooks (see pyqrack.qrack_gate_alu) ---------------------------

    def _alu_local(self, lqs):
        """(patch simulator id, {logical: physical}) if every logical qubit in lqs is a single-replica qubit of
        the same patch, else None."""
        sid = None
        qmap = {}
        for lq in lqs:
            hq = self._unpack(lq)
            if len(hq) != 1:
                return None
            if sid is None:
                sid = hq[0][0]
            elif hq[0][0] != sid:
                return None
            qmap[lq] = hq[0][1]
        return (sid, qmap) if sid is not None else None

    def _alu_native(self, method, qubits, args):
        loc = self._alu_local(qubits)
        if loc is None:
            return False
        sid, qmap = loc
        fn = getattr(self.sim[sid], method, None)
        if fn is None:
            # (e.g. QrackMPSPatch has no ALU)
            return False
        fn(*self._alu_remap(method, args, lambda lq: qmap[lq]))
        return True

    def _alu_mcx_native(self, c, t):
        if len(c) < 2:
            return False
        loc = self._alu_local(list(c) + [t])
        if loc is None:
            return False
        sid, qmap = loc
        if (len(c) > 2) and not hasattr(self.sim[sid], "add"):
            # (QrackMPSPatch takes at most 2 controls)
            return False
        self.sim[sid].mcx([qmap[x] for x in c], qmap[t])
        return True

    def _alu_patch_of(self, q):
        return self._unpack(q)[0][0]

    def _alu_phase(self, theta, q):
        self.u(q, 0.0, 0.0, theta)

    def prob(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            return self.sim[b[0]].prob(b[1])

        self.correct(lq)
        # The real replicas are already mutually consistent here (the
        # correct() call above already ran the appropriate tie-breaking
        # cascade for however many replicas hq has -- 2, 3, 4, or 5,
        # depending on self.use_crossbars and whether this is an edge or
        # corner boundary qubit -- using the LHV proxy and/or the
        # crossbar replica as needed, and forced agreement via x()). A
        # plain, unweighted RMS over the now-settled replicas is the
        # correct, already-decided answer, regardless of replica count:
        # re-weighting any particular replica specially here would
        # reintroduce the same center-dragging distortion the cascade in
        # correct() was built to avoid.
        fresh = self._authority.get(lq) if self.is_boundary_repetition_code else None
        if fresh:
            # The fresh copy carries the real marginal (and any real
            # entanglement); the stale copies were just reconciled to it.
            return sum(self.sim[hq[i][0]].prob(hq[i][1]) for i in fresh) / len(fresh)

        p = [self.sim[b[0]].prob(b[1]) for b in hq]
        n = len(p)
        prms = math.sqrt(sum(x**2 for x in p) / n)
        qrms = math.sqrt(sum((1 - x) ** 2 for x in p) / n)

        return (prms + (1 - qrms)) / 2

    def m(self, lq):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            return self.sim[b[0]].m(b[1])

        p = self.prob(lq)
        result = ((p + self._epsilon) >= 1) or (random.random() < p)

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            p = self.sim[b[0]].prob(b[1]) if result else (1 - self.sim[b[0]].prob(b[1]))
            if p <= self._ps_epsilon:
                if self.sim[b[0]].m(b[1]) != result:
                    self.sim[b[0]].x(b[1])
            else:
                self.sim[b[0]].force_m(b[1], result)

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.reset()
            if result:
                lhv.x()

        # Every replica now agrees on a definite value: none is fresher.
        self._authority.pop(lq, None)

        return result

    def force_m(self, lq, result):
        hq = self._unpack(lq)
        if len(hq) < 2:
            b = hq[0]
            return self.sim[b[0]].force_m(b[1], result)

        self.correct(lq)

        qb, _ = QrackAceBackend._get_qb_lhv_indices(hq)

        for q in qb:
            b = hq[q]
            p = self.sim[b[0]].prob(b[1]) if result else (1 - self.sim[b[0]].prob(b[1]))
            if p <= self._ps_epsilon:
                if self.sim[b[0]].m(b[1]) != result:
                    self.sim[b[0]].x(b[1])
            else:
                self.sim[b[0]].force_m(b[1], result)

        lhv = self.lhv.get(lq)
        if lhv is not None:
            lhv.reset()
            if result:
                lhv.x()

        # Every replica now agrees on a definite value: none is fresher.
        self._authority.pop(lq, None)

        return result

    def _seam_and_bulk(self):
        # Seam (multi-replica) logical qubits, and bulk qubits per simulator, as (logical qubit, index in simulator)
        seam = []
        bulk = {}
        for lq in range(self.num_qubits()):
            hq = self._unpack(lq)
            if len(hq) < 2:
                bulk.setdefault(hq[0][0], []).append((lq, hq[0][1]))
            else:
                seam.append(lq)

        return seam, bulk

    def m_all(self):
        # Seam qubits are all that connects patches, so measure these first. (Then, no replica has seen any bulk
        # outcome that the others haven't, when prob() averages them.) After that, patches are independent, and each
        # can measure its bulk in one call. Randomize the order on the seam, to amortize error.
        seam, bulk = self._seam_and_bulk()
        random.shuffle(seam)
        result = 0
        for lq in seam:
            if self.m(lq):
                result |= 1 << lq

        for sid, qubits in bulk.items():
            sample = self.sim[sid].m_all()
            for lq, i in qubits:
                if (sample >> i) & 1:
                    result |= 1 << lq

        return result

    def measure_shots(self, q, s, n_trees=16):
        """Multi-shot measurement operator

        Measures the qubits in "q", without changing the state of this simulator.

        Like m_all(), this measures the seams between patches first. Shots with the same outcomes so far share
        that work: at each seam qubit, split the count of shots between outcomes, according to prob().
        Then, each patch samples its bulk for all shots with the same seam outcome at once.

        Args:
            q: list of qubits to measure
            s: number of shots
            n_trees: The shots are split evenly between this many independent repetitions, each with its own random
                order of seam qubits. (Shots in the same repetition can share random tie-breaks from correct().
                Set n_trees >= s for shots that share nothing, or n_trees=1 for the greatest speed.)

        Returns:
            list of measurement results.
        """
        if s <= 0:
            return []

        seam, bulk = self._seam_and_bulk()
        # Bits of the result, per logical qubit
        bits = {}
        for i, lq in enumerate(q):
            bits[lq] = bits.get(lq, 0) | (1 << i)
        reads = []
        for sid, qubits in bulk.items():
            read = [(bits[lq], i) for lq, i in qubits if lq in bits]
            if read:
                reads.append((sid, read))

        # Flush any buffered gates once, or else every clone repeats that work. (This query needs the full state.)
        for sim in self.sim:
            if hasattr(sim, "get_unitary_fidelity"):
                sim.get_unitary_fidelity()

        samples = []
        n_trees = max(1, min(s, n_trees)) if seam else 1
        for tree in range(n_trees):
            random.shuffle(seam)
            # Pending branches: (state, seam qubits already measured, result bits so far, count of shots). Each measured
            # qubit halves the state of its patches. So, the first few seam qubits are nearly all of the work, which is
            # why it pays to share them, and pending branches take little memory.
            branches = [(self.clone(), 0, 0, s // n_trees + (1 if tree < (s % n_trees) else 0))]
            while branches:
                state, depth, base, count = branches.pop()
                for k in range(depth, len(seam)):
                    lq = seam[k]
                    if count == 1:
                        if state.m(lq):
                            base |= bits.get(lq, 0)
                        continue
                    p = state.prob(lq)
                    if (p + self._epsilon) >= 1:
                        ones = count
                    else:
                        ones = sum(random.random() < p for _ in range(count))
                    if 0 < ones < count:
                        other = state.clone()
                        other.force_m(lq, True)
                        branches.append((other, k + 1, base | bits.get(lq, 0), ones))
                        count -= ones
                        ones = 0
                    if ones:
                        base |= bits.get(lq, 0)
                    state.force_m(lq, ones > 0)

                shots = [base] * count
                for sid, read in reads:
                    patch = state.sim[sid].measure_shots([i for _, i in read], count)
                    # Patches are independent, now, but each might return its shots in sorted order.
                    random.shuffle(patch)
                    for i, sample in enumerate(patch):
                        for j, (bit, _) in enumerate(read):
                            if (sample >> j) & 1:
                                shots[i] |= bit
                samples += shots

        random.shuffle(samples)

        return samples

    def _apply_op(self, operation):
        name = operation.name

        if (name == "id") or (name == "barrier"):
            # Skip measurement logic
            return

        conditional = getattr(operation, "conditional", None)
        if isinstance(conditional, int):
            conditional_bit_set = (self._classical_register >> conditional) & 1
            if not conditional_bit_set:
                return
        elif conditional is not None:
            mask = int(conditional.mask, 16)
            if mask > 0:
                value = self._classical_memory & mask
                while (mask & 0x1) == 0:
                    mask >>= 1
                    value >>= 1
                if value != int(conditional.val, 16):
                    return

        if (name == "u1") or (name == "p"):
            self._sim.u(operation.qubits[0]._index, 0, 0, float(operation.params[0]))
        elif name == "u2":
            self._sim.u(
                operation.qubits[0]._index,
                math.pi / 2,
                float(operation.params[0]),
                float(operation.params[1]),
            )
        elif (name == "u3") or (name == "u"):
            self._sim.u(
                operation.qubits[0]._index,
                float(operation.params[0]),
                float(operation.params[1]),
                float(operation.params[2]),
            )
        elif name == "r":
            self._sim.u(
                operation.qubits[0]._index,
                float(operation.params[0]),
                float(operation.params[1]) - math.pi / 2,
                (-1 * float(operation.params[1])) + math.pi / 2,
            )
        elif name == "rx":
            self._sim.r(Pauli.PauliX, float(operation.params[0]), operation.qubits[0]._index)
        elif name == "ry":
            self._sim.r(Pauli.PauliY, float(operation.params[0]), operation.qubits[0]._index)
        elif name == "rz":
            self._sim.r(Pauli.PauliZ, float(operation.params[0]), operation.qubits[0]._index)
        elif name == "h":
            self._sim.h(operation.qubits[0]._index)
        elif name == "x":
            self._sim.x(operation.qubits[0]._index)
        elif name == "y":
            self._sim.y(operation.qubits[0]._index)
        elif name == "z":
            self._sim.z(operation.qubits[0]._index)
        elif name == "s":
            self._sim.s(operation.qubits[0]._index)
        elif name == "sdg":
            self._sim.adjs(operation.qubits[0]._index)
        elif name == "sx":
            self._sim.sx(operation.qubits[0]._index)
        elif name == "sxdg":
            self._sim.adjsx(operation.qubits[0]._index)
        elif name == "t":
            self._sim.t(operation.qubits[0]._index)
        elif name == "tdg":
            self._sim.adjt(operation.qubits[0]._index)
        elif name == "cx":
            self._sim.cx(operation.qubits[0]._index, operation.qubits[1]._index)
        elif name == "cy":
            self._sim.cy(operation.qubits[0]._index, operation.qubits[1]._index)
        elif name == "cz":
            self._sim.cz(operation.qubits[0]._index, operation.qubits[1]._index)
        elif name == "ccx":
            self._sim.ccx(operation.qubits[0]._index, operation.qubits[1]._index, operation.qubits[2]._index)
        elif name == "ccy":
            self._sim.ccy(operation.qubits[0]._index, operation.qubits[1]._index, operation.qubits[2]._index)
        elif name == "ccz":
            self._sim.ccz(operation.qubits[0]._index, operation.qubits[1]._index, operation.qubits[2]._index)
        elif name == "mcx":
            self._sim.mcx([q._index for q in operation.qubits[:-1]], operation.qubits[-1]._index)
        elif name == "mcy":
            self._sim.mcy([q._index for q in operation.qubits[:-1]], operation.qubits[-1]._index)
        elif name == "mcz":
            self._sim.mcz([q._index for q in operation.qubits[:-1]], operation.qubits[-1]._index)
        elif name == "dcx":
            self._sim.mcx(operation.qubits[0]._index, operation.qubits[1]._index)
            self._sim.mcx(operation.qubits[1]._index, operation.qubits[0]._index)
        elif name == "swap":
            self._sim.swap(operation.qubits[0]._index, operation.qubits[1]._index)
        elif name == "cswap":
            self._sim.cswap([q._index for q in operation.qubits[:-2]], operation.qubits[-2]._index, operation.qubits[-1]._index)
        elif name == "iswap":
            self._sim.iswap(operation.qubits[0]._index, operation.qubits[1]._index)
        elif name == "iswap_dg":
            self._sim.adjiswap(operation.qubits[0]._index, operation.qubits[1]._index)
        elif name == "reset":
            qubits = operation.qubits
            for qubit in qubits:
                if self._sim.m(qubit._index):
                    self._sim.x(qubit._index)
        elif name == "measure":
            qubits = operation.qubits
            clbits = operation.clbits
            cregbits = (
                operation.register
                if hasattr(operation, "register")
                else len(operation.qubits) * [-1]
            )

            self._sample_qubits += qubits
            self._sample_clbits += clbits
            self._sample_cregbits += cregbits

            if not self._sample_measure:
                for index in range(len(qubits)):
                    qubit_outcome = self._sim.m(qubits[index]._index)

                    clbit = clbits[index]
                    clmask = 1 << clbit
                    self._classical_memory = (self._classical_memory & (~clmask)) | (
                        qubit_outcome << clbit
                    )

                    cregbit = cregbits[index]
                    if cregbit < 0:
                        cregbit = clbit

                    regbit = 1 << cregbit
                    self._classical_register = (self._classical_register & (~regbit)) | (
                        qubit_outcome << cregbit
                    )

        elif name == "bfunc":
            mask = int(operation.mask, 16)
            relation = operation.relation
            val = int(operation.val, 16)

            cregbit = operation.register
            cmembit = operation.memory if hasattr(operation, "memory") else None

            compared = (self._classical_register & mask) - val

            if relation == "==":
                outcome = compared == 0
            elif relation == "!=":
                outcome = compared != 0
            elif relation == "<":
                outcome = compared < 0
            elif relation == "<=":
                outcome = compared <= 0
            elif relation == ">":
                outcome = compared > 0
            elif relation == ">=":
                outcome = compared >= 0
            else:
                raise RuntimeError("Invalid boolean function relation.")

            # Store outcome in register and optionally memory slot
            regbit = 1 << cregbit
            self._classical_register = (self._classical_register & (~regbit)) | (
                int(outcome) << cregbit
            )
            if cmembit is not None:
                membit = 1 << cmembit
                self._classical_memory = (self._classical_memory & (~membit)) | (
                    int(outcome) << cmembit
                )
        else:
            err_msg = 'QrackAceBackend encountered unrecognized operation "{0}"'
            raise RuntimeError(err_msg.format(operation))

    def _add_sample_measure(self, sample_qubits, sample_clbits, num_samples):
        """Generate data samples from current statevector.

        Taken almost straight from the terra source code.

        Args:
            measure_params (list): List of (qubit, clbit) values for
                                   measure instructions to sample.
            num_samples (int): The number of data samples to generate.

        Returns:
            list: A list of data values in hex format.
        """
        # Get unique qubits that are actually measured
        measure_qubit = [qubit for qubit in sample_qubits]
        measure_clbit = [clbit for clbit in sample_clbits]

        # Sample and convert to bit-strings
        if num_samples == 1:
            sample = self._sim.m_all()
            result = 0
            for index in range(len(measure_qubit)):
                qubit = measure_qubit[index]._index
                qubit_outcome = (sample >> qubit) & 1
                result |= qubit_outcome << index
            measure_results = [result]
        else:
            measure_results = self._sim.measure_shots(
                [q._index for q in measure_qubit], num_samples
            )

        data = []
        for sample in measure_results:
            for index in range(len(measure_qubit)):
                qubit_outcome = (sample >> index) & 1
                clbit = measure_clbit[index]._index
                clmask = 1 << clbit
                self._classical_memory = (self._classical_memory & (~clmask)) | (
                    qubit_outcome << clbit
                )

            data.append(bin(self._classical_memory)[2:].zfill(self.num_qubits()))

        return data

    def run_qiskit_circuit(self, experiment, shots=1):
        if not _IS_QISKIT_AVAILABLE:
            raise RuntimeError(
                "Before trying to run_qiskit_circuit() with QrackAceBackend, you must install Qiskit!"
            )

        instructions = []
        if isinstance(experiment, QuantumCircuit):
            instructions = experiment.data
        else:
            raise RuntimeError('Unrecognized "run_input" argument specified for run().')

        self._shots = shots
        self._sample_qubits = []
        self._sample_clbits = []
        self._sample_cregbits = []
        self._sample_measure = True
        _data = []
        shotLoopMax = 1

        is_initializing = True
        boundary_start = -1

        for opcount in range(len(instructions)):
            operation = instructions[opcount]

            if operation.name == "id" or operation.name == "barrier":
                continue

            if is_initializing and ((operation.name == "measure") or (operation.name == "reset")):
                continue

            is_initializing = False

            if (operation.name == "measure") or (operation.name == "reset"):
                if boundary_start == -1:
                    boundary_start = opcount

            if (boundary_start != -1) and (operation.name != "measure"):
                shotsPerLoop = 1
                shotLoopMax = self._shots
                self._sample_measure = False
                break

        preamble_memory = 0
        preamble_register = 0
        preamble_sim = None

        if self._sample_measure or boundary_start <= 0:
            boundary_start = 0
            self._sample_measure = True
            shotsPerLoop = self._shots
            shotLoopMax = 1
        else:
            boundary_start -= 1
            if boundary_start > 0:
                self._sim = self
                self._classical_memory = 0
                self._classical_register = 0

                for operation in instructions[:boundary_start]:
                    self._apply_op(operation)

                preamble_memory = self._classical_memory
                preamble_register = self._classical_register
                preamble_sim = self._sim

        for shot in range(shotLoopMax):
            if preamble_sim is None:
                self._sim = self
                self._classical_memory = 0
                self._classical_register = 0
            else:
                self._sim = type(preamble_sim)(to_clone=preamble_sim)
                self._classical_memory = preamble_memory
                self._classical_register = preamble_register

            for operation in instructions[boundary_start:]:
                self._apply_op(operation)

            if not self._sample_measure and (len(self._sample_qubits) > 0):
                _data += [bin(self._classical_memory)[2:].zfill(self.num_qubits())]
                self._sample_qubits = []
                self._sample_clbits = []
                self._sample_cregbits = []

        if self._sample_measure and (len(self._sample_qubits) > 0):
            _data = self._add_sample_measure(self._sample_qubits, self._sample_clbits, self._shots)

        del self._sim

        return _data

    @staticmethod
    def get_qiskit_basis_gates():
        return [
            "id",
            "u",
            "rx",
            "ry",
            "rz",
            "h",
            "x",
            "y",
            "z",
            "s",
            "sdg",
            "sx",
            "sxdg",
            "t",
            "tdg",
            "cx",
            "cy",
            "cz",
            "ccx",
            "ccz",
            "swap",
            "cswap",
            "iswap",
            "reset",
            "measure",
        ]

    # Mostly written by Dan, but with a little help from Elara (custom OpenAI GPT)
    def get_logical_coupling_map(self):
        if self._coupling_map:
            return self._coupling_map

        # REWRITTEN: the original geometric re-derivation (row/col index
        # arithmetic, mirroring _get_connected) had multiple, compounding
        # bugs -- the logical_index stride mismatched the real convention
        # used elsewhere in this class (verified: 18/27 index mismatches
        # on a non-square grid), and _get_connected was additionally being
        # invoked with an is_row argument that didn't match what its
        # length/long_range selection actually needed, producing
        # out-of-range indices entirely on further testing. Rather than
        # keep patching individual arithmetic mistakes in a function whose
        # intended row/col semantics were genuinely unclear on inspection,
        # this is grounded directly in the one thing that's true by
        # construction: self.qubits, the actual replica structure built
        # during __init__. Two logical qubits are coupled if and only if
        # they share ANY simulator id among their own replicas -- this
        # cannot disagree with the real adjacency, because it doesn't
        # re-derive anything; it reads the ground truth directly.
        coupling_map = set()
        n = self.num_qubits()
        sim_to_qubits = {}
        for lq in range(n):
            for sim_id, _ in self.qubits[lq]:
                sim_to_qubits.setdefault(sim_id, []).append(lq)
        for sim_id, qubits_here in sim_to_qubits.items():
            for a in qubits_here:
                for b in qubits_here:
                    if a != b:
                        coupling_map.add((a, b))

        # BUGFIX (per Dan): distant boundary-to-boundary couplings -- two
        # boundary qubits sharing a simulator id even when they're
        # nowhere near each other. Tried re-deriving adjacency from
        # sim_id arithmetic several ways; none held up, because sim_id
        # doesn't decompose cleanly back into a geometric position.
        # Dropping that entirely: the patch grid is a plain, regular
        # series of rectangles by construction, and that geometry is
        # already sitting in self._is_row_long_range /
        # self._is_col_long_range (True = bulk, False = boundary). Two
        # boundary qubits are kept coupled only when they lie on the
        # SAME boundary row or column AND bound (or lie within) one
        # single contiguous bulk run along it -- i.e. no OTHER boundary
        # crossing lies strictly between them -- which is exactly "the
        # same single side of one rectangular patch." A corner
        # naturally keeps this relationship along both its own row and
        # its own column (its real spokes to the nearest patch in each
        # of the four directions), while corner-to-distant-corner (or
        # any other boundary-to-boundary pair separated by an
        # intervening boundary, or lying on neither a shared row nor a
        # shared column at all) correctly drops out. Bulk-involved pairs
        # are untouched -- a bulk qubit's single simulator membership
        # was never ambiguous.
        def is_boundary(lq):
            return len(self.qubits[lq]) > 1

        def same_single_side(idx_a, idx_b, long_range_arr, length):
            if idx_a == idx_b:
                return True
            lo, hi = min(idx_a, idx_b), max(idx_a, idx_b)
            if all(long_range_arr[i] for i in range(lo + 1, hi)):
                return True
            if self.is_torus:
                wrapped = list(range(hi + 1, length)) + list(range(0, lo))
                if all(long_range_arr[i] for i in wrapped):
                    return True
            return False

        filtered_map = set()
        for a, b in coupling_map:
            if is_boundary(a) and is_boundary(b):
                a_row, a_col = a // self._row_length, a % self._row_length
                b_row, b_col = b // self._row_length, b % self._row_length
                keep = False
                if (a_row == b_row) and (not self._is_row_long_range[a_row]):
                    if same_single_side(a_col, b_col, self._is_col_long_range, self._row_length):
                        keep = True
                if (a_col == b_col) and (not self._is_col_long_range[a_col]):
                    if same_single_side(a_row, b_row, self._is_row_long_range, self._col_length):
                        keep = True
                if not keep:
                    continue
            filtered_map.add((a, b))

        self._coupling_map = sorted(filtered_map)

        return self._coupling_map

    # Moved here from AceQasmSimulator (qiskit-qrack-provider), so a
    # QrackAceBackend can be transpiled against directly with plain Qiskit,
    # without needing the separate Qiskit BackendV2 wrapper at all. The
    # Qiskit backend now calls this instead of duplicating the logic.
    #
    # One correction made in the move: the original 1-qubit "boundary
    # penalty hint" set was approximated from get_logical_coupling_map()
    # (any qubit appearing in ANY coupling pair) -- but that map includes
    # ordinary bulk-bulk pairs within the same patch too, so it actually
    # flagged nearly every qubit as "boundary." Here, with direct access to
    # self._unpack(), the real criterion (len(self._unpack(q)) > 1) is used
    # instead.
    def get_target(self, description=None, error_2q=None):
        """Build a qiskit Target describing this backend's gate set and
        connectivity, so it can be used with qiskit.transpile() directly --
        with or without the separate Qiskit BackendV2 wrapper.

        IMPORTANT, verified directly rather than assumed: qiskit's
        transpile() does NOT reliably enforce the qubit-tuple-level
        InstructionProperties restrictions declared here for 3+-qubit gates
        (ccx/ccz/cswap), at any optimization_level that doesn't outright
        crash. Confirmed: the default optimization_level raises
        TranspilerError("target contains multi-qubit operations") on ANY
        Target containing 3+-qubit gates, valid placement or not (Qiskit's
        default SabreLayout routing pass doesn't support them at all).
        optimization_level=0 or 1 avoid that crash, but ALSO transpiled a
        deliberately-invalid (boundary-qubit) ccx placement successfully in
        testing -- i.e., they don't validate 3-qubit placements against the
        target either, they just don't crash on them.
        The Target's 3-qubit entries are still meaningful as a description
        of what's actually valid (useful for introspection, or for a
        transpiler pass that does check placements properly), but they are
        NOT currently a transpile-time safety guarantee the way the 2-qubit
        coupling map is. The actual, reliable enforcement is the runtime
        RuntimeError in mcx()/mcy()/mcz()/cswap() themselves, which fire
        correctly regardless of what the transpiler allowed through.
        """
        if not _IS_QISKIT_AVAILABLE:
            raise RuntimeError(
                "QrackAceBackend.get_target() requires Qiskit to be installed!"
            )

        n = self.num_qubits()
        tgt = Target(num_qubits=n, description=description)

        # Parameters for parameterised gates
        theta = Parameter("theta")
        phi = Parameter("phi")
        lam = Parameter("lam")

        # --- single-qubit gates: all qubits ---
        boundary = {q for q in range(n) if len(self._unpack(q)) > 1}

        def _1q_props():
            return {
                (q,): InstructionProperties()
                for q in range(n)
            }

        tgt.add_instruction(IGate(), _1q_props())
        tgt.add_instruction(UGate(theta, phi, lam), _1q_props())
        tgt.add_instruction(U3Gate(theta, phi, lam), _1q_props())
        tgt.add_instruction(U2Gate(phi, lam), _1q_props())
        tgt.add_instruction(U1Gate(lam), _1q_props())
        tgt.add_instruction(RXGate(theta), _1q_props())
        tgt.add_instruction(RYGate(theta), _1q_props())
        tgt.add_instruction(RZGate(theta), _1q_props())
        tgt.add_instruction(HGate(), _1q_props())
        tgt.add_instruction(XGate(), _1q_props())
        tgt.add_instruction(YGate(), _1q_props())
        tgt.add_instruction(ZGate(), _1q_props())
        tgt.add_instruction(SGate(), _1q_props())
        tgt.add_instruction(SdgGate(), _1q_props())
        tgt.add_instruction(TGate(), _1q_props())
        tgt.add_instruction(TdgGate(), _1q_props())

        # --- two-qubit gates: coupled pairs (includes boundary-crossing
        # pairs -- those are supported, via the noisy-coupler mechanism) ---
        bulk = []
        for q in range(n):
            hq = self._unpack(q)
            if len(hq) == 1:
                bulk.append(q)
        coupling_map = self.get_logical_coupling_map()

        def _pair_props(gate):
            # error_2q=None (default): each pair's measured error for this gate
            # (coupler_error, the same channels as create_noise_model). A number
            # reproduces the old flat rate on every non-exact pair.
            if not coupling_map:
                return {
                    (a, b): InstructionProperties()
                    for a in range(n)
                    for b in range(n)
                    if a != b
                }
            props = {}
            for a, b in coupling_map:
                if error_2q is None:
                    err = self.coupler_error(a, b, gate)
                else:
                    err = 0.0 if (len(self.qubits[a]) > 1) == (len(self.qubits[b]) > 1) else error_2q
                props[(a, b)] = InstructionProperties(error=err) if err > 0 else InstructionProperties()
            return props

        tgt.add_instruction(CXGate(), _pair_props("cx"))
        tgt.add_instruction(CYGate(), _pair_props("cy"))
        tgt.add_instruction(CZGate(), _pair_props("cz"))
        tgt.add_instruction(SwapGate(), _pair_props("swap"))
        tgt.add_instruction(iSwapGate(), _pair_props("iswap"))

        # --- 3-qubit gates: intra-patch, all-bulk triples only ---
        # ccx/ccz/cswap (and, by extension, mcx/mcy/mcz beyond a single
        # control) are only valid when every involved qubit is bulk and
        # shares the same patch -- see mcx()/cswap() above, which raise
        # otherwise.
        #
        # CCXGate/CCZGate and CSwapGate do NOT share a qubit-ordering
        # convention (verified directly against their gate definitions):
        # CCXGate puts its target on qubit index 2, with 0-1 as the two
        # (interchangeable) controls; CSwapGate puts its control on qubit
        # index 0, with 1-2 as the (interchangeable) swapped pair. They
        # need separately-ordered InstructionProperties dicts.
        bulk_by_patch = {}
        for q in range(n):
            hq = self._unpack(q)
            if len(hq) == 1:
                bulk_by_patch.setdefault(hq[0][0], []).append(q)

        ccx_props = {}
        cswap_props = {}
        for qubits_here in bulk_by_patch.values():
            for pivot in qubits_here:
                others = [q for q in qubits_here if q != pivot]
                for i in range(len(others)):
                    for j in range(len(others)):
                        if i == j:
                            continue
                        ccx_props[(others[i], others[j], pivot)] = InstructionProperties()
                        cswap_props[(pivot, others[i], others[j])] = InstructionProperties()
        if ccx_props:
            tgt.add_instruction(CCXGate(), ccx_props)
            tgt.add_instruction(CCZGate(), ccx_props)
        if cswap_props:
            tgt.add_instruction(CSwapGate(), cswap_props)

        # --- measure / reset: all qubits ---
        tgt.add_instruction(Measure(), {(q,): InstructionProperties() for q in range(n)})
        tgt.add_instruction(Reset(), {(q,): InstructionProperties() for q in range(n)})

        return tgt

    # --- Noise model -----------------------------------------------------
    #
    # Measured, not derived. Each coupling-map pair class was characterised
    # by Choi-state Pauli-twirled process tomography (Dan Strano and
    # Anthropic Claude, December 2026): each gate qubit is first entangled
    # with a reference qubit through an EXACT coupler (a same-simulator bulk
    # neighbour, or a same-wall seam partner; verified to give perfect Bell
    # pairs), the gate under test is applied, and the 15 non-trivial 4-qubit
    # stabilizers are measured. A Walsh-Hadamard transform of the resulting
    # Pauli eigenvalues gives the 2-qubit Pauli channel after the gate.
    # Product-state inputs do NOT show these errors (the replica that
    # received the real gate answers a direct readout); the channel is what
    # LATER gates and correlations see. Measured on a 6x6 torus with the
    # default options (long_range_columns=4, long_range_rows=4, crossbars,
    # boundary repetition code), 3 disjoint pairs per class, 1000 shots per
    # stabilizer; entries below 0.01 (sampling noise) were dropped and the
    # rest rescaled to the measured total. Pair-to-pair spread of the total
    # within a class was up to +-0.06 for bulk-to-seam pairs.
    #
    # Findings the tables encode:
    #  * Bulk-bulk pairs (always one simulator in the coupling map) and
    #    seam-seam pairs (including different walls sharing one simulator)
    #    are exact: no error.
    #  * Bulk-seam pairs carry the error, on the seam qubit. As a CONTROL
    #    the seam qubit keeps its Z basis and loses its X basis (mostly Z
    #    error, ~0.2). As a TARGET it takes an error of the gate's own type
    #    plus a depolarising remainder. swap/iswap leave the seam qubit
    #    close to depolarised (~0.35-0.39).
    #  * is_error_detection (with the repetition code on) only changes
    #    cy/cz/acy/acz (rewritten as an S/H-conjugated cx), swap and iswap;
    #    it has no effect on cx, and the ancillas it allocates are unused. The
    #    cz rewrite is a better decomposition, not detection: with it off, a
    #    bulk -> seam cz measured 0.34 (edge) and 0.50 (corner) instead of
    #    0.25 and 0.21 (one pair each). Those native-shadow tables were not completed, so the
    #    rewrite's tables are used in both settings (an underestimate for
    #    is_error_detection=False).
    #  * With is_boundary_repetition_code=False the channels are different
    #    and were only coarsely measured (cx/cz): a 2-qubit depolarising
    #    channel of the measured average strength is used there.
    #  * SDRP (set_sdrp) truncation was not characterised; the previous
    #    heuristic (2-qubit depolarising, 1 - (1 - sdrp/2)**shared_fraction)
    #    is retained for it, on every coupler.
    #
    # Keys: (gate, seam position, seam kind). seam position "b" means the
    # pair (a, b) is bulk -> seam; "a" means seam -> bulk. Seam kind "edge"
    # is a 3-replica seam qubit, "corner" a 5-replica one (2 and 4 replicas,
    # without crossbars, are mapped to edge and corner; not separately
    # characterised). Pauli labels are written (a, b): first character on
    # a, second on b.
    _SEAM_CHANNELS = {
        ("cx", "a", "corner"): {"ZI": 0.059, "YI": 0.051, "XI": 0.049, "ZX": 0.031, "XZ": 0.015, "YZ": 0.014, "IX": 0.01},
        ("cx", "a", "edge"): {"ZI": 0.213, "XI": 0.023, "ZX": 0.012},
        ("cx", "b", "corner"): {"IZ": 0.053, "IX": 0.049, "IY": 0.043, "ZX": 0.036, "ZI": 0.032, "YX": 0.009},
        ("cx", "b", "edge"): {"IX": 0.092, "ZX": 0.048, "IZ": 0.046, "IY": 0.035, "ZI": 0.03},
        ("cy", "a", "corner"): {"ZI": 0.085, "YI": 0.038, "XI": 0.029, "YX": 0.019, "ZY": 0.017, "IY": 0.01, "XZ": 0.009, "XX": 0.008},
        ("cy", "a", "edge"): {"ZI": 0.189, "XI": 0.024, "XZ": 0.014, "YI": 0.01, "ZY": 0.009},
        ("cy", "b", "corner"): {"IY": 0.066, "IZ": 0.053, "ZY": 0.042, "ZI": 0.039, "IX": 0.028},
        ("cy", "b", "edge"): {"IY": 0.086, "ZY": 0.052, "IZ": 0.047, "IX": 0.033, "ZI": 0.024},
        ("cz", "a", "corner"): {"ZI": 0.091, "ZZ": 0.031, "YI": 0.024, "XI": 0.023, "IZ": 0.017},
        ("cz", "a", "edge"): {"ZI": 0.209, "ZZ": 0.014, "YI": 0.012},
        ("cz", "b", "corner"): {"IZ": 0.093, "IY": 0.039, "ZI": 0.027, "ZZ": 0.02, "IX": 0.016, "YZ": 0.009, "XY": 0.007},
        ("cz", "b", "edge"): {"IZ": 0.106, "IY": 0.04, "IX": 0.032, "XX": 0.026, "ZZ": 0.016, "YX": 0.015, "XY": 0.008, "YY": 0.008},
        ("iswap", "a", "corner"): {"YI": 0.113, "XI": 0.109, "ZI": 0.071, "ZZ": 0.034},
        ("iswap", "a", "edge"): {"YI": 0.125, "XI": 0.12, "ZI": 0.111, "ZZ": 0.012},
        ("iswap", "b", "corner"): {"IY": 0.114, "IX": 0.11, "IZ": 0.062, "ZZ": 0.028, "ZX": 0.01, "XX": 0.009, "YY": 0.008},
        ("iswap", "b", "edge"): {"IY": 0.127, "IX": 0.114, "IZ": 0.081, "ZZ": 0.021},
        ("swap", "a", "corner"): {"YI": 0.129, "XI": 0.126, "ZI": 0.125},
        ("swap", "a", "edge"): {"YI": 0.127, "ZI": 0.127, "XI": 0.123},
        ("swap", "b", "corner"): {"IZ": 0.13, "IY": 0.128, "IX": 0.123},
        ("swap", "b", "edge"): {"IX": 0.13, "IY": 0.128, "IZ": 0.116, "ZY": 0.014},
    }

    # Calibration of the overall strength (same Dec 2026 study). The tables
    # above are the channel a bulk-seam gate leaves when the seam qubit is
    # already correlated with another seam qubit (the Choi references are
    # seam partners): the heaviest-error context. In whole-lattice random
    # Clifford circuits (36-qubit torus, defaults; 2-5 layers of random
    # 1-qubit Cliffords and a random matching of cx/cz couplers), measuring
    # the circuit's own low-weight output stabilizers U Z_q U^dagger on ACE:
    #  * ACE's errors are sparse and context-dependent: most stabilizers come
    #    out perfect (89% at 2 layers, 67% at 4) and a few fail badly. Circuits
    #    confined to one patch, or with a single seam qubit carrying
    #    information between two patches, were exact; errors need two or more
    #    seam qubits whose correlation crosses simulators after a bulk-seam
    #    gate. Mirror (U then U^dagger) circuits are always exact: the shadow
    #    operations undo themselves, so mirror benchmarks cannot see them.
    #  * A per-gate stochastic Pauli model can reproduce the AVERAGE decay but
    #    not which correlations fail. The strength matching ACE's mean
    #    stabilizer value was ~0.25 at 2-3 layers, ~0.32 at 4 and ~0.38 at 5
    #    (rising slowly with depth); the default below sits in that range.
    #    The previous model at x=y=0.25 matched the average about as well;
    #    at x=y=0.5 (the provider default) it overstated errors about 2x.
    NOISE_MODEL_STRENGTH = 0.3

    # Repetition code off: measured average total error (cx/cz), by seam kind.
    _SEAM_DEPOLARIZING_NO_REP = {"edge": 0.19, "corner": 0.56}

    def _coupler_channel(self, a, b, gate):
        """Measured 2-qubit Pauli channel {label_ab: probability} after gate
        on coupling-map pair (a, b), or {} for an exact coupler."""
        la = len(self.qubits[a])
        lb = len(self.qubits[b])
        if (la > 1) == (lb > 1):
            # bulk-bulk (one simulator) or seam-seam: exact
            return {}
        position = "a" if la > 1 else "b"
        n_rep = la if la > 1 else lb
        kind = "edge" if n_rep <= 3 else "corner"
        if not self.is_boundary_repetition_code:
            p = QrackAceBackend._SEAM_DEPOLARIZING_NO_REP[kind]
            labels = [x + y for x in "IXYZ" for y in "IXYZ" if x + y != "II"]
            return {lab: p / 15 for lab in labels}
        return dict(QrackAceBackend._SEAM_CHANNELS.get((gate, position, kind), {}))

    def _sdrp_error(self, a, b):
        if self._sdrp <= 0:
            return 0.0
        sa = {x[0] for x in self.qubits[a]}
        sb = {x[0] for x in self.qubits[b]}
        shared = len(sa & sb) / len(sa | sb)
        return 1.0 - (1.0 - self._sdrp / 2) ** shared

    def coupler_error(self, a, b, gate="cx", strength=None):
        """Total error probability of gate on coupling-map pair (a, b), from
        the same measured channels the noise model uses (for transpiler
        targets and routing)."""
        if strength is None:
            strength = QrackAceBackend.NOISE_MODEL_STRENGTH
        p = strength * sum(self._coupler_channel(a, b, gate).values())
        s = self._sdrp_error(a, b)
        return 1.0 - (1.0 - p) * (1.0 - s)

    def create_noise_model(self, x=None, y=None, strength=None):
        """Qiskit Aer NoiseModel for this backend's coupling map: the measured
        seam-coupler Pauli channels (see the tables above) on cx, cy, cz,
        swap and iswap, scaled by strength. Single-qubit gates, measurement,
        and couplers inside one simulator or between seam qubits are exact.

        strength scales every channel (default NOISE_MODEL_STRENGTH; see the
        note there: ACE's error per gate grows with circuit depth). x and y
        (the former infidelity and damping placeholders) are accepted for
        backward compatibility and ignored."""
        if strength is None:
            strength = QrackAceBackend.NOISE_MODEL_STRENGTH
        if not _IS_QISKIT_AER_AVAILABLE:
            raise RuntimeError(
                "Before trying to run_qiskit_circuit() with QrackAceBackend, you must install Qiskit Aer!"
            )
        noise_model = NoiseModel()
        for a, b in self.get_logical_coupling_map():
            s = self._sdrp_error(a, b)
            for gate in ("cx", "cy", "cz", "swap", "iswap"):
                channel = {lab: strength * p for lab, p in self._coupler_channel(a, b, gate).items()}
                err = None
                if channel:
                    p_id = max(0.0, 1.0 - sum(channel.values()))
                    # Qiskit labels are little-endian over qubits=[a, b]: the
                    # rightmost character acts on a.
                    terms = [(lab[1] + lab[0], p) for lab, p in channel.items()] + [("II", p_id)]
                    err = pauli_error(terms)
                if s > 0:
                    dep = depolarizing_error(s, 2)
                    err = dep if err is None else err.compose(dep)
                if err is not None:
                    noise_model.add_quantum_error(err, gate, [a, b])

        return noise_model
