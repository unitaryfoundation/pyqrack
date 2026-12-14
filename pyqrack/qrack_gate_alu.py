# (C) Daniel Strano and the Qrack contributors 2017-2026. All rights reserved.
#
# QrackGateAlu: gate-decomposition ALU for back ends that have no native ALU across patches.
#
# By (Anthropic) Claude and Dan Strano
#
# This mixin provides the QrackSimulator ALU API (add, sub, adds, subs, mul, div, muln, divn, pown, their
# multiply-controlled "mc" forms, lda, adc, sbc, hash), built only from X, H, CNOT, Toffoli, a phase gate, SWAP and
# Z-basis measurement. It is a port of the gate-decomposition QAlu defaults in Qrack's QInterface (see
# src/qinterface/arithmetic.cpp in Qrack), and matches QrackSimulator's results, including phase, on every input
# where QrackSimulator's operation is a unitary permutation (e.g. carry registers |0> where the native op assumes
# it, and out-of-place output registers |0>).
#
# A host class supplies the primitives below (it must have x(), h(), cx(), m(), swap() and num_qubits()), and can
# route a whole ALU call to a native implementation when it can do so exactly (see _alu_native()), which lets
# intra-patch calls benefit from Qrack's C++ ALU override hierarchy.
#
# Multiply-controlled X gates are first offered to the host (_alu_mcx_native(): e.g. when every qubit shares a
# patch). Otherwise they are lowered to Toffolis using idle qubits as "dirty" (borrowed, restored) ancillas
# (Barenco et al., Lemmas 7.2 and 7.3, quant-ph/9503016), or, when every qubit is in use, with an ancilla-free
# recursion through controlled phase gates.
#
# Out-of-place modular arithmetic (muln, divn, mcmuln, mcdivn) needs one clean |0> ancilla, and pown/mcpown need
# w + 1 of them, for w = bit width of (modulus - 1). Output-register bits above bit w are always |0> in the domain,
# so they are used first; past those, pass clean qubits in "ancilla". Without enough, these methods fall back to a
# lookup table (O(2^n) gates in the input width n).
#
# Use of this source code is governed by an MIT-style license that can be
# found in the LICENSE file or at https://opensource.org/licenses/MIT.

import contextlib
import math


class QrackGateAlu:
    """Mixin: QrackSimulator's ALU API, by gate decomposition (see module docstring)."""

    # Which positional arguments of each QrackSimulator ALU method are qubits (lists, or single qubits)
    _ALU_QUBIT_ARGS = {
        "add": (1,), "sub": (1,), "adds": (1, 2), "subs": (1, 2), "mcadd": (1, 2), "mcsub": (1, 2),
        "mul": (1, 2), "div": (1, 2), "mcmul": (1, 2, 3), "mcdiv": (1, 2, 3),
        "muln": (2, 3), "divn": (2, 3), "pown": (2, 3),
        "mcmuln": (1, 3, 4), "mcdivn": (1, 3, 4), "mcpown": (1, 3, 4),
        "lda": (0, 1), "adc": (0, 1, 2), "sbc": (0, 1, 2), "hash": (0,),
    }

    @classmethod
    def _alu_remap(cls, method, args, qubit_map):
        """args with every qubit argument passed through qubit_map (for routing to a native simulator)."""
        out = list(args)
        for i in cls._ALU_QUBIT_ARGS[method]:
            out[i] = [qubit_map(x) for x in out[i]] if isinstance(out[i], (list, tuple)) else qubit_map(out[i])
        return out

    # --- host hooks (override as needed) ----------------------------------------------------------------------

    def _alu_native(self, method, qubits, args):
        """Run QrackSimulator-style ALU call `method`(*args) natively and return True, if every qubit in
        `qubits` allows that exactly (e.g. all in one patch); _alu_remap() translates the qubit arguments.
        ("ancilla" qubits are not part of `qubits`: a native call needs none.) The default never does."""
        return False

    def _alu_mcx_native(self, c, t):
        """Apply X to t controlled on all of c natively and return True, if possible. The default never does."""
        return False

    def _alu_patch_of(self, q):
        """Patch (or other locality group) of qubit q, to prefer nearby qubits as dirty ancillas."""
        return None

    def _alu_context(self):
        """Context to run each whole ALU call in (e.g. deferred truncation)."""
        return contextlib.nullcontext()

    def _alu_phase(self, theta, q):
        """Apply diag(1, exp(i theta)) to q."""
        raise NotImplementedError("QrackGateAlu host must implement _alu_phase().")

    def _alu_ccx(self, c1, c2, t):
        """Toffoli. (Default: the host's ccx().)"""
        self.ccx(c1, c2, t)

    # --- gate lowering ------------------------------------------------------------------------------------------

    def _alu_dirty_pool(self, busy, t):
        """Qubits not in `busy`, nearest to t's patch first."""
        tp = self._alu_patch_of(t)
        pool = [q for q in range(self.num_qubits()) if q not in busy]
        if tp is not None:
            pool.sort(key=lambda q: self._alu_patch_of(q) != tp)
        return pool

    def _alu_cphase(self, theta, c, t):
        half = theta / 2
        self._alu_phase(half, c)
        self._alu_phase(half, t)
        self.cx(c, t)
        self._alu_phase(-half, t)
        self.cx(c, t)

    def _alu_mcphase(self, theta, c, t):
        """diag(1, exp(i theta)) on t, controlled on all of c, without ancillas."""
        c = list(c)
        if not c:
            self._alu_phase(theta, t)
            return
        if len(c) == 1:
            self._alu_cphase(theta, c[0], t)
            return
        # With L = last control and R = AND(rest): theta/2 (L + R - (L xor R)) = theta L R
        last, rest = c[-1], c[:-1]
        self._alu_cphase(theta / 2, last, t)
        self._alu_mcx(rest, last)
        self._alu_cphase(-theta / 2, last, t)
        self._alu_mcx(rest, last)
        self._alu_mcphase(theta / 2, rest, t)

    def _alu_mcx_dirty(self, c, t, a):
        # Barenco Lemma 7.2: m controls, m - 2 dirty ancillas (restored), 4(m - 2) Toffolis
        m = len(c)

        def ladder():
            self._alu_ccx(c[m - 1], a[m - 3], t)
            for j in range(m - 3, 0, -1):
                self._alu_ccx(c[j + 1], a[j - 1], a[j])
            self._alu_ccx(c[0], c[1], a[0])
            for j in range(1, m - 2):
                self._alu_ccx(c[j + 1], a[j - 1], a[j])

        ladder()
        ladder()

    def _alu_mcx(self, c, t, pool=None):
        """X on t, controlled on all of c."""
        c = list(c)
        m = len(c)
        if m == 0:
            self.x(t)
            return
        if self._alu_mcx_native(c, t):
            return
        if m == 1:
            self.cx(c[0], t)
            return
        if m == 2:
            self._alu_ccx(c[0], c[1], t)
            return

        if pool is None or len(pool) < (m - 2):
            pool = self._alu_dirty_pool(set(c) | {t}, t)
        if len(pool) >= (m - 2):
            self._alu_mcx_dirty(c, t, pool[: m - 2])
            return
        if pool:
            # Barenco Lemma 7.3: split the controls around one dirty qubit b; each half borrows the other's qubits.
            b = pool[0]
            k = (m + 1) // 2
            c1, c2 = c[:k], c[k:]
            for _ in range(2):
                self._alu_mcx(c1, b, pool=c2 + [t])
                self._alu_mcx(c2 + [b], t, pool=c1)
            return

        # Every qubit is in use: ancilla-free, X = H Z H, with Z = diag(1, -1) as a multiply-controlled phase.
        self.h(t)
        self._alu_mcphase(math.pi, c, t)
        self.h(t)

    def _alu_ucx(self, c, t, perm=None):
        """X on t, conditioned on controls c matching perm (bit i: required value of c[i]; None: all 1)."""
        c = list(c)
        if perm is None:
            perm = (1 << len(c)) - 1
        flips = [c[i] for i in range(len(c)) if not ((perm >> i) & 1)]
        for q in flips:
            self.x(q)
        self._alu_mcx(c, t)
        for q in flips:
            self.x(q)

    def _alu_ucz(self, c, perm):
        """Phase -1 when the qubits c match perm."""
        c = list(c)
        flips = [c[i] for i in range(len(c)) if not ((perm >> i) & 1)]
        for q in flips:
            self.x(q)
        t = c[-1]
        self.h(t)
        self._alu_mcx(c[:-1], t)
        self.h(t)
        for q in flips:
            self.x(q)

    def _alu_cswap(self, c, a, b):
        if not c:
            self.swap(a, b)
            return
        self.cx(b, a)
        self._alu_mcx(list(c) + [a], b)
        self.cx(b, a)

    def _alu_set_reg(self, bits, value):
        # (As QInterface::SetReg(): measure, then flip.)
        for i, q in enumerate(bits):
            if bool(self.m(q)) != bool((value >> i) & 1):
                self.x(q)

    # --- arithmetic building blocks (ports of QInterface's UC* helpers) ---------------------------------------

    def _alu_add_const(self, a, bits, controls=(), perm=None):
        """Add classical a to register bits (mod 2^len(bits)), conditioned on controls matching perm."""
        n = len(bits)
        a &= (1 << n) - 1
        if not a:
            return
        controls = list(controls)
        nc = len(controls)
        if perm is None:
            perm = (1 << nc) - 1
        for i in range(n):
            if not ((a >> i) & 1):
                continue
            # Add 2^i, rippling the carry from the top down so each condition reads not-yet-incremented bits
            for k in range(n - 1, i, -1):
                self._alu_ucx(controls + bits[i:k], bits[k], perm | (((1 << (k - i)) - 1) << nc))
            self._alu_ucx(controls, bits[i], perm)

    def _alu_modn_add_const(self, a, modn, bits, flag, controls=(), perm=None):
        """Add classical a to bits modulo modn (Beauregard style). Needs register < modn <= 2^len(bits), flag |0>."""
        n = len(bits)
        c = a % modn
        if not c:
            return
        controls = list(controls)
        if perm is None:
            perm = (1 << len(controls)) - 1
        length_power = 1 << n
        ext = list(bits) + [flag]
        # (y, 0) -> (y + c - N mod 2^n, [y + c >= N])
        self._alu_add_const(length_power - (modn - c), ext, controls, perm)
        # If y + c < N, add N back (the flag is a 0-polarity control).
        self._alu_add_const(modn, bits, controls + [flag], perm)
        # Now r = (y + c) mod N and flag == [r < c]. Adding 2^n - c to (r, flag) XORs flag with [r >= c] -> 1.
        self._alu_add_const(length_power - c, ext, controls, perm)
        self._alu_ucx(controls, flag, perm)
        self._alu_add_const(c, bits, controls, perm)

    def _alu_phase_flip_if_less(self, g, bits, controls=(), perm=None):
        n = len(bits)
        controls = list(controls)
        nc = len(controls)
        if perm is None:
            perm = (1 << nc) - 1
        if g >= (1 << n):
            if not nc:
                # Global phase -1 (X Z X Z == -I)
                for _ in range(2):
                    self.x(bits[0])
                    self._alu_phase(math.pi, bits[0])
                return
            self._alu_ucz(controls, perm)
            return
        # x < g iff, for exactly one k with g_k = 1, x agrees with g above k and has bit k clear.
        for k in range(n):
            if not ((g >> k) & 1):
                continue
            c = controls + bits[k + 1 :] + [bits[k]]
            p = perm | ((g >> (k + 1)) << nc)
            self._alu_ucz(c, p)

    def _alu_signed_overflow_flip(self, a, bits, overflow):
        # Signed overflow (Qrack's isOverflowAdd()) is one unsigned interval of x: [2^(n-1) - a, 2^(n-1)) for
        # nonnegative a, [2^(n-1), 3 * 2^(n-1) - a) for negative a. Flip there, if the overflow qubit is set.
        n = len(bits)
        sign = 1 << (n - 1)
        if a & sign:
            lo, hi = sign, 3 * sign - a
        else:
            lo, hi = sign - a, sign
        self._alu_phase_flip_if_less(hi, bits, [overflow])
        self._alu_phase_flip_if_less(lo, bits, [overflow])

    def _alu_swap_perms(self, p1, p2, bits):
        diff = p1 ^ p2
        if not diff:
            return
        n = len(bits)
        pivot = (diff & -diff).bit_length() - 1
        others = [q for q in range(pivot + 1, n) if (diff >> q) & 1]
        for q in others:
            self.cx(bits[pivot], bits[q])
        mapped = (p1 ^ diff) if ((p1 >> pivot) & 1) else p1
        c, p = [], 0
        for j in range(n):
            if j == pivot:
                continue
            if (mapped >> j) & 1:
                p |= 1 << len(c)
            c.append(bits[j])
        self._alu_ucx(c, bits[pivot], p)
        for q in others:
            self.cx(bits[pivot], bits[q])

    def _alu_rotate_bits(self, shift, bits, controls=()):
        """Bit i -> bit (i + shift) % n, conditioned on controls."""
        n = len(bits)
        if not n:
            return
        shift %= n
        if not shift:
            return

        def reverse(lo, hi):
            while lo + 1 < hi:
                hi -= 1
                self._alu_cswap(controls, bits[lo], bits[hi])
                lo += 1

        reverse(0, n)
        reverse(0, shift)
        reverse(shift, n)

    def _alu_lookup_xor(self, fn, in_bits, out_bits, controls=()):
        """out ^= fn(x), conditioned on the input register equaling x (and the controls): a lookup table."""
        controls = list(controls)
        nc = len(controls)
        c = controls + list(in_bits)
        for x in range(1 << len(in_bits)):
            v = fn(x)
            p = ((1 << nc) - 1) | (x << nc)
            for j, q in enumerate(out_bits):
                if (v >> j) & 1:
                    self._alu_ucx(c, q, p)

    # --- drivers (ports of QInterface's CMULDIVGates, CMULModNOutGates, CPOWModNOut) ----------------------

    def _alu_muldiv(self, a, q, o, controls, inverse):
        # (q, o) as one 2n-bit register holding x < 2^n: with a = 2^k * odd, shift left by k (a rotation, since
        # the high bits are clear), then multiply in place by the odd part (see Qrack QInterface::CMULDIVGates).
        n = len(q)
        m = n << 1
        mask = (1 << m) - 1
        a &= mask
        if not a:
            return
        reg = list(q) + list(o)
        k = (a & -a).bit_length() - 1
        o_min_1 = (a >> k) - 1
        top = min(n + k, m)
        controls = list(controls)
        if not inverse:
            self._alu_rotate_bits(k, reg, controls)
            for i in range(top - 1, k - 1, -1):
                c = (o_min_1 << i) & mask
                if c:
                    self._alu_add_const(c, reg, controls + [reg[i]])
        else:
            for i in range(k, top):
                c = (o_min_1 << i) & mask
                if c:
                    self._alu_add_const(((1 << m) - c) & mask, reg, controls + [reg[i]])
            self._alu_rotate_bits(m - (k % m), reg, controls)

    @staticmethod
    def _alu_check_modn(modn, o):
        if modn <= 0:
            raise ValueError("Modulus must be positive.")
        if modn > (1 << len(o)):
            raise ValueError("Modulus does not fit in the output register.")
        return max(1, (modn - 1).bit_length())

    def _alu_muln_gates(self, a, modn, q, o, controls, inverse, ancilla):
        w = self._alu_check_modn(modn, o)
        if not (a % modn):
            return
        q, o, controls = list(q), list(o), list(controls)
        free = o[w:] + list(ancilla or [])
        if not free:
            # (XOR is its own inverse, so this serves both directions.)
            self._alu_lookup_xor(lambda x: (x * a) % modn, q, o, controls)
            return
        work, flag = o[:w], free[0]
        n = len(q)
        for j in range(n):
            i = (n - 1 - j) if inverse else j
            c = (a << i) % modn
            if inverse:
                c = (modn - c) % modn
            self._alu_modn_add_const(c, modn, work, flag, controls + [q[i]])

    def _alu_pown_gates(self, base, modn, q, o, controls, ancilla):
        # Assumes the output register is |0>, as QrackSimulator does.
        w = self._alu_check_modn(modn, o)
        if modn == 1:
            return
        q, o, controls = list(q), list(o), list(controls)
        b = base % modn
        free = o[w:] + list(ancilla or [])
        if (math.gcd(b, modn) != 1) or (len(free) < (w + 1)):
            # No reversible in-place multiply by a non-unit (or not enough clean qubits): lookup table
            self._alu_lookup_xor(lambda x: pow(b, x, modn), q, o, controls)
            return
        work, scratch, flag = o[:w], free[:w], free[w]
        # out = 1, then multiply out in place by c_i = base^(2^i) mod N, controlled on input bit i:
        # scratch += out * c_i, swap, then scratch -= out * c_i^-1.
        self._alu_ucx(controls, work[0])
        c = b
        for i in range(len(q)):
            if c != 1:
                c_inv = pow(c, -1, modn)
                ctrl = controls + [q[i]]
                for j in range(w):
                    self._alu_modn_add_const((c << j) % modn, modn, scratch, flag, ctrl + [work[j]])
                for j in range(w):
                    self._alu_cswap(ctrl, work[j], scratch[j])
                for j in range(w):
                    d = (c_inv << j) % modn
                    self._alu_modn_add_const((modn - d) % modn, modn, scratch, flag, ctrl + [work[j]])
            c = (c * c) % modn

    def _alu_indexed_add(self, s, qi, qv, t, subtract):
        # As QrackSimulator: the carry is measured for its input value, then cleared. (For subtraction, a set
        # carry means "no borrow," 6502-style.)
        carry = bool(self.m(s))
        if carry:
            self.x(s)
        carry_in = (not carry) if subtract else carry
        n = len(qv)
        length_power = 1 << n
        ext_mask = (1 << (n + 1)) - 1
        ext = list(qv) + [s]
        for x in range(1 << len(qi)):
            tot = t[x] + (1 if carry_in else 0)
            k = ((3 * length_power - tot) if subtract else tot) & ext_mask
            self._alu_add_const(k, ext, qi, x)

    # --- public API (QrackSimulator's signatures, plus "ancilla" on the modular methods) ---------------------

    def _alu_run(self, method, qubits, args, fn):
        if self._alu_native(method, qubits, args):
            return
        with self._alu_context():
            fn()

    def add(self, a, q):
        """Add classical integer a to register q (little-endian)."""
        q = list(q)
        self._alu_run("add", q, (a, q), lambda: self._alu_add_const(a, q))

    def sub(self, a, q):
        """Subtract classical integer a from register q."""
        q = list(q)
        self._alu_run("sub", q, (a, q), lambda: self._alu_add_const(-a % (1 << len(q)), q))

    def adds(self, a, s, q):
        """Signed add: flips phase on signed overflow, if the overflow qubit s is set (s is not changed)."""
        q = list(q)

        def fn():
            v = a & ((1 << len(q)) - 1)
            if not v:
                return
            self._alu_signed_overflow_flip(v, q, s)
            self._alu_add_const(v, q)

        self._alu_run("adds", q + [s], (a, s, q), fn)

    def subs(self, a, s, q):
        """Signed subtract: flips phase on signed overflow, if the overflow qubit s is set."""
        q = list(q)

        def fn():
            v = -a % (1 << len(q))
            if not v:
                return
            self._alu_signed_overflow_flip(v, q, s)
            self._alu_add_const(v, q)

        self._alu_run("subs", q + [s], (a, s, q), fn)

    def mcadd(self, a, c, q):
        """Add a to register q, controlled on all of c."""
        c, q = list(c), list(q)
        self._alu_run("mcadd", c + q, (a, c, q), lambda: self._alu_add_const(a, q, c))

    def mcsub(self, a, c, q):
        """Subtract a from register q, controlled on all of c."""
        c, q = list(c), list(q)
        self._alu_run("mcsub", c + q, (a, c, q), lambda: self._alu_add_const(-a % (1 << len(q)), q, c))

    def _alu_check_lengths(self, q, o):
        if len(q) != len(o):
            raise RuntimeError("Lengths of list parameters are mismatched.")

    def mul(self, a, q, o):
        """Multiply register q by a, with carry register o (reset to |0> first, by measurement)."""
        self.mcmul(a, [], q, o)

    def div(self, a, q, o):
        """Inverse of mul()."""
        self.mcdiv(a, [], q, o)

    def mcmul(self, a, c, q, o):
        """Controlled mul(). (As QrackSimulator, the carry register is reset unconditionally.)"""
        c, q, o = list(c), list(q), list(o)
        self._alu_check_lengths(q, o)

        def fn():
            self._alu_set_reg(o, 0)
            if a == 0:
                self._alu_set_reg(q, 0)
                return
            if a == 1:
                return
            self._alu_muldiv(a, q, o, c, False)

        if c:
            self._alu_run("mcmul", c + q + o, (a, c, q, o), fn)
        else:
            self._alu_run("mul", q + o, (a, q, o), fn)

    def mcdiv(self, a, c, q, o):
        """Controlled div()."""
        c, q, o = list(c), list(q), list(o)
        self._alu_check_lengths(q, o)
        if a == 0:
            raise ZeroDivisionError("div() by zero")

        def fn():
            if a != 1:
                self._alu_muldiv(a, q, o, c, True)

        if c:
            self._alu_run("mcdiv", c + q + o, (a, c, q, o), fn)
        else:
            self._alu_run("div", q + o, (a, q, o), fn)

    def muln(self, a, m, q, o, ancilla=None):
        """o = (q * a) mod m, out of place (o is reset to |0> first, by measurement). See module docstring for
        "ancilla"."""
        self.mcmuln(a, [], m, q, o, ancilla)

    def divn(self, a, m, q, o, ancilla=None):
        """Inverse of muln()."""
        self.mcdivn(a, [], m, q, o, ancilla)

    def mcmuln(self, a, c, m, q, o, ancilla=None):
        """Controlled muln(). (As QrackSimulator, o is reset unconditionally.)"""
        c, q, o = list(c), list(q), list(o)
        self._alu_check_lengths(q, o)

        def fn():
            self._alu_set_reg(o, 0)
            self._alu_muln_gates(a, m, q, o, c, False, ancilla)

        if c:
            self._alu_run("mcmuln", c + q + o, (a, c, m, q, o), fn)
        else:
            self._alu_run("muln", q + o, (a, m, q, o), fn)

    def mcdivn(self, a, c, m, q, o, ancilla=None):
        """Controlled divn()."""
        c, q, o = list(c), list(q), list(o)
        self._alu_check_lengths(q, o)
        fn = lambda: self._alu_muln_gates(a, m, q, o, c, True, ancilla)
        if c:
            self._alu_run("mcdivn", c + q + o, (a, c, m, q, o), fn)
        else:
            self._alu_run("divn", q + o, (a, m, q, o), fn)

    def pown(self, a, m, q, o, ancilla=None):
        """o = a^q mod m, out of place (o must be |0>). See module docstring for "ancilla"."""
        q, o = list(q), list(o)
        self._alu_check_lengths(q, o)

        def fn():
            if a == 1:
                # (QrackSimulator's special case)
                self._alu_set_reg(o, 1)
                return
            self._alu_pown_gates(a, m, q, o, [], ancilla)

        self._alu_run("pown", q + o, (a, m, q, o), fn)

    def mcpown(self, a, c, m, q, o, ancilla=None):
        """Controlled pown()."""
        c, q, o = list(c), list(q), list(o)
        self._alu_check_lengths(q, o)
        if not c:
            self.pown(a, m, q, o, ancilla)
            return
        self._alu_run("mcpown", c + q + o, (a, c, m, q, o), lambda: self._alu_pown_gates(a, m, q, o, c, ancilla))

    def lda(self, qi, qv, t):
        """qv = t[qi] (qv is reset to |0> first, by measurement); len(t) == 2 ** len(qi)."""
        qi, qv = list(qi), list(qv)

        def fn():
            self._alu_set_reg(qv, 0)
            mask = (1 << len(qv)) - 1
            self._alu_lookup_xor(lambda x: t[x] & mask, qi, qv)

        self._alu_run("lda", qi + qv, (qi, qv, t), fn)

    def adc(self, s, qi, qv, t):
        """qv += t[qi] + carry, with carry qubit s (measured for its input value first)."""
        qi, qv = list(qi), list(qv)
        self._alu_run("adc", [s] + qi + qv, (s, qi, qv, t), lambda: self._alu_indexed_add(s, qi, qv, t, False))

    def sbc(self, s, qi, qv, t):
        """qv -= t[qi] + borrow, with carry qubit s (6502 convention: a set carry means no borrow)."""
        qi, qv = list(qi), list(qv)
        self._alu_run("sbc", [s] + qi + qv, (s, qi, qv, t), lambda: self._alu_indexed_add(s, qi, qv, t, True))

    def hash(self, q, t):
        """q = t[q]; t must be a permutation of range(2 ** len(q))."""
        q = list(q)
        n = len(q)
        mask = (1 << n) - 1
        image = [t[x] & mask for x in range(1 << n)]
        if len(set(image)) != len(image):
            raise ValueError("hash() table is not a permutation, so hash() is not unitary.")

        def fn():
            done = [False] * len(image)
            for x in range(len(image)):
                if done[x]:
                    continue
                cycle = []
                y = x
                while not done[y]:
                    done[y] = True
                    cycle.append(y)
                    y = image[y]
                # (c0 c1 ... cm) == (c0 cm) ... (c0 c1), applied right to left
                for j in range(1, len(cycle)):
                    self._alu_swap_perms(cycle[0], cycle[j], q)

        self._alu_run("hash", q, (q, t), fn)
