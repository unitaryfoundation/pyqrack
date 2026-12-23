# (C) Daniel Strano and the Qrack contributors 2017-2026. All rights reserved.
#
# Use of this source code is governed by an MIT-style license that can be
# found in the LICENSE file or at https://opensource.org/licenses/MIT.
#
# QrackAceLiveBackend (prototype): ACE patches, with coherent seams.
#
# By (Anthropic) Claude and Dan Strano
#
# Same patch geometry as QrackAceBackend. The difference is what a replica means. Here, replicas are not
# clones to be reconciled: the logical state is the product of the patch states, PROJECTED onto agreement
# of all replicas. Then, with c a control in patch A and t a target in patch B, CX(c, t) is exact as:
#
#   1. Take a spare qubit of B in |+>, and declare it a replica of c. (Agreement with |+> is the identity,
#      up to scale, so this is exact for ANY state of c, entangled or not. Nothing is read out of c.)
#   2. Apply a real CX, in B, from that replica to t.
#
# The replica stays "live" for as long as c only sees gates that are diagonal or anti-diagonal in Z, so
# further couplers from c into B cost nothing. Any other gate on c first "closes" the replica: its value is
# copied (CX) to a spare qubit of A, and the pair is a bond, whose value is summed over coherently.
#
# There are no shadow gates. Nothing leaves a patch simulator except probabilities and Pauli expectation
# values: the overlap across a seam is a sum, over the 4^b Pauli strings of its b bond qubits, of products of
# the expectation values on either side. (These come from the bond
# qubits' joint probabilities, in each of 3^b measurement bases.)
#
# If a patch holds more than `max_bonds` replica/bond qubits, the Pauli string on the bond that is closest
# to deterministic is projected (in both patches) to free one qubit. This is lossless if the string is
# exactly deterministic, and otherwise it is where approximation enters. max_bonds=0 allows no coherence
# to stay on a seam; enough bonds are exact.

import itertools
import math
import random

import numpy as np

from .pauli import Pauli
from .qrack_simulator import QrackSimulator

_SQ = 1 / math.sqrt(2)
_X = [0, 1, 1, 0]
_Y = [0, -1j, 1j, 0]
_Z = [1, 0, 0, -1]
_P = (Pauli.PauliI, Pauli.PauliX, Pauli.PauliY, Pauli.PauliZ)
# [k, k', Pauli]: |k'><k| in the Pauli basis
_E = np.zeros((2, 2, 4), dtype=complex)
_E[0, 0] = [0.5, 0, 0, 0.5]
_E[1, 1] = [0.5, 0, 0, -0.5]
_E[1, 0] = [0, 0.5, 0.5j, 0]
_E[0, 1] = [0, 0.5, -0.5j, 0]
# [k, (I, Z)]: |k><k|
_D = np.array([[0.5, 0.5], [0.5, -0.5]], dtype=complex)
_PM = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]


class QrackAceLiveBackend:
    """ACE patch geometry, with live (coherent) replicas across seams (see module comments).

    Args:
        qubit_count: number of logical qubits
        long_range_columns, long_range_rows: bulk columns (rows) between seams, as for QrackAceBackend
        max_bonds: replica/bond qubits allowed per patch, between gates
        truncation: "greedy" (keep the likelier outcome) or "born" (sample the outcome)
        Other keyword arguments go to QrackSimulator.
    """

    _SLACK = 3
    _TOL = 1e-5

    def __init__(self, qubit_count=1, long_range_columns=4, long_range_rows=4, max_bonds=4,
                 truncation="greedy", row_length=None, to_clone=None, **sim_kwargs):
        if to_clone is not None:
            for k in ("n", "row_length", "max_bonds", "truncation", "truncations", "peak_bonds", "_next"):
                setattr(self, k, getattr(to_clone, k))
            self.sim = [s.clone() for s in to_clone.sim]
            self.loc = list(to_clone.loc)
            self.spare = [list(s) for s in to_clone.spare]
            self.live = {q: dict(d) for q, d in to_clone.live.items()}
            self.bonds = {b: dict(d) for b, d in to_clone.bonds.items()}
            self._version = list(to_clone._version)
            self._cache = dict(to_clone._cache)
            return
        if truncation not in ("greedy", "born"):
            raise ValueError("truncation must be 'greedy' or 'born'")
        self.n = qubit_count
        if row_length is None:
            col_length = max(1, int(math.sqrt(qubit_count)))
            while qubit_count % col_length:
                col_length -= 1
            row_length = qubit_count // col_length
        self.row_length = row_length
        col_length = (qubit_count + row_length - 1) // row_length
        self.max_bonds = max_bonds
        self.truncation = truncation
        self.truncations = 0
        self.peak_bonds = 0
        self._next = 0

        def patch(i, length, bulk):
            # A seam is the last row (column) of its patch, as in QrackAceBackend without the torus.
            if (length < 3) or ((bulk + 1) >= length):
                return 0
            return i // (bulk + 1)

        cols = patch(row_length - 1, row_length, long_range_columns) + 1
        width = {}
        self.loc = []
        for q in range(qubit_count):
            r, c = divmod(q, row_length)
            s = patch(r, col_length, long_range_rows) * cols + patch(c, row_length, long_range_columns)
            self.loc.append((s, width.setdefault(s, 0)))
            width[s] += 1
        extra = max_bonds + self._SLACK
        self.sim = [QrackSimulator(width[s] + extra, **sim_kwargs) for s in range(len(width))]
        self.spare = [list(range(width[s] + extra - 1, width[s] - 1, -1)) for s in range(len(width))]
        self.live = {}   # logical qubit -> {patch: replica index}, not counting its home
        self.bonds = {}  # bond id -> {patch: index}
        self._version = [0] * len(width)
        self._cache = {}

    def clone(self):
        return QrackAceLiveBackend(to_clone=self)

    def num_qubits(self):
        return self.n

    # Bookkeeping

    def _touch(self, s):
        self._version[s] += 1

    def _take(self, s):
        if not self.spare[s]:
            raise RuntimeError("QrackAceLiveBackend ran out of spare qubits in a patch.")
        return self.spare[s].pop()

    def _drop(self, s, i, value):
        # Free a spare qubit that is in the eigenstate |value>
        if value:
            self.sim[s].x(i)
        self.spare[s].append(i)

    def _used(self, s):
        return sum(s in d for d in self.live.values()) + sum(s in d for d in self.bonds.values())

    def _at(self, q, s):
        # Index of a replica of logical qubit q in patch s, or None
        if self.loc[q][0] == s:
            return self.loc[q][1]
        return self.live.get(q, {}).get(s)

    def _reach(self, q, s):
        # Live replica of q in patch s
        i = self._at(q, s)
        if i is None:
            i = self._take(s)
            self.sim[s].h(i)
            self._touch(s)
            self.live.setdefault(q, {})[s] = i
        return i

    def _close(self, q):
        # Turn the live replicas of q (if any) into a bond, so that q can take any gate.
        d = self.live.pop(q, None)
        if not d:
            return
        s, i = self.loc[q]
        e = self._take(s)
        self.sim[s].mcx([i], e)
        self._touch(s)
        d[s] = e
        self.bonds[self._next] = d
        self._next += 1

    # Contraction

    def _tensor(self, s, z):
        # Patch s, as a tensor over its bond (k, k') and live replica (k) indices, with Pauli Z inserted on
        # its qubits in z.
        legs = [("b", b, d[s]) for b, d in self.bonds.items() if s in d]
        legs += [("l", q, self._at(q, s)) for q in self.live if self._at(q, s) is not None]
        labels = tuple(x[:2] for x in legs)
        key = (s, z)
        hit = self._cache.get(key)
        if hit and (hit[0] == self._version[s]) and (hit[1] == labels):
            return labels, hit[2]
        # One joint distribution per choice of X, Y, or Z on each bond qubit gives every Pauli string at once.
        t = np.zeros([4 if x[0] == "b" else 2 for x in legs], dtype=complex)
        qs = [x[2] for x in legs]
        extra = [i for i in z if i not in qs]
        flip = [i in z for i in qs]
        n_l = len(qs)
        qs += extra
        bonds = [j for j, x in enumerate(legs) if x[0] == "b"]
        for basis in itertools.product((1, 2, 3), repeat=len(bonds)):
            sim = self.sim[s].clone() if any(b != 3 for b in basis) else self.sim[s]
            for j, b in zip(bonds, basis):
                if b == 2:
                    sim.adjs(qs[j])
                if b != 3:
                    sim.h(qs[j])
            # (prob_perm() per outcome is much faster than one prob_all() or pauli_expectation(), as of 2.34.2.)
            pr = np.array([sim.prob_perm(qs, list(w)) if qs else 1.0
                           for w in itertools.product((False, True), repeat=len(qs))]).reshape([2] * len(qs))
            for j in range(len(qs)):
                # Axis j: total and difference, i.e., I and Z
                pr = np.stack([pr.sum(axis=j), pr.take(0, axis=j) - pr.take(1, axis=j)], axis=j)
            for _ in extra:
                pr = pr[..., 1]
            for j in range(n_l):
                if flip[j]:
                    pr = np.flip(pr, axis=j)
            for w in itertools.product((0, 1), repeat=n_l):
                x = list(w)
                for j, b in zip(bonds, basis):
                    x[j] = b if w[j] else 0
                t[tuple(x)] = pr[w]
        # To (k, k') per bond, and k per live replica. Each step moves one leg to the back.
        for kind, _, _ in legs:
            t = np.tensordot(t, _E if kind == "b" else _D, axes=(0, 2 if kind == "b" else 1))
        self._cache[key] = (self._version[s], labels, t)
        return labels, t

    def _network(self, z=(), skip=None):
        ids = {}
        ops = []
        for s in range(len(self.sim)):
            if s == skip:
                continue
            zs = frozenset(self.loc[q][1] for q in z if self.loc[q][0] == s)
            labels, t = self._tensor(s, zs)
            ops += [t, self._subs(labels, ids)]
        return ops, ids

    @staticmethod
    def _subs(labels, ids):
        out = []
        for kind, x in labels:
            for side in ((0, 1) if kind == "b" else (0,)):
                out.append(ids.setdefault((kind, x, side), len(ids)))
        return out

    def _overlap(self, z=()):
        ops, _ = self._network(z)
        return np.einsum(*ops, [], optimize="greedy").real

    # Truncation

    def _reduce(self):
        for s in range(len(self.sim)):
            u = self._used(s)
            self.peak_bonds = max(self.peak_bonds, u)
            while self._used(s) > self.max_bonds:
                if not self._reclaim():
                    self._truncate(s)

    def _bloch(self, s, i):
        return [self.sim[s].pauli_expectation([i], [p]) for p in _P[1:]]

    def _reclaim(self):
        # Free every replica/bond that has a separable end, for 3 expectation values per end. This is the
        # test of QUnit::TrySeparate(): on-shell 3-axis marginals, for any direction on the Bloch sphere.
        # Unlike a relay of the separable state, this is lossless: if one end is in the state |v>, then the
        # sum over bond values just projects the other end onto |v*>, which carries v across.
        done = False
        for q in list(self.live):
            if (len(self.live[q]) == 1) and self.spare[self.loc[q][0]]:
                ((s, i),) = self.live[q].items()
                if self._on_shell(self._bloch(s, i)):
                    self._close(q)
        for b, d in list(self.bonds.items()):
            if len(d) != 2:
                continue
            for s, i in d.items():
                v = self._bloch(s, i)
                if self._on_shell(v):
                    ((p, j),) = [x for x in d.items() if x[0] != s]
                    self._absorb(v, s, i, p, j)
                    del self.bonds[b]
                    done = True
                    break
        return done

    def _on_shell(self, v):
        return (1.0 - math.sqrt(sum(x * x for x in v))) <= self._TOL

    def _absorb(self, v, s, i, p, j):
        # Rotate |v> to |0> on one end, by U, and apply U* to the other end. Then, both ends are |0>.
        th = math.atan2(math.hypot(v[0], v[1]), v[2])
        ph = math.atan2(v[1], v[0])
        c, k = math.cos(th / 2), math.sin(th / 2)
        e = complex(math.cos(ph), math.sin(ph))
        self.sim[s].mtrx([c, k * e.conjugate(), -k * e, c], i)
        self.sim[p].mtrx([c, k * e, -k * e.conjugate(), c], j)
        for x, y in ((s, i), (p, j)):
            self.sim[x].force_m(y, False)
            self._touch(x)
            self._drop(x, y, False)

    def _truncate(self, s):
        here = [b for b, d in self.bonds.items() if s in d]
        if not here:
            self._close(next(q for q, d in self.live.items() if s in d))
            return
        # Bonds between this patch and one other, as a group (the largest, up to 4 bonds)
        groups = {}
        for b in here:
            if len(self.bonds[b]) == 2:
                groups.setdefault(next(p for p in self.bonds[b] if p != s), []).append(b)
        if groups:
            group = max(groups.values(), key=len)[:4]
        else:
            group = here[:1]
        m = len(group)

        # M[k, k', a, a']: patch s with its group legs open, times everything else with its legs open
        ops, ids = self._network(skip=s)
        labels, t = self._tensor(s, frozenset())
        mine = dict(ids)
        base = len(ids) + 8 * m + 64
        inner = []
        for j, b in enumerate(group):
            for side in (0, 1):
                mine[("b", b, side)] = base + 2 * j + side
        for kind, x in labels:
            for side in ((0, 1) if kind == "b" else (0,)):
                mine.setdefault((kind, x, side), 1000 + len(mine))
        sub = self._subs(labels, mine)
        # einsum wants small labels
        remap = {}
        rm = lambda v: [remap.setdefault(i, len(remap)) for i in v]
        ops2 = [t, rm(sub)]
        for i in range(0, len(ops), 2):
            ops2 += [ops[i], rm(ops[i + 1])]
        k = rm([mine[("b", b, 0)] for b in group] + [mine[("b", b, 1)] for b in group])
        a = rm([ids[("b", b, 0)] for b in group] + [ids[("b", b, 1)] for b in group])
        dim = 1 << m
        M = np.einsum(*ops2, k + a, optimize="greedy").reshape(dim, dim, dim, dim)

        best = None
        for w in itertools.product(range(4), repeat=m) if groups else [(3,)]:
            if not any(w):
                continue
            pm = np.eye(1)
            for x in w:
                pm = np.kron(pm, _PM[x])
            # Projector on the bond value: sum_{a, k} Pi[a, k] A(k) B(a)
            i_p = np.einsum("ak,bl,klab->", np.eye(dim), pm.conj(), M, optimize=True)
            i_i = np.einsum("klkl->", M)
            p_p = np.einsum("ak,bl,klab->", pm, pm.conj(), M, optimize=True)
            plus = max(0.0, ((i_i + 2 * i_p + p_p) / 4).real)
            minus = max(0.0, ((i_i - 2 * i_p + p_p) / 4).real)
            f = max(plus, minus) / max(plus + minus, 1e-300)
            if (best is None) or (f > best[0] + 1e-9):
                best = (f, w, plus, minus)
        f, w, plus, minus = best
        if self.truncation == "born":
            r = random.random() * (plus + minus) >= plus
        else:
            r = minus > plus
        if f < (1.0 - self._TOL):
            # Before accepting any loss, close live replicas here: a bond is often redundant with them.
            for q, d in self.live.items():
                if (s in d) and self.spare[self.loc[q][0]]:
                    self._close(q)
                    return
            self.truncations += 1

        # Rotate the string to Z on one bond. Patch s gets U, and the other end gets U*, which leaves the
        # sum over bond values unchanged.
        act = [(b, x) for b, x in zip(group, w) if x]
        for b, x in act:
            for p, i in self.bonds[b].items():
                if x == 2:
                    self.sim[p].adjs(i) if p == s else self.sim[p].s(i)
                if x != 3:
                    self.sim[p].h(i)
        last = act[-1][0]
        for b, _ in act[:-1]:
            for p, i in self.bonds[b].items():
                self.sim[p].mcx([i], self.bonds[last][p])
        for b, _ in act:
            for p in self.bonds[b]:
                self._touch(p)
        for p, i in self.bonds.pop(last).items():
            self.sim[p].force_m(i, r)
            self._drop(p, i, r)

    # Gates

    def mtrx(self, m, q):
        s, i = self.loc[q]
        if (abs(m[1]) < 1e-12) and (abs(m[2]) < 1e-12):
            pass
        elif (abs(m[0]) < 1e-12) and (abs(m[3]) < 1e-12):
            for p, j in self.live.get(q, {}).items():
                self.sim[p].x(j)
                self._touch(p)
        else:
            self._close(q)
        self.sim[s].mtrx(list(m), i)
        self._touch(s)
        self._reduce()

    def u(self, q, th, ph, la):
        c, s = math.cos(th / 2), math.sin(th / 2)
        e = lambda x: complex(math.cos(x), math.sin(x))
        self.mtrx([c, -e(la) * s, e(ph) * s, e(ph + la) * c], q)

    def x(self, q): self.mtrx(_X, q)
    def y(self, q): self.mtrx(_Y, q)
    def z(self, q): self.mtrx(_Z, q)
    def h(self, q): self.mtrx([_SQ, _SQ, _SQ, -_SQ], q)
    def s(self, q): self.mtrx([1, 0, 0, 1j], q)
    def adjs(self, q): self.mtrx([1, 0, 0, -1j], q)
    def t(self, q): self.mtrx([1, 0, 0, complex(_SQ, _SQ)], q)
    def adjt(self, q): self.mtrx([1, 0, 0, complex(_SQ, -_SQ)], q)

    def mcmtrx(self, c, m, q):
        if len(c) != 1:
            raise RuntimeError("QrackAceLiveBackend only supports 1 control qubit.")
        c = c[0]
        if (abs(m[1]) < 1e-12) and (abs(m[2]) < 1e-12):
            # Diagonal: any one patch that holds a replica of both
            both = [p for p in range(len(self.sim))
                    if (self._at(c, p) is not None) and (self._at(q, p) is not None)]
            p = both[0] if both else self.loc[q][0]
            self.sim[p].mcmtrx([self._reach(c, p)], list(m), self._at(q, p))
            self._touch(p)
            self._reduce()
            return
        far = self.live.get(q, {})
        if (abs(m[0]) < 1e-12) and (abs(m[3]) < 1e-12) and all(self._at(c, p) is not None for p in far):
            # Transversal: every replica of the target flips along with it
            for p, j in far.items():
                self.sim[p].mcx([self._at(c, p)], j)
                self._touch(p)
        else:
            self._close(q)
        p, i = self.loc[q]
        self.sim[p].mcmtrx([self._reach(c, p)], list(m), i)
        self._touch(p)
        self._reduce()

    def mcx(self, c, q): self.mcmtrx(c, _X, q)
    def mcy(self, c, q): self.mcmtrx(c, _Y, q)
    def mcz(self, c, q): self.mcmtrx(c, _Z, q)
    def cx(self, c, q): self.mcx([c], q)
    def cy(self, c, q): self.mcy([c], q)
    def cz(self, c, q): self.mcz([c], q)

    def swap(self, a, b):
        self.loc[a], self.loc[b] = self.loc[b], self.loc[a]
        la, lb = self.live.pop(a, None), self.live.pop(b, None)
        if la:
            self.live[b] = la
        if lb:
            self.live[a] = lb

    # Readout

    def prob(self, q):
        n = self._overlap()
        return min(1.0, max(0.0, (1.0 - self._overlap((q,)) / n) / 2))

    def pauli_expectation(self, q, b):
        c = self.clone()
        z = []
        for i, p in zip(q, b):
            if p == Pauli.PauliI:
                continue
            if p == Pauli.PauliY:
                c.adjs(i)
            if p != Pauli.PauliZ:
                # No truncation while reading out
                c.max_bonds = c.max_bonds + 1
                for s in range(len(c.sim)):
                    if len(c.spare[s]) < 2:
                        k = c.sim[s].num_qubits()
                        c.sim[s].allocate_qubit(k)
                        c.spare[s].insert(0, k)
                c.h(i)
            z.append(i)
        return c._overlap(tuple(z)) / c._overlap()

    def force_m(self, q, r):
        s, i = self.loc[q]
        self.sim[s].force_m(i, r)
        self._touch(s)
        for p, j in self.live.pop(q, {}).items():
            self.sim[p].force_m(j, r)
            self._drop(p, j, r)
            self._touch(p)
        return r

    def m(self, q):
        return self.force_m(q, random.random() < self.prob(q))

    def m_all(self):
        r = 0
        for q in range(self.n):
            if self.m(q):
                r |= 1 << q
        return r

    def measure_shots(self, q, s):
        out = []
        for _ in range(s):
            c = self.clone()
            out.append(sum(int(c.m(x)) << i for i, x in enumerate(q)))
        return out
