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
from .qrack_system import Qrack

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
    _BURN_IN = 32
    _MAX_THIN = 256
    _MAX_TRIES = 65536
    _MAX_EXACT_SEARCH = 4

    def __init__(self, qubit_count=1, long_range_columns=4, long_range_rows=4, max_bonds=4,
                 truncation="greedy", row_length=None, to_clone=None, **sim_kwargs):
        if to_clone is not None:
            for k in ("n", "row_length", "max_bonds", "truncation", "truncations", "peak_bonds", "acceptance", "_next"):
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
        self.acceptance = 1.0  # of proposals, in the last measure_shots() or m_all()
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
        
        if Qrack.fppow < 5:
            self._epsilon = 2**-11
            self._ps_epsilon = 2**-6
        elif Qrack.fppow > 5:
            self._epsilon = 2**-54
            self._ps_epsilon = 2**-27
        else:
            self._epsilon = 2**-24
            self._ps_epsilon = 2**-12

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
                if not (self._merge() or self._reclaim()):
                    self._truncate(s)

    def _legs(self):
        # Every pair of qubits that is projected onto agreement, by the 2 patches it joins, as
        # (patch -> index, logical qubit or None, bond or None)
        legs = {}
        for q, d in self.live.items():
            h, i = self.loc[q]
            for p, j in d.items():
                legs.setdefault((min(h, p), max(h, p)), []).append(({h: i, p: j}, q, None))
        for b, d in self.bonds.items():
            if len(d) == 2:
                legs.setdefault((min(d), max(d)), []).append((d, None, b))
        return legs

    def _merge(self):
        # Free every replica/bond that is redundant with another one between the same 2 patches. If the parity of 2
        # qubits is deterministic in either patch, then projecting the other patch onto the same parity is lossless,
        # because agreement with the first patch already requires it. After that, one of the 2 replicas/bonds
        # carries no information. (For example, a GHZ state needs only 1, no matter how often it crosses the seam.)
        done = False
        for (a, b), legs in self._legs().items():
            kept = []
            # Prefer to keep live replicas, since these are free to drop later.
            for leg in sorted(legs, key=lambda x: x[2] is not None):
                for other in kept:
                    c = None
                    for s in (a, b):
                        i, j = other[0][s], leg[0][s]
                        odd = self.sim[s].prob(i) + self.sim[s].prob(j)
                        odd -= 2.0 * self.sim[s].prob_perm([i, j], [True, True])
                        if min(odd, 1.0 - odd) <= self._TOL:
                            c = odd > 0.5
                            break
                    if c is None:
                        continue
                    _, q, bond = leg
                    for s in (a, b):
                        i, j = other[0][s], leg[0][s]
                        self.sim[s].mcx([i], j)
                        p_j = self.sim[s].prob(j)
                        if not c:
                            p_j = 1.0 - p_j
                        if p_j <= self._ps_epsilon:
                           if self.sim[s].m(j) != c:
                               self.sim[s].x(j)
                        else:
                            self.sim[s].force_m(j, c)
                        if (q is not None) and (self.loc[q][0] == s):
                            # This is the logical qubit itself, not a replica.
                            self.sim[s].mcx([i], j)
                        else:
                            self._drop(s, j, c)
                        self._touch(s)
                    if q is None:
                        del self.bonds[bond]
                    else:
                        del self.live[q][b if self.loc[q][0] == a else a]
                        if not self.live[q]:
                            del self.live[q]
                    done = True
                    break
                else:
                    kept.append(leg)
        return done

    def _bloch(self, s, i):
        c = self.sim[s].clone()
        z = 1.0 - 2.0 * c.prob(i)
        c.h(i)
        x = 1.0 - 2.0 * c.prob(i)
        c.h(i)
        c.adjs(i)
        c.h(i)
        return [x, 1.0 - 2.0 * c.prob(i), z]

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

        if groups and (sum(len(d) for d in self.bonds.values()) + len(self.live) > 2 * self._MAX_EXACT_SEARCH):
            # The full search is exponential in the bonds, so use the estimate below instead.
            f, w, plus, minus = self._best_local_string(s, max(groups.values(), key=len))
            group = max(groups.values(), key=len)
            return self._project(s, group, f, w, plus, minus)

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
        self._project(s, group, *best)

    def _joint(self, s, i, j):
        # Expectation values of all pairs of Pauli operators, [a, b], on 2 qubits of patch s
        e = np.zeros((4, 4))
        for a in (1, 2, 3):
            for b in (1, 2, 3):
                c = self.sim[s].clone()
                for q, x in ((i, a), (j, b)):
                    if x == 2:
                        c.adjs(q)
                    if x != 3:
                        c.h(q)
                p11 = c.prob_perm([i, j], [True, True])
                pi, pj = c.prob(i), c.prob(j)
                e[a, 0], e[0, b] = 1.0 - 2.0 * pi, 1.0 - 2.0 * pj
                e[a, b] = 1.0 - 2.0 * (pi + pj - 2.0 * p11)
        return e

    def _best_local_string(self, s, group):
        # Polynomial cost in the bonds: only consider Pauli strings on 1 or 2 bonds, and estimate the
        # outcome weights from the 2 patches as if independent. (This is exact if the string is deterministic in
        # either patch, which is the lossless case.)
        p = next(x for x in self.bonds[group[0]] if x != s)
        best = None
        for j1 in range(len(group)):
            for j2 in range(j1 + 1, len(group)):
                d1, d2 = self.bonds[group[j1]], self.bonds[group[j2]]
                here = self._joint(s, d1[s], d2[s])
                there = self._joint(p, d1[p], d2[p])
                for a, b in itertools.product(range(4), repeat=2):
                    if not (a or b):
                        continue
                    e1 = here[a, b]
                    # The other end has the complex conjugate of the string.
                    e2 = there[a, b] * (-1.0 if ((a == 2) != (b == 2)) else 1.0)
                    plus, minus = (1.0 + e1) * (1.0 + e2), (1.0 - e1) * (1.0 - e2)
                    f = max(plus, minus) / max(plus + minus, 1e-300)
                    if (best is None) or (f > best[0] + 1e-9):
                        w = [0] * len(group)
                        w[j1], w[j2] = a, b
                        best = (f, tuple(w), plus, minus)
        if best is None:
            # Only 1 bond in the group
            v1, v2 = self._bloch(s, self.bonds[group[0]][s]), self._bloch(p, self.bonds[group[0]][p])
            for a in (1, 2, 3):
                e1, e2 = v1[a - 1], v2[a - 1] * (-1.0 if a == 2 else 1.0)
                plus, minus = (1.0 + e1) * (1.0 + e2), (1.0 - e1) * (1.0 - e2)
                f = max(plus, minus) / max(plus + minus, 1e-300)
                if (best is None) or (f > best[0] + 1e-9):
                    best = (f, (a,), plus, minus)
        return best

    def _project(self, s, group, f, w, plus, minus):
        # Project the bonds of "group" on the likelier (or a random) value of Pauli string w, to free 1 bond.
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
    def sx(self, q): self.mtrx([(1 + 1j) / 2, (1 - 1j) / 2, (1 - 1j) / 2, (1 + 1j) / 2], q)
    def adjsx(self, q): self.mtrx([(1 - 1j) / 2, (1 + 1j) / 2, (1 + 1j) / 2, (1 - 1j) / 2], q)

    def r(self, b, ph, q):
        c, s = math.cos(ph / 2), math.sin(ph / 2)
        if b == Pauli.PauliX:
            self.mtrx([c, -1j * s, -1j * s, c], q)
        elif b == Pauli.PauliY:
            self.mtrx([c, -s, s, c], q)
        elif b == Pauli.PauliZ:
            self.mtrx([complex(c, -s), 0, 0, complex(c, s)], q)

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

    def set_sdrp(self, sdrp):
        for sim in self.sim:
            sim.set_sdrp(sdrp)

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

    def _sample_order(self):
        # Order the patches so that each has bonds to at most 1 later patch, or return None if that is
        # impossible (which is if the bonds make a loop of patches), or if a bond joins more than 2 patches.
        if any(len(d) != 2 for d in self.bonds.values()):
            return None
        near = {s: set() for s in range(len(self.sim))}
        for d in self.bonds.values():
            a, b = d
            near[a].add(b)
            near[b].add(a)
        order = []
        while near:
            s = next((s for s, x in near.items() if len(x) < 2), None)
            if s is None:
                return None
            for x in near.pop(s):
                near[x].discard(s)
            order.append(s)
        return order

    def _sample(self, shots, order):
        # Sample whole outcomes, at a cost that follows patch width, instead of 4^b in the bonds.
        #
        # Sample the first patch as if it were alone. That leaves its bond qubits in some pure state. Post-select the
        # bond qubits of the next patch on (the conjugate of) that state, which contracts the bonds, then
        # sample that patch, and so on. The product of post-selection probabilities is the ratio of the true
        # probability of the outcome to the probability of proposing it, so a Metropolis step on that product
        # corrects the distribution. When proposals are often rejected, only every so many steps are kept, or else
        # consecutive shots would repeat.
        burn = self._BURN_IN
        # Flush all buffered gates once, or every clone below repeats that work. (This query needs the full state.)
        for sim in self.sim:
            sim.get_unitary_fidelity()
        home = [[] for _ in self.sim]
        for q, (s, i) in enumerate(self.loc):
            home[s].append((q, i))
        read = [x + [(q, d[s]) for q, d in self.live.items() if s in d] for s, x in enumerate(home)]
        first = []

        out = []
        cur, w_cur = None, 0.0
        step, accepted, since, thin = 0, 0, 0, 1
        while len(out) < shots:
            if not first:
                first = self.sim[order[0]].measure_shots([i for _, i in read[order[0]]], shots - len(out) + burn)
                random.shuffle(first)
            value = {}
            sims = {}
            w = 1.0
            for s in order:
                idx = [i for _, i in read[s]]
                if s == order[0]:
                    sims[s] = self.sim[s]
                    x = first.pop()
                else:
                    c = self.sim[s].clone()
                    for q, i in read[s]:
                        # Already measured, on another replica
                        if (q in value) and (w > 0.0):
                            p = c.prob(i)
                            p = p if value[q] else (1.0 - p)
                            w = (w * p) if p > 1e-7 else 0.0
                            if w > 0.0:
                                c.force_m(i, value[q])
                    for o in sims:
                        if w <= 0.0:
                            break
                        ends = [(d[s], d[o]) for d in self.bonds.values() if (s in d) and (o in d)]
                        if ends:
                            w *= c.force_m_state(
                                [e[0] for e in ends], sims[o], [e[1] for e in ends],
                                [i for _, i in read[o]], [value[q] for q, _ in read[o]], True)
                    if w <= 0.0:
                        break
                    sims[s] = c
                    x = c.measure_shots(idx, 1)[0]
                for j, (q, _) in enumerate(read[s]):
                    value[q] = bool((x >> j) & 1)
            if (w > 0.0) and ((cur is None) or (random.random() * w_cur < w)):
                cur, w_cur = value, w
                accepted += 1
            step += 1
            since += 1
            if cur is None:
                if step >= self._MAX_TRIES:
                    raise RuntimeError("QrackAceLiveBackend sampling found no possible outcome!")
                continue
            if step < burn:
                continue
            # Chance that nothing was accepted since the last shot, at the average rate so far: at most 1/4
            rate = min(accepted / step, 1.0 - 1e-9)
            thin = min(self._MAX_THIN, math.ceil(math.log(0.25) / math.log(1.0 - rate)))
            if since >= thin:
                out.append(cur)
                since = 0
        self.acceptance = accepted / step
        return out

    def m_all(self):
        self._merge()
        order = self._sample_order()
        if order is None:
            r = 0
            for q in range(self.n):
                if self.m(q):
                    r |= 1 << q
            return r
        v = self._sample(1, order)[0]
        # Every qubit is measured, so no replicas or bonds are left.
        for s in range(len(self.sim)):
            self.sim[s].reset_all()
            self._touch(s)
        for d in list(self.live.values()) + list(self.bonds.values()):
            for s, i in d.items():
                self.spare[s].append(i)
        self.live, self.bonds = {}, {}
        for q, (s, i) in enumerate(self.loc):
            if v[q]:
                self.sim[s].x(i)
        return sum(1 << q for q in range(self.n) if v[q])

    def measure_shots(self, q, s):
        if s <= 0:
            return []
        self._merge()
        order = self._sample_order()
        if order is not None:
            return [sum(int(v[x]) << i for i, x in enumerate(q)) for v in self._sample(s, order)]
        out = []
        for _ in range(s):
            c = self.clone()
            out.append(sum(int(c.m(x)) << i for i, x in enumerate(q)))
        return out
