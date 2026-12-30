"""QrackBridge refitting after truncation (fit_sweeps)"""

import math

import numpy as np
import pytest

from pyqrack import QrackBridge, QrackSimulator


def test_refit_improves_one_truncation():
    n, gain = 12, []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        gates = []
        for d in range(4):
            gates += [("u", q, *rng.uniform(0, 2 * math.pi, 3)) for q in range(n)]
            gates += [("cx", q, q + 1) for q in range(d % 2, n - 1, 2)]
        sims = [QrackSimulator(n, is_gpu=False)] + [
            QrackBridge(n, max_bonds=1, patches=4, fit_sweeps=s, is_gpu=False, seed=1) for s in (0, 8)
        ]
        for i, s in enumerate(sims):
            def run():
                for g in gates:
                    s.u(*g[1:]) if g[0] == "u" else s.mcx([g[1]], g[2])
            if i:
                with s.deferred():
                    run()
            else:
                run()
        kets = [np.array(s.out_ket()) for s in sims]
        f = [abs(np.vdot(kets[0], k)) ** 2 / np.vdot(k, k).real for k in kets[1:]]
        assert f[1] > f[0] - 1e-3
        assert f[1] == pytest.approx(sims[2].fidelity_estimate, abs=1e-2)
        gain.append(f[1] - f[0])
    assert max(gain) > 1e-3
