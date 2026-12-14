"""Decoder-independent ridge checkpoint monitor."""
import numpy as np

from .objective import Q_LEVEL


class RidgeMonitor:
    """Ridge reconstruction of spectral and local-difference features of the monitoring rows from the selected bands.

    M(S) = mean(S)/mean(U_k) + CVaR95(S)/CVaR95(U_k), with U_k the uniform-k reference subset, so M(U_k) = 2.
    The score depends only on the band indices, never on decoder weights.
    """

    def __init__(self, scene, k, alpha=1e-3):
        cube = scene.cube.astype(np.float64)
        L = scene.L
        self.L = L
        self.alpha = alpha

        def feats(rows):
            c = cube[rows[0]:rows[1] + 1]
            p = np.pad(c, ((1, 1), (1, 1), (0, 0)), mode='edge')
            nb = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4
            return np.concatenate([c.reshape(-1, L), (c - nb).reshape(-1, L)], 1)

        F = feats(scene.fit_rows)
        self.M = feats(scene.mon_rows)
        self.mu = F.mean(0)
        Fc = F - self.mu
        self.C = Fc.T @ Fc / len(F)
        self.var = np.maximum(np.diag(self.C), 1e-8)
        del F, Fc
        self.ref = self.raw(scene.uniform(k))

    def raw(self, S):
        L = self.L
        idx = list(S) + [L + b for b in S]
        W = np.linalg.solve(self.C[np.ix_(idx, idx)] + self.alpha * np.eye(len(idx)), self.C[idx])
        e = ((((self.M[:, idx] - self.mu[idx]) @ W + self.mu - self.M) ** 2) / self.var).mean(1)
        q = np.quantile(e, Q_LEVEL)
        return {'mean': float(e.mean()), 'cvar95': float(q + np.maximum(e - q, 0).mean() / (1 - Q_LEVEL))}

    def score(self, S):
        a = self.raw(sorted(S))
        return {**a, 'M': a['mean'] / self.ref['mean'] + a['cvar95'] / self.ref['cvar95']}
