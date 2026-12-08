"""Exact 2 x 2 systems of the nonparametric estimator (Section 4.1)."""

import numpy as np
from scipy.optimize import nnls


def _counts(z, r, y):
    """Per shadow value: units, respondents with Y = 0, respondents with Y = 1."""
    z = np.asarray(z).astype(int)
    r = np.asarray(r).astype(int)
    y = np.where(r == 1, np.nan_to_num(np.asarray(y, float)) > 0.5, False)
    out = []
    for k in (0, 1):
        s = z == k
        out.append((float(s.sum()), float(np.sum(s & (r == 1) & ~y)),
                    float(np.sum(s & (r == 1) & y))))
    return out


def exact_odds(z, r, y):
    """Nonresponse odds of one stratum, and whether the estimate is on the boundary."""
    cnt = _counts(z, r, y)
    n = sum(c[0] for c in cnt)
    rows = [c for c in cnt if c[0] > 0]
    M = np.array([[c[1], c[2]] for c in rows]) / n
    q = np.array([c[0] - c[1] - c[2] for c in rows]) / n
    zeta = np.linalg.lstsq(M, q, rcond=None)[0]
    if np.all(np.isfinite(zeta)) and np.all(zeta >= -1e-10):
        return np.maximum(zeta, 0.0), False
    sv = np.linalg.svd(M.T @ M, compute_uv=False)
    if not (sv[0] > 0 and sv[-1] / sv[0] > 1e-12):
        return np.maximum(np.nan_to_num(zeta), 0.0), True
    return np.maximum(nnls(M, q)[0], 0.0), True
