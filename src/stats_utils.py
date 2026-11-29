"""Small statistical helpers shared by several modules."""
from __future__ import annotations

import numpy as np


def bh_adjust(p) -> np.ndarray:
    """Benjamini-Hochberg false-discovery-rate adjusted p-values (NaNs are kept as NaN)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    order = np.argsort(q)
    ranked = q[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out
