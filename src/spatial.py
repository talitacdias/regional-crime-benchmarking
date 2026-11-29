"""
Spatial autocorrelation: global Moran's I and Local Moran's I (LISA).

Implemented directly with numpy (no PySAL needed), using the same
queen-contiguity neighbours as the benchmarking step and conditional
permutation inference (Anselin, 1995).

* Global Moran's I: is violence spatially clustered across the state?
* LISA: which municipalities form statistically significant hot spots
  (High-High), cold spots (Low-Low) or spatial outliers (High-Low, Low-High)?

LISA runs one test per municipality, so the p-values are also adjusted with
the Benjamini-Hochberg false-discovery-rate procedure. The map uses the
conventional p < 0.05; the FDR-adjusted classification is reported alongside
(column ``lisa_fdr``) and outlined on the map.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from stats_utils import bh_adjust

LISA_ORDER = ["High-High", "Low-Low", "High-Low", "Low-High", "Not significant"]


def weights(adj: pd.DataFrame, n: int) -> np.ndarray:
    """Row-standardised contiguity matrix."""
    W = np.zeros((n, n))
    for a, b in adj[["muni_a", "muni_b"]].itertuples(index=False):
        W[a, b] = W[b, a] = 1.0
    rs = W.sum(1, keepdims=True)
    rs[rs == 0] = 1
    return W / rs


def global_moran(x: np.ndarray, W: np.ndarray, permutations: int = 999, seed: int = 0) -> dict:
    z = (x - x.mean()) / x.std()
    I = float(z @ W @ z / len(z))
    rng = np.random.default_rng(seed)
    sims = np.array([(zp := rng.permutation(z)) @ W @ zp / len(z) for _ in range(permutations)])
    p = (np.sum(sims >= I) + 1) / (permutations + 1)
    return {"moran_I": I, "expected_I": -1 / (len(z) - 1), "p_value": float(p),
            "z_score": float((I - sims.mean()) / sims.std())}


def local_moran(x: np.ndarray, W: np.ndarray, permutations: int = 999, alpha: float = 0.05,
                seed: int = 0) -> pd.DataFrame:
    n = len(x)
    z = (x - x.mean()) / x.std()
    lag = W @ z
    Ii = z * lag
    rng = np.random.default_rng(seed)
    p = np.empty(n)
    for i in range(n):
        nb = np.nonzero(W[i])[0]
        k = len(nb)
        others = np.delete(z, i)
        # conditional permutation: shuffle the values of everyone else into i's neighbourhood
        draws = np.array([rng.choice(others, k, replace=False) for _ in range(permutations)])
        sim = z[i] * (draws * W[i, nb]).sum(1)
        extreme = np.sum(sim >= Ii[i]) if Ii[i] >= np.median(sim) else np.sum(sim <= Ii[i])
        p[i] = (extreme + 1) / (permutations + 1)
    quad = np.where(z > 0, np.where(lag > 0, "High-High", "High-Low"),
                    np.where(lag > 0, "Low-High", "Low-Low"))
    lab = np.where(p < alpha, quad, "Not significant")
    p_fdr = bh_adjust(p)
    lab_fdr = np.where(p_fdr < alpha, quad, "Not significant")
    return pd.DataFrame({"z": z, "spatial_lag": lag, "local_I": Ii, "p_value": p, "p_value_fdr": p_fdr,
                         "lisa": pd.Categorical(lab, LISA_ORDER), "lisa_fdr": pd.Categorical(lab_fdr, LISA_ORDER)})


def run_spatial(df: pd.DataFrame, adj: pd.DataFrame, column: str = "eb_mean_rate_long"):
    d = df.sort_values("muni_id")
    W = weights(adj, len(d))
    x = np.log(d[column].to_numpy())
    g = global_moran(x, W)
    loc = local_moran(x, W)
    loc.insert(0, "muni_id", d.muni_id.to_numpy())
    return g, loc
