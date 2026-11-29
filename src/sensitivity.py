"""
Sensitivity analysis: do the benchmarking findings survive other choices?

Three families of scenarios are re-run end to end (clustering -> peers -> tests):

1. Number of clusters k = 3..7 (pairing thresholds at their defaults).
2. Pairing thresholds: maximum context distance x maximum population ratio
   (k at its data-driven value).
3. One-to-one matching (each peer used at most once, optimal assignment) for
   k = 3..7, to check that reusing the same peer for several focal
   municipalities is not what drives the results.

For each scenario and lever we record the share of pairs in which the better
neighbour is ahead, the share in which the focal municipality is ahead (ties
are counted in neither) and the Benjamini-Hochberg adjusted p-value of the
paired test. A scenario *supports* a lever when the peer is ahead in more
pairs than the focal municipality AND the FDR-adjusted p < 0.05. A lever is
*robust* when at least 80% of the scenarios support it.
"""
from __future__ import annotations

import pandas as pd

from benchmarking import LEVERS, find_peers, lever_summary
from clustering import run_clustering

K_VALUES = [3, 4, 5, 6, 7]
DISTANCES = [1.0, 1.3, 1.6, 2.0, 2.5]
POP_RATIOS = [2.0, 4.0, 8.0]
ROBUST_SHARE = 0.8


def _scenario(df_base, adj, last_year, k, dist, ratio, label, family, one_to_one=False):
    cl, _ = run_clustering(df_base, last_year, k=k)
    d = df_base.merge(cl, on="muni_id")
    pairs = find_peers(d, adj, max_context_distance=dist, max_pop_ratio=ratio, one_to_one=one_to_one)
    rows = []
    if len(pairs) < 10:
        return rows
    lv = lever_summary(pairs)
    for _, r in lv.iterrows():
        p = float(r.p_value_fdr) if r.p_value_fdr != "n/a" else float("nan")
        rows.append({"family": family, "scenario": label, "k": k, "max_distance": dist, "max_pop_ratio": ratio,
                     "pairs": len(pairs), "lever": r.lever,
                     "peer_ahead_pct": r.pairs_where_peer_better_pct,
                     "focal_ahead_pct": r.pairs_where_peer_worse_pct, "p_value_fdr": p})
    return rows


def run_sensitivity(df_base: pd.DataFrame, adj: pd.DataFrame, last_year: int, k_best: int,
                    default_dist: float = 1.6, default_ratio: float = 4.0):
    rows = []
    for k in K_VALUES:
        rows += _scenario(df_base, adj, last_year, k, default_dist, default_ratio, f"k={k}", "k")
    for dist in DISTANCES:
        for ratio in POP_RATIOS:
            rows += _scenario(df_base, adj, last_year, k_best, dist, ratio, f"d≤{dist} · pop×{ratio:g}", "matching")
    for k in K_VALUES:
        rows += _scenario(df_base, adj, last_year, k, default_dist, default_ratio, f"1:1 · k={k}", "one_to_one",
                          one_to_one=True)
    res = pd.DataFrame(rows)
    res["supports"] = (res.peer_ahead_pct > res.focal_ahead_pct) & (res.p_value_fdr < 0.05)
    robust = (res.groupby("lever")
                 .agg(scenarios=("scenario", "size"), supported_pct=("supports", lambda s: s.mean() * 100),
                      median_peer_ahead_pct=("peer_ahead_pct", "median"),
                      min_pairs=("pairs", "min"), max_pairs=("pairs", "max"))
                 .reindex(list(LEVERS)))
    robust["robust"] = robust.supported_pct >= ROBUST_SHARE * 100
    return res, robust.sort_values("supported_pct", ascending=False).round(1)
