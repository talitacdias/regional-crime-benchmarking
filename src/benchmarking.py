"""
Performance gaps and neighbour benchmarking.

1. Performance gap
   A context model predicts each municipality's lethal-violence rate from
   socioeconomic variables only (HDI, unemployment, youth share, urbanisation,
   inequality, size). The gap  observed / expected - 1  says how much worse
   (or better) a municipality is than its context alone would suggest. It is
   the violence *not explained by the variables in the model*: differences in
   policing and local management are one possible explanation, alongside
   omitted variables, measurement error, model misspecification, unobserved
   regional features and random noise.

2. Peer benchmarking ("what is the better neighbour doing differently?")
   For every municipality in a cluster that needs attention (high level or
   rising trend) we look for a peer
   that (a) shares a border (or is a neighbour-of-neighbour if no direct one
   qualifies), (b) sits in a better cluster and (c) has a similar
   socioeconomic profile. Comparing police operations inside these matched
   pairs controls for geography and the observed context, so the remaining
   differences are leads worth investigating (associations, not causes).

   Pair dependence: with the default matching a peer can serve several focal
   municipalities and pairs are spatially close, so the pairs are not fully
   independent and the paired-test p-values are approximate. The
   ``one_to_one=True`` option (optimal assignment, each peer used at most once)
   is run in the sensitivity analysis to check that the findings survive.

3. Multiple testing: the paired-test p-values of the seven levers are also
   reported after Benjamini-Hochberg (FDR) adjustment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest, wilcoxon
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from stats_utils import bh_adjust

CONTEXT_VARS = ["hdi", "unemployment_pct", "youth_share_pct", "urbanization_pct", "gini", "log_population"]

# lever -> direction in which "more" is better (+1) or worse (-1)
LEVERS = {
    "officers_per_100k": +1,
    "patrol_hours_per_1k": +1,
    "response_time_min": -1,
    "clearance_rate_pct": +1,
    "community_policing": +1,
    "youth_prevention_program": +1,
    "cctv_per_10k": +1,
}

MAX_CONTEXT_DISTANCE = 1.6   # standardised Euclidean distance
MAX_POP_RATIO = 4.0


def performance_gap(df: pd.DataFrame, last_year: int):
    """
    Context model on the *log* of the mean rate. Returns the gap table, the
    coefficients and two out-of-fold R² values, both on the log scale:
    random 10-fold CV, and spatial CV (GroupKFold by police command, so each
    region is predicted by a model that never saw it).
    """
    X = df[CONTEXT_VARS].to_numpy()
    y = np.log(df["mean_rate_long"].clip(lower=1)).to_numpy()
    model = LinearRegression()
    pred = cross_val_predict(model, X, y, cv=KFold(10, shuffle=True, random_state=0))
    pred_sp = cross_val_predict(model, X, y, cv=GroupKFold(n_splits=df.command.nunique()), groups=df.command)
    model.fit(X, y)
    r2 = lambda p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())  # noqa: E731
    out = df[["muni_id"]].copy()
    out["expected_rate"] = np.exp(pred)
    out["performance_gap_pct"] = (df["mean_rate_long"] / out["expected_rate"] - 1) * 100
    coefs = pd.Series(model.coef_, index=CONTEXT_VARS)
    return out, coefs, {"r2_log_random_cv": r2(pred), "r2_log_spatial_cv_by_command": r2(pred_sp)}


def _neighbours(adj: pd.DataFrame, n: int) -> list[set]:
    nb = [set() for _ in range(n)]
    for a, b in adj[["muni_a", "muni_b"]].itertuples(index=False):
        nb[a].add(b)
        nb[b].add(a)
    return nb


def _pair_row(df, i, j, order, d):
    return {
        "focal_id": i, "focal": df.at[i, "name"], "focal_command": df.at[i, "command"],
        "focal_cluster": df.at[i, "cluster"], "focal_rate": df.at[i, "mean_rate_long"],
        "focal_growth_pct": df.at[i, "growth_long"] * 100,
        "peer_id": j, "peer": df.at[j, "name"], "peer_command": df.at[j, "command"],
        "peer_cluster": df.at[j, "cluster"], "peer_rate": df.at[j, "mean_rate_long"],
        "peer_growth_pct": df.at[j, "growth_long"] * 100,
        "neighbour_order": order, "context_distance": round(d, 2),
        "cross_command": df.at[i, "command"] != df.at[j, "command"],
        **{f"{lv}_focal": df.at[i, lv] for lv in LEVERS},
        **{f"{lv}_peer": df.at[j, lv] for lv in LEVERS},
    }


def find_peers(df: pd.DataFrame, adj: pd.DataFrame, max_context_distance: float = MAX_CONTEXT_DISTANCE,
               max_pop_ratio: float = MAX_POP_RATIO, one_to_one: bool = False) -> pd.DataFrame:
    """
    Focal municipalities = clusters flagged as benchmark targets (high level or rising trend).

    one_to_one=False: each focal gets its closest eligible border-sharing peer (or neighbour of a
    neighbour if none qualifies); a peer may be reused.
    one_to_one=True: optimal assignment (Hungarian algorithm) minimising context distance, with
    second-order neighbours penalised, so that every peer is used at most once.
    """
    df = df.set_index("muni_id").sort_index()
    nb = _neighbours(adj, len(df))
    Z = pd.DataFrame(StandardScaler().fit_transform(df[CONTEXT_VARS]), index=df.index, columns=CONTEXT_VARS)

    cands = {}  # focal -> list of (peer, order, distance)
    for i in df.index[df.cluster_focal]:
        first = nb[i]
        second = set().union(*(nb[j] for j in first)) - first - {i}
        lst = []
        for order, pool in ((1, first), (2, second)):
            for j in pool:
                if df.at[j, "cluster_tier"] <= df.at[i, "cluster_tier"]:
                    continue
                pr = df.at[j, "population_last"] / df.at[i, "population_last"]
                if not (1 / max_pop_ratio <= pr <= max_pop_ratio):
                    continue
                d = float(np.linalg.norm(Z.loc[i] - Z.loc[j]))
                if d <= max_context_distance:
                    lst.append((j, order, d))
        if lst:
            cands[i] = lst

    rows = []
    if not one_to_one:
        for i, lst in cands.items():
            j, order, d = min(lst, key=lambda t: (t[1], t[2]))  # direct neighbours first, then closest
            rows.append(_pair_row(df, i, j, order, d))
    else:
        focals = list(cands)
        peers = sorted({j for lst in cands.values() for j, _, _ in lst})
        col = {j: c for c, j in enumerate(peers)}
        BIG = 1e6
        cost = np.full((len(focals), len(peers)), BIG)
        for r, i in enumerate(focals):
            for j, order, d in cands[i]:
                cost[r, col[j]] = min(cost[r, col[j]], d + 10.0 * (order - 1))
        rr, cc = linear_sum_assignment(cost)
        for r, c in zip(rr, cc):
            if cost[r, c] < BIG:
                i, j = focals[r], peers[c]
                order, d = min(((o, dd) for jj, o, dd in cands[i] if jj == j))
                rows.append(_pair_row(df, i, j, order, d))
    return pd.DataFrame(rows).sort_values("focal_id").reset_index(drop=True) if rows else pd.DataFrame(rows)


def pair_dependence(pairs: pd.DataFrame) -> dict:
    """How far the pairs are from being independent observations."""
    reuse = pairs.peer_id.value_counts()
    return {
        "pairs": int(len(pairs)),
        "distinct_peers": int(pairs.peer_id.nunique()),
        "max_peer_reuse": int(reuse.max()),
        "peers_used_more_than_once": int((reuse > 1).sum()),
        "municipalities_in_both_roles": int(len(set(pairs.focal_id) & set(pairs.peer_id))),
        "first_order_pairs": int((pairs.neighbour_order == 1).sum()),
        "second_order_pairs": int((pairs.neighbour_order == 2).sum()),
    }


def lever_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Which operational levers consistently differ between focal and better peer?"""
    rows = []
    for lv, sign in LEVERS.items():
        f = pairs[f"{lv}_focal"].astype(float)
        p = pairs[f"{lv}_peer"].astype(float)
        diff = (p - f) * sign  # >0 means the peer is better on this lever
        better = int((diff > 0).sum())
        worse = int((diff < 0).sum())
        if pairs[f"{lv}_focal"].dtype == bool:
            pval = binomtest(better, better + worse).pvalue if better + worse else np.nan
            effect = f"{p.mean() * 100:.0f}% vs {f.mean() * 100:.0f}%"
        else:
            pval = wilcoxon(p, f).pvalue if (p != f).any() else np.nan
            effect = f"{p.median():.1f} vs {f.median():.1f}"
        rows.append({
            "lever": lv,
            "peer_vs_focal (median or share)": effect,
            "pairs_where_peer_better_pct": round(better / len(pairs) * 100, 1),
            "pairs_where_peer_worse_pct": round(worse / len(pairs) * 100, 1),
            "p_value": pval,
        })
    out = pd.DataFrame(rows)
    out["p_value_fdr"] = bh_adjust(out.p_value)  # Benjamini-Hochberg across the seven levers
    out = out.sort_values("pairs_where_peer_better_pct", ascending=False)
    fmt = lambda v: f"{v:.3g}" if pd.notna(v) else "n/a"  # noqa: E731
    out["p_value"] = out.p_value.map(fmt)
    out["p_value_fdr"] = out.p_value_fdr.map(fmt)
    return out.reset_index(drop=True)


def command_scorecard(df: pd.DataFrame, last_year: int) -> pd.DataFrame:
    g = df.groupby("command")
    sc = pd.DataFrame({
        "municipalities": g.size(),
        "population_k": (g[f"population_{last_year}"].sum() / 1e3).round(0),
        f"rate_{last_year}": (g[f"lvc_{last_year}"].sum() / g[f"population_{last_year}"].sum() * 1e5).round(1),
        "rate_first_year": (g["lvc_first"].sum() / g["population_first"].sum() * 1e5).round(1),
        "priority_municipalities": g.cluster_focal.sum().astype(int),
        "ihcp_strategy": g.ihcp_strategy_2023.first(),
        "response_time_min": g.response_time_min.mean().round(1),
        "clearance_rate_pct": g.clearance_rate_pct.mean().round(1),
        "patrol_hours_per_1k": g.patrol_hours_per_1k.mean().round(1),
    })
    sc["change_pct"] = ((sc[f"rate_{last_year}"] / sc.rate_first_year - 1) * 100).round(1)
    return sc.sort_values(f"rate_{last_year}", ascending=False)
