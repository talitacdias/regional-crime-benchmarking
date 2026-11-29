"""
Multivariate clustering of municipalities by lethal-violence profile.

The original R analysis ran k-means with a fixed k = 4 and average-linkage
hierarchical clustering on raw counts, rates, mean rate and growth. Here:

* features are crime *outcomes only*: two level features (mean rate over the
  window and latest-year rate) and one trend feature. Because the two level
  features are correlated, level effectively weighs about twice as much as
  trend; this is deliberate (severity first), and a 2-feature variant
  (mean rate + trend) is reported as a check (ARI in the diagnostics). Police
  operations are
  deliberately left out so they can be used afterwards to explain the
  differences between clusters, without circularity;
* rates are empirical-Bayes smoothed (small towns stop jumping between
  clusters because of 1-2 events) and the trend uses all four years;
* features are log-transformed / winsorised and standardised, because k-means
  on unscaled variables is dominated by whichever variable has the biggest
  numbers (raw counts, in the original);
* **k is chosen by the data**: silhouette, Calinski-Harabasz, Davies-Bouldin
  and bootstrap stability are computed for k = 2..8 and the best average rank
  among k >= 3 wins (k = 2 only splits "high" from "low" and says nothing
  about trends, so it is reported but not used);
* clusters are named automatically from their level and trend, so the
  labels stay correct for any k;
* k-means is compared with hierarchical clustering (Adjusted Rand Index).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

MIN_K = 3
TREND_BAND = 0.05  # |annual trend| below 5%/yr counts as "stable"


def feature_matrix(ind: pd.DataFrame, last_year: int) -> pd.DataFrame:
    def wins(s):
        lo, hi = s.quantile([0.05, 0.95])
        return s.clip(lo, hi)

    return pd.DataFrame({
        "log_mean_rate": np.log(ind["eb_mean_rate_long"]),
        "log_rate_last": np.log(ind[f"eb_rate_{last_year}"]),
        "annual_trend": wins(ind["annual_trend"]),
    }, index=ind.index)


def choose_k(Xs: np.ndarray, k_range=range(2, 9), seed: int = 42, n_boot: int = 50):
    """Internal validity + stability for each k; returns (table, chosen k)."""
    rng = np.random.default_rng(seed)
    n = len(Xs)
    rows = []
    for k in k_range:
        km = KMeans(k, n_init=50, random_state=seed).fit(Xs)
        lab = km.labels_
        # stability: refit on bootstrap samples, compare the induced partition of all points
        aris = []
        for b in range(n_boot):
            idx = rng.choice(n, n, replace=True)
            kb = KMeans(k, n_init=10, random_state=b).fit(Xs[idx])
            aris.append(adjusted_rand_score(lab, kb.predict(Xs)))
        rows.append({
            "k": k, "inertia": km.inertia_,
            "silhouette": silhouette_score(Xs, lab),
            "calinski_harabasz": calinski_harabasz_score(Xs, lab),
            "davies_bouldin": davies_bouldin_score(Xs, lab),
            "bootstrap_stability_ari": float(np.mean(aris)),
            "smallest_cluster": int(np.bincount(lab).min()),
        })
    t = pd.DataFrame(rows)
    cand = t[t.k >= MIN_K].copy()
    cand["mean_rank"] = (cand.silhouette.rank(ascending=False) + cand.calinski_harabasz.rank(ascending=False)
                         + cand.davies_bouldin.rank(ascending=True)
                         + cand.bootstrap_stability_ari.rank(ascending=False)) / 4
    t = t.merge(cand[["k", "mean_rank"]], on="k", how="left")
    best = int(cand.sort_values(["mean_rank", "k"]).iloc[0].k)
    t["chosen"] = t.k == best
    return t, best


def _name(level_ratio: float, trend: float) -> tuple[str, bool]:
    """Readable name from the cluster's level (vs state mean) and median trend."""
    if level_ratio >= 1.6:
        lvl = "Very high"
    elif level_ratio >= 1.1:
        lvl = "High"
    elif level_ratio >= 0.75:
        lvl = "Medium"
    else:
        lvl = "Low"
    tr = "rising" if trend > TREND_BAND else "falling" if trend < -TREND_BAND else "stable"
    focal = lvl in ("Very high", "High") or tr == "rising"   # needs attention -> benchmarking target
    return f"{lvl}, {tr}", focal


def run_clustering(ind: pd.DataFrame, last_year: int, k: int | None = None, seed: int = 42):
    X = feature_matrix(ind, last_year)
    Xs = StandardScaler().fit_transform(X)
    k_table, k_best = choose_k(Xs, seed=seed)
    k = k or k_best

    km = KMeans(k, n_init=100, random_state=seed).fit(Xs)
    hc_avg = fcluster(linkage(Xs, method="average"), k, criterion="maxclust")
    hc_ward = fcluster(linkage(Xs, method="ward"), k, criterion="maxclust")

    # Order clusters by severity: level (two features) weighs twice as much as trend
    cen = pd.DataFrame(km.cluster_centers_, columns=X.columns)
    severity = cen.log_mean_rate + cen.log_rate_last + cen.annual_trend
    rank = severity.rank(ascending=False, method="first").astype(int)  # 1 = worst
    tier = pd.Series(km.labels_).map(rank).to_numpy()

    mean_t = ind["eb_mean_rate_long"].mean()
    names, focal = {}, {}
    for t in range(1, k + 1):
        m = tier == t
        names[t], focal[t] = _name(ind.loc[m, "eb_mean_rate_long"].mean() / mean_t,
                                   ind.loc[m, "annual_trend"].median())

    out = ind[["muni_id"]].copy()
    out["cluster_tier"] = tier
    out["cluster"] = [f"{t} · {names[t]}" for t in tier]
    out["cluster_focal"] = [focal[t] for t in tier]
    out["cluster_hc_average"] = hc_avg
    out["cluster_hc_ward"] = hc_ward

    # check: same k with only two features (mean level + trend), equal weight to level and trend
    X2 = StandardScaler().fit_transform(X[["log_mean_rate", "annual_trend"]])
    km2 = KMeans(k, n_init=100, random_state=seed).fit(X2)

    diagnostics = {
        "k_selection": k_table,
        "ari_vs_two_feature_variant": float(adjusted_rand_score(km.labels_, km2.labels_)),
        "k": int(k),
        "silhouette_k": float(silhouette_score(Xs, km.labels_)),
        "ari_kmeans_vs_hc_average": float(adjusted_rand_score(km.labels_, hc_avg)),
        "ari_kmeans_vs_hc_ward": float(adjusted_rand_score(km.labels_, hc_ward)),
    }
    return out, diagnostics


def cluster_profile(df: pd.DataFrame, last_year: int) -> pd.DataFrame:
    """Profile table: size, population, mean rate, growth for each cluster."""
    g = df.groupby("cluster", observed=True)
    prof = pd.DataFrame({
        "municipalities": g.size(),
        "population_M": g[f"population_{last_year}"].sum() / 1e6,
        "mean_rate_long": g.mean_rate_long.mean(),
        f"rate_{last_year}": g[f"rate_{last_year}"].mean(),
        "median_growth_long_pct": g.growth_long.median() * 100,
        "median_growth_short_pct": g.growth_short.median() * 100,
        "median_annual_trend_pct": g.annual_trend.median() * 100,
        "share_of_state_lvc_pct": g[f"lvc_{last_year}"].sum() / df[f"lvc_{last_year}"].sum() * 100,
        "benchmark_target": g.cluster_focal.first(),
    })
    return prof.round(2)
