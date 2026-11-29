import numpy as np

from benchmarking import (LEVERS, MAX_CONTEXT_DISTANCE, MAX_POP_RATIO, find_peers, lever_summary,
                          pair_dependence, performance_gap)


def test_performance_gap_reports_log_scale_r2(clustered):
    df, _, _ = clustered
    gap, coefs, r2 = performance_gap(df, 2024)
    assert set(r2) == {"r2_log_random_cv", "r2_log_spatial_cv_by_command"}
    assert 0 < r2["r2_log_spatial_cv_by_command"] <= r2["r2_log_random_cv"] < 1
    assert np.isfinite(gap.performance_gap_pct).all()


def test_peers_respect_matching_rules(clustered):
    df, _, adj = clustered
    pairs = find_peers(df, adj)
    d = df.set_index("muni_id")
    assert len(pairs) > 0
    assert (d.loc[pairs.peer_id, "cluster_tier"].to_numpy() > d.loc[pairs.focal_id, "cluster_tier"].to_numpy()).all()
    assert (pairs.context_distance <= MAX_CONTEXT_DISTANCE + 1e-9).all()
    ratio = d.loc[pairs.peer_id, "population_last"].to_numpy() / d.loc[pairs.focal_id, "population_last"].to_numpy()
    assert ((ratio >= 1 / MAX_POP_RATIO) & (ratio <= MAX_POP_RATIO)).all()
    assert d.loc[pairs.focal_id, "cluster_focal"].all()


def test_one_to_one_never_reuses_a_peer(clustered):
    df, _, adj = clustered
    p1 = find_peers(df, adj, one_to_one=True)
    dep = pair_dependence(p1)
    assert dep["max_peer_reuse"] == 1 and dep["distinct_peers"] == dep["pairs"]


def test_lever_summary_has_raw_and_fdr_pvalues(clustered):
    df, _, adj = clustered
    lv = lever_summary(find_peers(df, adj))
    assert set(lv.lever) == set(LEVERS)
    for raw, fdr in zip(lv.p_value, lv.p_value_fdr):
        assert float(fdr) >= float(raw) - 1e-12
