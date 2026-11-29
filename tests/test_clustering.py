def test_k_is_chosen_among_k_ge_3(clustered):
    df, diag, _ = clustered
    kt = diag["k_selection"]
    assert kt.chosen.sum() == 1
    k = int(kt[kt.chosen].k.iloc[0])
    assert k >= 3 and diag["k"] == k and df.cluster_tier.max() == k


def test_tiers_are_ordered_by_severity(clustered):
    df, _, _ = clustered
    level = df.groupby("cluster_tier").eb_mean_rate_long.mean()
    assert level.iloc[0] == level.max()          # tier 1 has the highest level
    assert level.iloc[-1] < level.iloc[0] / 3     # the last tier is far lower


def test_cluster_names_and_focal_flag_are_consistent(clustered):
    df, _, _ = clustered
    for name, focal in df[["cluster", "cluster_focal"]].drop_duplicates().itertuples(index=False):
        lvl, trend = name.split(" · ")[1].split(", ")
        assert focal == (lvl in ("Very high", "High") or trend == "rising")


def test_two_feature_check_is_reported(clustered):
    _, diag, _ = clustered
    assert 0 <= diag["ari_vs_two_feature_variant"] <= 1
