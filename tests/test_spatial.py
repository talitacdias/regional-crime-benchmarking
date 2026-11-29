import numpy as np
import pandas as pd

from spatial import LISA_ORDER, global_moran, local_moran, weights


def _line(n):
    return pd.DataFrame({"muni_a": range(n - 1), "muni_b": range(1, n)})


def test_weights_are_row_standardised():
    W = weights(_line(5), 5)
    assert np.allclose(W.sum(1), 1)
    assert W[0, 1] == 1 and W[2, 1] == W[2, 3] == 0.5


def test_moran_positive_for_smooth_pattern_and_negative_for_alternating():
    n = 60
    W = weights(_line(n), n)
    smooth = np.linspace(0, 1, n)
    alternating = np.tile([0.0, 1.0], n // 2)
    g_s = global_moran(smooth, W, permutations=199)
    g_a = global_moran(alternating, W, permutations=199)
    assert g_s["moran_I"] > 0.8 and g_s["p_value"] < 0.01
    assert g_a["moran_I"] < -0.8


def test_moran_matches_textbook_formula():
    rng = np.random.default_rng(1)
    n = 30
    W = weights(_line(n), n)
    x = rng.normal(size=n)
    z = x - x.mean()
    textbook = (n / W.sum()) * (z @ W @ z) / (z @ z)   # W.sum() == n when row-standardised
    assert np.isclose(global_moran(x, W, permutations=9)["moran_I"], textbook)


def _grid(side):
    """Rook contiguity on a side x side grid."""
    idx = np.arange(side * side).reshape(side, side)
    pairs = [(idx[r, c], idx[r, c + 1]) for r in range(side) for c in range(side - 1)]
    pairs += [(idx[r, c], idx[r + 1, c]) for r in range(side - 1) for c in range(side)]
    return pd.DataFrame(pairs, columns=["muni_a", "muni_b"]), idx


def test_lisa_finds_hot_block_on_a_grid():
    side = 12
    adj, idx = _grid(side)
    W = weights(adj, side * side)
    x = np.ones(side * side) + np.random.default_rng(0).normal(0, 0.05, side * side)
    hot = idx[:6, :6]
    x[hot.ravel()] = 10.0
    out = local_moran(x, W, permutations=499)
    lab = out.lisa.astype(str).to_numpy()
    assert set(lab) <= set(LISA_ORDER)
    interior = idx[1:5, 1:5].ravel()          # hot cells whose four neighbours are all hot
    assert (lab[interior] == "High-High").mean() > 0.8
    assert (out.p_value_fdr >= out.p_value - 1e-12).all()   # FDR never lowers a p-value
