import numpy as np
import pandas as pd

from conftest import toy_counts
from indicators import CLASS_ORDER, annual_trend, eb_rates_by_year, empirical_bayes_rate, window_indicators
from stats_utils import bh_adjust


def test_bh_adjust_matches_hand_calculation():
    p = [0.01, 0.04, 0.03, 0.20]
    # sorted: 0.01*4/1=0.04, 0.03*4/2=0.06, 0.04*4/3=0.0533 -> monotone 0.0533, 0.20*4/4=0.20
    assert np.allclose(bh_adjust(p), [0.04, 0.05333333, 0.05333333, 0.20])


def test_bh_adjust_keeps_nan():
    out = bh_adjust([0.01, np.nan, 0.02])
    assert np.isnan(out[1]) and np.allclose(out[[0, 2]], [0.02, 0.02])


def test_empirical_bayes_shrinks_small_populations_more():
    events = pd.Series([1, 100, 30])
    pop = pd.Series([1_000, 100_000, 100_000])
    raw = events / pop * 1e5
    eb = empirical_bayes_rate(events, pop)
    state = events.sum() / pop.sum() * 1e5
    # the tiny town (raw 100/100k) moves towards the state rate much more than the big ones
    assert abs(eb[0] - state) < abs(raw[0] - state)
    assert abs(eb[0] - raw[0]) > abs(eb[1] - raw[1])


def test_window_classes_and_low_event_count():
    rows = []
    for y in (2021, 2022, 2023, 2024):
        rows += [(0, y, 100_000, 50 + 10 * (y - 2021)),   # high and rising
                 (1, y, 100_000, 60 - 10 * (y - 2021)),   # high and falling
                 (2, y, 100_000, 5 + (y - 2021)),         # low and rising
                 (3, y, 100_000, 20 - 2 * (y - 2021)),    # low and falling
                 (4, y, 10_000, 1)]                       # too few events
    out = window_indicators(toy_counts(rows), 2021, 2024, "long")
    assert list(out.class_long.astype(str)) == CLASS_ORDER
    assert out.attrs["mean_T_long"] == out.mean_rate_long.mean()   # unweighted mean of municipal rates


def test_annual_trend_sign():
    rows = []
    for y in (2021, 2022, 2023, 2024):
        rows += [(0, y, 100_000, int(40 * 1.2 ** (y - 2021))), (1, y, 100_000, int(40 * 0.8 ** (y - 2021)))]
    tr = annual_trend(eb_rates_by_year(toy_counts(rows)))
    assert tr[0] > 0.05 and tr[1] < -0.05
