"""
Spatio-temporal crime indicators.

Implements the original method (spatial + temporal dimension):

1. Crime rate per 100k inhabitants for each municipality and year.
2. Mean_R  = mean of the yearly rates of region R over the analysis window.
3. Mean_T  = unweighted mean of Mean_R over all regions (the reference; note
   it is NOT the state rate = total events / total population, which gives
   more weight to large municipalities).
4. Growth_R = relative change of the rate between the first and last year.
5. Each region is classified in one of four classes:
      Mean_R > Mean_T and growing   -> "Above mean · rising"   (worst)
      Mean_R > Mean_T and falling   -> "Above mean · falling"
      Mean_R < Mean_T and growing   -> "Below mean · rising"
      Mean_R < Mean_T and falling   -> "Below mean · falling"  (best)
   Regions with too few events in the window are labelled "Low event count"
   (a minimum-volume rule, not a significance test), because a jump from 1 to
   3 homicides is +200% but carries no information.

Additions to the original: empirical-Bayes smoothed rates (stabilise small
populations) and a continuity correction when a base year has zero events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_EVENTS_PER_YEAR = 3  # below this average, a municipality is "Low event count"

CLASS_ORDER = [
    "Above mean · rising",
    "Above mean · falling",
    "Below mean · rising",
    "Below mean · falling",
    "Low event count",
]


def yearly_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """counts: muni_id, year, population, lvc  ->  wide table of rates per 100k."""
    c = counts.copy()
    c["rate"] = c.lvc / c.population * 1e5
    return c.pivot(index="muni_id", columns="year", values="rate")


def window_indicators(counts: pd.DataFrame, start: int, end: int, label: str) -> pd.DataFrame:
    c = counts[(counts.year >= start) & (counts.year <= end)]
    lvc = c.pivot(index="muni_id", columns="year", values="lvc")
    pop = c.pivot(index="muni_id", columns="year", values="population")
    rate = lvc / pop * 1e5

    mean_r = rate.mean(axis=1)
    mean_t = mean_r.mean()
    # +0.5 continuity correction avoids division by zero for 0-event base years
    r0 = (lvc[start] + 0.5) / pop[start] * 1e5
    r1 = (lvc[end] + 0.5) / pop[end] * 1e5
    growth = r1 / r0 - 1
    events = lvc.sum(axis=1)

    cls = np.where(mean_r > mean_t,
                   np.where(growth > 0, CLASS_ORDER[0], CLASS_ORDER[1]),
                   np.where(growth > 0, CLASS_ORDER[2], CLASS_ORDER[3]))
    cls = np.where(events < MIN_EVENTS_PER_YEAR * len(lvc.columns), CLASS_ORDER[4], cls)

    out = pd.DataFrame({
        f"mean_rate_{label}": mean_r,
        f"growth_{label}": growth,
        f"events_{label}": events,
        f"class_{label}": pd.Categorical(cls, CLASS_ORDER),
    })
    out.attrs[f"mean_T_{label}"] = mean_t
    return out


def eb_rates_by_year(counts: pd.DataFrame) -> pd.DataFrame:
    """Empirical-Bayes smoothed rate per 100k for every municipality and year."""
    cols = {}
    for y, g in counts.groupby("year"):
        g = g.set_index("muni_id")
        cols[y] = empirical_bayes_rate(g.lvc, g.population)
    return pd.DataFrame(cols)


def annual_trend(eb_wide: pd.DataFrame) -> pd.Series:
    """
    Average annual % change, from a log-linear fit over *all* years of the
    empirical-Bayes smoothed rates. Much more stable than first-vs-last growth:
    it uses every year and shrinks small municipalities (where 1 -> 3 events
    would be "+200%") towards the state level.
    """
    t = np.asarray(eb_wide.columns, float)
    t = t - t.mean()
    y = np.log(eb_wide.to_numpy())
    slope = ((y - y.mean(1, keepdims=True)) * t).sum(1) / (t ** 2).sum()
    return pd.Series(np.expm1(slope), index=eb_wide.index, name="annual_trend")


def empirical_bayes_rate(events: pd.Series, population: pd.Series) -> pd.Series:
    """Global empirical-Bayes smoothing (Marshall, 1991) of rates per 100k."""
    r = events / population
    b = events.sum() / population.sum()
    pbar = population.mean()
    s2 = (population * (r - b) ** 2).sum() / population.sum()
    a = max(s2 - b / pbar, 0)
    w = a / (a + b / population)
    return (w * r + (1 - w) * b) * 1e5


def build_indicators(counts: pd.DataFrame, years: list[int]) -> tuple[pd.DataFrame, dict]:
    first, last = years[0], years[-1]
    rates = yearly_rates(counts)
    rates.columns = [f"rate_{y}" for y in rates.columns]

    long_w = window_indicators(counts, first, last, "long")
    short_w = window_indicators(counts, last - 1, last, "short")

    eb_wide = eb_rates_by_year(counts)
    eb = eb_wide.add_prefix("eb_rate_")
    eb["eb_mean_rate_long"] = eb_wide.mean(axis=1)

    trend = annual_trend(eb_wide)
    ind = pd.concat([rates, long_w, short_w, trend, eb], axis=1)
    ind.index.name = "muni_id"
    ind = ind.reset_index()
    ref = {"mean_T_long": long_w.attrs["mean_T_long"], "mean_T_short": short_w.attrs["mean_T_short"],
           "long_window": f"{first}-{last}", "short_window": f"{last - 1}-{last}"}
    return ind, ref
