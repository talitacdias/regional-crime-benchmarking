"""
Static maps and charts (matplotlib only — no ArcGIS / GDAL needed).

Every map is a choropleth drawn from the municipality polygons in
data/geo/serra_clara_municipalities.geojson, so the same functions work with a
real shapefile once it is converted to GeoJSON (or read with geopandas).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from i18n import T, T_cluster  # noqa: E402
from indicators import CLASS_ORDER  # noqa: E402

# Ordered severity classes on a red–blue diverging scheme (colour-blind safe,
# unlike the red/green of the original ArcGIS maps).
CLASS_COLORS = {
    CLASS_ORDER[0]: "#b2182b",  # above mean · rising   (worst)
    CLASS_ORDER[1]: "#f4a582",  # above mean · falling
    CLASS_ORDER[2]: "#92c5de",  # below mean · rising
    CLASS_ORDER[3]: "#2166ac",  # below mean · falling  (best)
    CLASS_ORDER[4]: "#d9d9d9",  # low event count
}
LISA_COLORS = {"High-High": "#b2182b", "Low-Low": "#2166ac", "High-Low": "#f4a582",
               "Low-High": "#92c5de", "Not significant": "#eeeeee"}


def tier_colors(k: int) -> dict:
    """Sequential red ramp, darkest = most severe cluster (works for any k)."""
    cmap = plt.get_cmap("OrRd")
    return {t: matplotlib.colors.to_hex(cmap(v)) for t, v in zip(range(1, k + 1), np.linspace(0.97, 0.25, k))}


TIER_COLORS = tier_colors(5)  # replaced by set_k() once the data-driven k is known


def set_k(k: int) -> None:
    TIER_COLORS.clear()
    TIER_COLORS.update(tier_colors(k))
INK, MUTED, BORDER = "#222222", "#666666", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


# ------------------------------------------------------------------ geometry
def load_polygons(geo_path: Path) -> list[np.ndarray]:
    gj = json.loads(Path(geo_path).read_text(encoding="utf-8"))
    feats = sorted(gj["features"], key=lambda f: f["properties"]["muni_id"])
    return [np.array(f["geometry"]["coordinates"][0][:-1]) for f in feats]


def _edges(polygons):
    owner = defaultdict(list)
    for i, poly in enumerate(polygons):
        k = len(poly)
        for a in range(k):
            p, q = tuple(np.round(poly[a], 4)), tuple(np.round(poly[(a + 1) % k], 4))
            owner[tuple(sorted([p, q]))].append(i)
    return owner


def outer_and_group_borders(polygons, groups):
    outer, inner = [], []
    for e, ids in _edges(polygons).items():
        if len(ids) == 1:
            outer.append(e)
        elif groups[ids[0]] != groups[ids[1]]:
            inner.append(e)
    return outer, inner


def _setup(ax, polygons):
    allv = np.vstack(polygons)
    lo, hi = allv.min(0), allv.max(0)
    pad = 0.15
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect(1 / np.cos(np.deg2rad(allv[:, 1].mean())))
    ax.set_axis_off()


def _scalebar_north(ax, polygons, km=100):
    allv = np.vstack(polygons)
    lat = allv[:, 1].mean()
    lo = allv.min(0)
    dlon = km / (111.32 * np.cos(np.deg2rad(lat)))
    x0, y0 = lo[0] + 0.05, lo[1] + 0.05
    ax.plot([x0, x0 + dlon], [y0, y0], color=INK, lw=2.5, solid_capstyle="butt")
    ax.plot([x0, x0 + dlon / 2], [y0, y0], color="white", lw=1.2, solid_capstyle="butt")
    ax.text(x0, y0 + 0.12, "0", ha="center", fontsize=7, color=INK)
    ax.text(x0 + dlon, y0 + 0.12, f"{km} km", ha="center", fontsize=7, color=INK)
    hi = allv.max(0)
    ax.annotate("N", xy=(hi[0] - 0.05, hi[1]), xytext=(hi[0] - 0.05, hi[1] - 0.55),
                ha="center", fontsize=10, fontweight="bold", color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))


def choropleth(ax, polygons, colors, df=None, commands=True, outline=True, lw=0.35):
    ax.add_collection(PolyCollection(polygons, facecolors=colors, edgecolors=BORDER, linewidths=lw))
    if df is not None and (commands or outline):
        outer, inner = outer_and_group_borders(polygons, df.sort_values("muni_id").command.to_numpy())
        if commands:
            ax.add_collection(LineCollection(inner, colors="#333333", linewidths=0.9))
        if outline:
            ax.add_collection(LineCollection(outer, colors="#333333", linewidths=1.0))
    _setup(ax, polygons)


def _label_capital(ax, df):
    cap = df[df.is_capital].iloc[0]
    ax.plot(cap.lon, cap.lat, marker="*", ms=11, mfc="white", mec=INK, mew=0.9, zorder=5)
    ax.annotate(cap["name"], (cap.lon, cap.lat), xytext=(8, -2), textcoords="offset points",
                fontsize=8, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


def _legend(ax, items, title, ncol=2):
    """Legend below the map, so it never hides municipalities."""
    handles = [Patch(facecolor=c, edgecolor="#999999", lw=0.4, label=l) for l, c in items]
    leg = ax.legend(handles=handles, title=title, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                    ncol=ncol, frameon=False, fontsize=7.5, title_fontsize=8.5, handlelength=1.4,
                    columnspacing=1.2)
    leg._legend_box.align = "left"


def _footnote(fig, text):
    """Place a note below everything already drawn (legends sit outside the axes)."""
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ymin = min(a.get_tightbbox(r).y0 for a in fig.axes)
    fig.text(0.5, (ymin - 8) / fig.bbox.height, text, ha="center", va="top")


def _save(fig, out, dpi=160):
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------- maps
def map_classes(df, ref, polygons, out):
    """Original method: mean vs state mean × growth — long and short windows side by side."""
    df = df.sort_values("muni_id")
    fig, axes = plt.subplots(1, 2, figsize=(11, 7.6))
    for ax, w in zip(axes, ["long", "short"]):
        cls = df[f"class_{w}"].astype(str)
        choropleth(ax, polygons, cls.map(CLASS_COLORS).to_numpy(), df)
        _label_capital(ax, df)
        counts = cls.value_counts()
        items = [(f"{T(c)}  ({counts.get(c, 0)})", CLASS_COLORS[c]) for c in CLASS_ORDER]
        _legend(ax, items, T("Unweighted mean of municipal rates = {v} per 100k", v=f"{ref[f'mean_T_{w}']:.1f}"))
        ax.set_title(f"{ref[f'{w}_window']}", fontsize=12, fontweight="bold", color=INK, pad=6)
    _scalebar_north(axes[1], polygons)
    fig.suptitle(T("Lethal violent crime: municipal mean rate vs the mean of all municipalities, and its growth"),
                 fontsize=13, fontweight="bold", color=INK, y=0.99)
    _footnote(fig, T("Thick lines = Regional Police Command boundaries. "
                     "Low event count = fewer than 3 events/year on average (volume rule, not a test). Simulated data."))
    _save(fig, out, 160)


def map_clusters(df, polygons, out, ax=None, title=True):
    df = df.sort_values("muni_id")
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.6, 7.8))
    choropleth(ax, polygons, df.cluster_tier.map(TIER_COLORS).to_numpy(), df)
    _label_capital(ax, df)
    prof = df.groupby("cluster").agg(n=("muni_id", "size"), r=("mean_rate_long", "mean"),
                                     t=("annual_trend", "median"))
    items = [(f"{T_cluster(c)}  ({int(r.n)}) · {r.r:.0f}{T('/100k')} · {r.t * 100:+.0f}%{T('/yr')}",
               TIER_COLORS[int(c.split(' ')[0])]) for c, r in prof.iterrows()]
    _legend(ax, items, T("k-means cluster (n) · mean rate · trend"), ncol=1)
    if title:
        ax.set_title(T("Lethal-violence profiles (k-means, k = {k})", k=df.cluster_tier.max()), fontsize=12,
                     fontweight="bold", color=INK)
    if own:
        _scalebar_north(ax, polygons)
        fig.tight_layout()
        _save(fig, out, 160)


def map_hotspots(df, polygons, incidents, out, ax=None):
    """Kernel density of 2024 incidents (the 'hotspot' panel)."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.6, 7.8))
    allv = np.vstack(polygons)
    lo, hi = allv.min(0), allv.max(0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 320), np.linspace(lo[1], hi[1], 400))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    inside = np.zeros(len(grid), bool)
    for poly in polygons:
        inside |= MplPath(poly).contains_points(grid)
    kde = gaussian_kde(incidents[["lon", "lat"]].to_numpy().T, bw_method=0.05)
    z = np.full(len(grid), np.nan)
    z[inside] = kde(grid[inside].T)
    # class breaks = percentiles of the density surface (like ArcGIS quantile classes)
    levels = np.nanpercentile(z[inside], [45, 65, 80, 90, 96, 99.3])
    levels = np.append(levels, np.nanmax(z) * 1.0001)
    z = z.reshape(gx.shape)
    cmap = LinearSegmentedColormap.from_list("hot", ["#fff7bc", "#fee391", "#fec44f", "#fe9929",
                                                     "#ec7014", "#cc4c02", "#8c2d04"])
    ax.add_collection(PolyCollection(polygons, facecolors="white", edgecolors="#dddddd", linewidths=0.3))
    cs = ax.contourf(gx, gy, z, levels=levels, cmap=cmap, extend="neither")
    outer, _ = outer_and_group_borders(polygons, np.zeros(len(polygons)))
    ax.add_collection(LineCollection(outer, colors="#b2182b", linewidths=1.6))
    _setup(ax, polygons)
    _label_capital(ax, df)
    labels = [T(x).strip() for x in ["Very low", "Low ", "Moderate", "High", "Very high", "Extreme"]]
    items = list(zip(labels, [cmap(i / (len(labels) - 1)) for i in range(len(labels))]))
    _legend(ax, items, T("Incident density 2024 (kernel estimate, n = {n})", n=f"{len(incidents):,}".replace(",", "." if __import__("i18n").LANG == "pt" else ",")), ncol=3)
    if own:
        ax.set_title(T("Where the 2024 incidents concentrate"), fontsize=12, fontweight="bold", color=INK)
        _scalebar_north(ax, polygons)
        fig.tight_layout()
        _save(fig, out, 160)
    return cs


def map_overview(df, ref, polygons, incidents, out):
    """Three panels, mirroring the original ArcGIS layout."""
    df = df.sort_values("muni_id")
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.4))
    for ax, w in zip(axes[:2], ["long", "short"]):
        cls = df[f"class_{w}"].astype(str)
        choropleth(ax, polygons, cls.map(CLASS_COLORS).to_numpy(), df, commands=False)
        ax.set_title(ref[f"{w}_window"], fontsize=13, fontweight="bold", color=INK)
    for ax in axes[:2]:
        _legend(ax, [(T(c), CLASS_COLORS[c]) for c in CLASS_ORDER], T("Mean rate vs mean of municipal rates · growth"), ncol=3)
    map_hotspots(df, polygons, incidents, None, ax=axes[2])
    axes[2].set_title(T("{y} hotspots", y=ref["short_window"][-4:]), fontsize=13, fontweight="bold", color=INK)
    _scalebar_north(axes[2], polygons)
    fig.suptitle(T("Serra Clara — lethal violent crime, spatial and temporal view (simulated data)"),
                 fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out, 150)


def map_performance_gap(df, polygons, out):
    df = df.sort_values("muni_id")
    fig, ax = plt.subplots(figsize=(6.6, 7.8))
    gap = df.performance_gap_pct.clip(-60, 120).to_numpy()
    norm = TwoSlopeNorm(vmin=-60, vcenter=0, vmax=120)
    cmap = LinearSegmentedColormap.from_list("gap", ["#2166ac", "#92c5de", "#f0f0f0", "#f4a582", "#b2182b"])
    choropleth(ax, polygons, cmap(norm(gap)), df)
    _label_capital(ax, df)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, shrink=0.45, pad=0.01, location="left")
    cb.set_label(T("Observed vs expected rate (%)"), fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title(T("Performance gap: violence beyond what the\nsocioeconomic context predicts"),
                 fontsize=12, fontweight="bold", color=INK)
    _scalebar_north(ax, polygons)
    _footnote(fig, T("Red = more violence than similar municipalities would predict; "
                     "blue = less. Context model: HDI, unemployment, youth share,\nurbanisation, Gini, "
                     "population (out-of-fold linear model on log rate)."))
    _save(fig, out, 160)


def map_peer_pairs(df, pairs, polygons, out):
    df = df.sort_values("muni_id")
    fig, ax = plt.subplots(figsize=(7.2, 8.2))
    faded = [matplotlib.colors.to_rgba(TIER_COLORS[t], 0.55) for t in df.cluster_tier]
    choropleth(ax, polygons, faded, df)
    xy = df.set_index("muni_id")[["lon", "lat"]]
    for _, p in pairs.iterrows():
        a, b = xy.loc[p.focal_id], xy.loc[p.peer_id]
        ax.annotate("", xy=(b.lon, b.lat), xytext=(a.lon, a.lat),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=9,
                                    shrinkA=2, shrinkB=2,
                                    linestyle="-" if p.neighbour_order == 1 else (0, (2, 2))))
        ax.plot(a.lon, a.lat, "o", ms=3.5, mfc="white", mec=INK, mew=0.8)
    _label_capital(ax, df)
    items = [(T_cluster(df[df.cluster_tier == t].cluster.iloc[0]), matplotlib.colors.to_rgba(TIER_COLORS[t], 0.55))
             for t in sorted(df.cluster_tier.unique())]
    _legend(ax, items, T("Cluster"))
    ax.set_title(T("{n} benchmark pairs: struggling municipality → similar,\nbetter-performing neighbour",
                   n=len(pairs)), fontsize=12, fontweight="bold", color=INK)
    _footnote(fig, T("○ = focal municipality (high level or rising trend). Solid arrow = shares a border; "
                     "dashed = neighbour of a neighbour."))
    _scalebar_north(ax, polygons)
    _save(fig, out, 160)


# -------------------------------------------------------------------- charts
def chart_k_selection(kdf, out):
    best = int(kdf[kdf.chosen].k.iloc[0])
    panels = [("silhouette", T("Silhouette (higher = better)")),
              ("calinski_harabasz", T("Calinski-Harabasz (higher = better)")),
              ("davies_bouldin", T("Davies-Bouldin (lower = better)")),
              ("bootstrap_stability_ari", T("Bootstrap stability, ARI (higher = better)"))]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
    for ax, (col, lab) in zip(axes, panels):
        ax.plot(kdf.k, kdf[col], color="#2166ac", lw=2, marker="o", ms=6, mfc="white", mew=1.5)
        sel = kdf[kdf.k == best]
        ax.plot(sel.k, sel[col], "o", ms=9, color="#b2182b", zorder=5)
        ax.axvspan(1.6, 2.4, color="#f2f2f2", zorder=0)
        ax.set_xlabel(T("Number of clusters (k)"))
        ax.set_xticks(kdf.k)
        ax.set_title(lab, fontsize=9.5, color=INK, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#eeeeee")
    fig.suptitle(T("Choosing k: k = {k} (red) has the best average rank on the four criteria among k ≥ 3 "
                   "(k = 2, shaded, only splits high from low)", k=best), fontsize=10.5, color=INK)
    fig.tight_layout()
    _save(fig, out, 160)


def chart_cluster_scatter(df, ref, out):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for t in sorted(df.cluster_tier.unique()):
        d = df[df.cluster_tier == t]
        ax.scatter(d.eb_mean_rate_long, d.annual_trend * 100, s=np.sqrt(d.population_last) / 6 + 8,
                   color=TIER_COLORS[t], edgecolor="white", linewidth=0.8, label=d.cluster.iloc[0], alpha=0.95)
    ax.axvline(ref["mean_T_long"], color=MUTED, lw=1, ls="--")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 40, 80, 160])
    ax.set_xticklabels(["5", "10", "20", "40", "80", "160"])
    ax.set_xlabel(T("Mean rate {w} per 100k (EB-smoothed, log scale)", w=ref["long_window"]))
    ax.set_ylabel(T("Annual trend (%/yr)"))
    ax.text(ref["mean_T_long"] * 1.03, ax.get_ylim()[1] * 0.92, T("mean of municipal rates"), color=MUTED, fontsize=8)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", ms=8, mfc=TIER_COLORS[t], mec="white",
                 label=T_cluster(df[df.cluster_tier == t].cluster.iloc[0])) for t in sorted(df.cluster_tier.unique())]
    ax.legend(handles=hs, title=T("Cluster (bubble size = population)"), fontsize=8, title_fontsize=8,
              frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title(T("Clusters in the level × trend plane"), fontsize=11, fontweight="bold", color=INK, loc="left")
    ax.set_axisbelow(True)
    ax.grid(color="#f0f0f0")
    fig.tight_layout()
    _save(fig, out, 160)


def chart_levers(levers, out):
    lv = levers.iloc[::-1]
    nice = {"response_time_min": "Faster response time", "youth_prevention_program": "Youth prevention program",
            "community_policing": "Community policing", "cctv_per_10k": "More CCTV per 10k",
            "clearance_rate_pct": "Higher case clearance", "officers_per_100k": "More officers per 100k",
            "patrol_hours_per_1k": "More patrol hours per 1k"}
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(lv))
    ax.barh(y, lv.pairs_where_peer_better_pct, color="#2166ac", height=0.6, label=T("Better neighbour is ahead"))
    ax.barh(y, -lv.pairs_where_peer_worse_pct, color="#f4a582", height=0.6, label=T("Struggling municipality is ahead"))
    labels = []
    for _, r in lv.iterrows():
        p = r.p_value_fdr
        star = "" if p == "n/a" else ("  ***" if float(p) < 0.01 else "  **" if float(p) < 0.05 else
                                      "  *" if float(p) < 0.10 else "")
        labels.append(T(nice.get(r.lever, r.lever)) + star)
    ax.set_yticks(y, labels)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-80, 80)
    ax.set_xticks([-75, -50, -25, 0, 25, 50, 75], ["75%", "50%", "25%", "0", "25%", "50%", "75%"])
    ax.set_xlabel(T("Share of benchmark pairs (ties not shown)"))
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#f0f0f0")
    ax.set_title(T("What the better-performing neighbours do differently"), fontsize=11,
                 fontweight="bold", color=INK, loc="left")
    _footnote(fig, T("Paired tests: Wilcoxon (numeric) / sign test (yes-no), Benjamini-Hochberg (FDR) adjusted. "
                     "*** p<0.01  ** p<0.05  * p<0.10"))
    _save(fig, out, 160)


def map_lisa(df, lisa, moran, polygons, out):
    """LISA cluster map + Moran scatterplot."""
    d = df.sort_values("muni_id").merge(lisa, on="muni_id")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 7.4), gridspec_kw={"width_ratios": [1.1, 1]})
    lab = d.lisa.astype(str)
    choropleth(ax, polygons, lab.map(LISA_COLORS).to_numpy(), d)
    fdr = (d.lisa_fdr.astype(str) != "Not significant").to_numpy()
    ax.add_collection(PolyCollection([p for p, f in zip(polygons, fdr) if f], facecolors="none",
                                     edgecolors=INK, linewidths=1.3))
    _label_capital(ax, d)
    cnt = lab.value_counts()
    cnt_fdr = d.lisa_fdr.astype(str).value_counts()
    names = {"High-High": T("High-High (hot spot)"), "Low-Low": T("Low-Low (cold spot)"),
             "High-Low": T("High-Low (outlier)"), "Low-High": T("Low-High (outlier)"),
             "Not significant": T("Not significant")}
    _legend(ax, [(f"{names[c]} ({cnt.get(c, 0)}; FDR {cnt_fdr.get(c, 0)})", LISA_COLORS[c]) for c in LISA_COLORS],
            T("Local Moran's I (p < 0.05, 999 permutations; black outline = also significant after FDR)"), ncol=2)
    ax.set_title(T("Statistically significant hot and cold spots"), fontsize=12, fontweight="bold", color=INK)
    _scalebar_north(ax, polygons)
    for c in LISA_COLORS:
        m = lab == c
        ax2.scatter(d.z[m], d.spatial_lag[m], s=26, color=LISA_COLORS[c] if c != "Not significant" else "#bbbbbb",
                    edgecolor="white", linewidth=0.6)
    lim = max(abs(d.z).max(), abs(d.spatial_lag).max()) * 1.08
    xs = np.array([-lim, lim])
    ax2.plot(xs, moran["moran_I"] * xs, color=INK, lw=1.4)
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.axvline(0, color=MUTED, lw=0.8)
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_aspect("equal")
    ax2.set_xlabel(T("Municipality (standardised log rate)"))
    ax2.set_ylabel(T("Average of its neighbours (spatial lag)"))
    ax2.set_title(T("Moran's I = {i} (p = {p})", i=f"{moran['moran_I']:.2f}", p=f"{moran['p_value']:.3f}"),
                  fontsize=12, fontweight="bold", color=INK, loc="left")
    for txt, (x, y) in [("HH", (0.93, 0.95)), ("LL", (0.07, 0.05)), ("HL", (0.93, 0.05)), ("LH", (0.07, 0.95))]:
        ax2.text(x, y, txt, transform=ax2.transAxes, ha="center", va="center", color=MUTED, fontsize=10, fontweight="bold")
    ax2.set_axisbelow(True)
    ax2.grid(color="#f0f0f0")
    _footnote(fig, T("Variable: EB-smoothed mean rate (log). Neighbours = municipalities sharing a border "
                     "(row-standardised). Simulated data."))
    _save(fig, out, 160)


def chart_sensitivity(res, robust, out):
    """Heatmap: % of pairs where the better neighbour is ahead, per lever and scenario."""
    nice = {"response_time_min": "Faster response time", "youth_prevention_program": "Youth prevention program",
            "community_policing": "Community policing", "cctv_per_10k": "More CCTV per 10k",
            "clearance_rate_pct": "Higher case clearance", "officers_per_100k": "More officers per 100k",
            "patrol_hours_per_1k": "More patrol hours per 1k"}
    order = list(robust.index)
    scen = list(dict.fromkeys(res.scenario))
    piv = res.pivot_table(index="lever", columns="scenario", values="peer_ahead_pct").reindex(index=order, columns=scen)
    sup = res.pivot_table(index="lever", columns="scenario", values="supports", aggfunc="first").reindex(index=order, columns=scen)
    npairs = res.groupby("scenario").pairs.first().reindex(scen)
    net = (res.assign(net=res.peer_ahead_pct - res.focal_ahead_pct)
              .pivot_table(index="lever", columns="scenario", values="net").reindex(index=order, columns=scen))
    fig, ax = plt.subplots(figsize=(16, 4.8))
    cmap = LinearSegmentedColormap.from_list("s", ["#f4a582", "#f7f7f7", "#92c5de", "#2166ac"])
    im = ax.imshow(net.to_numpy(float), cmap=cmap, vmin=-40, vmax=60, aspect="auto")
    for i in range(len(order)):
        for j in range(len(scen)):
            v = piv.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.0f}" + ("*" if sup.iat[i, j] else ""), ha="center", va="center", fontsize=7.5,
                        color="white" if net.iat[i, j] > 35 else INK, fontweight="bold" if sup.iat[i, j] else "normal")
    ax.set_xticks(range(len(scen)), [f"{s}\n(n={npairs[s]})" for s in scen], rotation=60, ha="right", fontsize=7.5)
    ylab = [f"{T(nice[l])}  —  {robust.at[l, 'supported_pct']:.0f}%" + ("  ✓" if robust.at[l, "robust"] else "")
            for l in order]
    ax.set_yticks(range(len(order)), ylab, fontsize=8.5)
    fam = res.drop_duplicates("scenario").set_index("scenario").family.reindex(scen).tolist()
    titles = {"k": T("Number of clusters"),
              "matching": T("Matching thresholds (max. context distance · max. population ratio)"),
              "one_to_one": T("One-to-one matching")}
    start = 0
    for j in range(1, len(fam) + 1):
        if j == len(fam) or fam[j] != fam[start]:
            if j < len(fam):
                ax.axvline(j - 0.5, color=INK, lw=1.2)
            ax.text((start + j - 1) / 2, -0.9, titles[fam[start]], ha="center", fontsize=8.5, color=INK)
            start = j
    ax.set_title(T("Sensitivity: % of pairs where the better neighbour is ahead"), fontsize=11,
                 fontweight="bold", color=INK, loc="left", pad=22)
    for sp in ax.spines.values():
        sp.set_visible(False)
    _footnote(fig, T("* = peer ahead and FDR-adjusted p < 0.05 in that scenario. Percentage after each lever = share of "
                     "scenarios supporting it; ✓ = robust (≥ 80%). Colour = peer-ahead minus focal-ahead."))
    _save(fig, out, 160)


def make_all_maps(df, ref, pairs, kdf, levers, data_dir: Path, fig_dir: Path, lisa=None, moran=None,
                  sens=None, robust=None):
    fig_dir.mkdir(parents=True, exist_ok=True)
    set_k(int(df.cluster_tier.max()))
    polygons = load_polygons(data_dir / "geo" / "serra_clara_municipalities.geojson")
    incidents = pd.read_csv(data_dir / "raw" / "lvc_incidents_2024.csv")
    map_overview(df, ref, polygons, incidents, fig_dir / "01_overview_triptych.png")
    map_classes(df, ref, polygons, fig_dir / "02_mean_vs_growth_classes.png")
    map_clusters(df, polygons, fig_dir / "03_cluster_map.png")
    chart_cluster_scatter(df, ref, fig_dir / "04_cluster_level_vs_trend.png")
    chart_k_selection(kdf, fig_dir / "05_choosing_k.png")
    map_performance_gap(df, polygons, fig_dir / "06_performance_gap_map.png")
    map_peer_pairs(df, pairs, polygons, fig_dir / "07_peer_pairs_map.png")
    chart_levers(levers, fig_dir / "08_what_better_neighbours_do.png")
    map_hotspots(df, polygons, incidents, fig_dir / "09_hotspots_2024.png")
    if lisa is not None:
        map_lisa(df, lisa, moran, polygons, fig_dir / "10_lisa_hotspots_moran.png")
    if sens is not None:
        chart_sensitivity(sens, robust, fig_dir / "11_sensitivity.png")
