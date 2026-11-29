"""
End-to-end pipeline:  simulate -> indicators -> clustering -> benchmarking -> maps.

    python run_pipeline.py            # everything, outputs in ./outputs
    python run_pipeline.py --no-sim   # reuse data already in ./data
    python run_pipeline.py --lang pt  # figures, map and report in Portuguese
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from benchmarking import (command_scorecard, find_peers, lever_summary, pair_dependence,  # noqa: E402
                          performance_gap)
from clustering import cluster_profile, run_clustering  # noqa: E402
from indicators import build_indicators  # noqa: E402
from sensitivity import run_sensitivity  # noqa: E402
from spatial import run_spatial  # noqa: E402
from simulate import YEARS, simulate  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "outputs"


def load_data():
    muni = pd.read_csv(DATA / "raw" / "municipalities.csv")
    counts = pd.read_csv(DATA / "raw" / "lvc_counts_2021_2024.csv")
    ops = pd.read_csv(DATA / "raw" / "police_operations_2024.csv")
    adj = pd.read_csv(DATA / "geo" / "adjacency.csv")
    return muni, counts, ops, adj


def assemble(muni, counts, ops):
    first, last = YEARS[0], YEARS[-1]
    ind, ref = build_indicators(counts, YEARS)
    wide_lvc = counts.pivot(index="muni_id", columns="year", values="lvc")
    wide_pop = counts.pivot(index="muni_id", columns="year", values="population")
    extra = pd.DataFrame({
        f"lvc_{last}": wide_lvc[last], f"population_{last}": wide_pop[last],
        "lvc_first": wide_lvc[first], "population_first": wide_pop[first],
        "population_last": wide_pop[last],
    }).reset_index()
    df = (muni.merge(ops.drop(columns="command"), on="muni_id")
              .merge(ind, on="muni_id").merge(extra, on="muni_id"))
    df["log_population"] = np.log(df[f"population_{last}"])
    return df, ref


def main(resimulate: bool = True, lang: str = "en", sensitivity: bool = True):
    import i18n
    i18n.set_lang(lang)
    last = YEARS[-1]
    if resimulate:
        simulate(DATA)
    muni, counts, ops, adj = load_data()
    df, ref = assemble(muni, counts, ops)

    clusters, diag = run_clustering(df, last)
    base = df.copy()  # before clustering: used by the sensitivity analysis
    df = df.merge(clusters, on="muni_id")

    moran, lisa = run_spatial(df, adj)

    gap, coefs, r2 = performance_gap(df, last)  # r2: dict with random-CV and spatial-CV R² (log scale)
    df = df.merge(gap, on="muni_id")

    pairs = find_peers(df, adj)
    levers = lever_summary(pairs)
    dependence = pair_dependence(pairs)
    pairs_1to1 = find_peers(df, adj, one_to_one=True)   # each peer used at most once
    levers_1to1 = lever_summary(pairs_1to1)
    profile = cluster_profile(df, last)
    scorecard = command_scorecard(df, last)
    sens = robust = None
    if sensitivity:
        sens, robust = run_sensitivity(base, adj, last, diag["k"])

    tables = OUT / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / "municipality_results.csv", index=False)
    profile.to_csv(tables / "cluster_profile.csv")
    pairs.to_csv(tables / "peer_pairs.csv", index=False)
    levers.to_csv(tables / "lever_summary.csv", index=False)
    pairs_1to1.to_csv(tables / "peer_pairs_one_to_one.csv", index=False)
    levers_1to1.to_csv(tables / "lever_summary_one_to_one.csv", index=False)
    scorecard.to_csv(tables / "command_scorecard.csv")
    diag["k_selection"].to_csv(tables / "k_selection.csv", index=False)
    lisa.to_csv(tables / "lisa_local_moran.csv", index=False)
    if sens is not None:
        sens.to_csv(tables / "sensitivity_scenarios.csv", index=False)
        robust.to_csv(tables / "sensitivity_robustness.csv")

    summary = {
        "reference": ref,
        "clustering": {k: v for k, v in diag.items() if k != "k_selection"},
        "context_model": {**r2, "coefficients": coefs.round(3).to_dict()},
        "pair_dependence": dependence,
        "pair_dependence_one_to_one": pair_dependence(pairs_1to1),
        "peer_pairs": int(len(pairs)),
        "focal_candidates": int(df.cluster_focal.sum()),
        "global_moran": moran,
        "lisa_counts": lisa.lisa.value_counts().to_dict(),
        "lisa_counts_fdr": lisa.lisa_fdr.value_counts().to_dict(),
        "robust_levers": [] if robust is None else robust.index[robust.robust].tolist(),
        "class_counts_long": df.class_long.value_counts().to_dict(),
        "class_counts_short": df.class_short.value_counts().to_dict(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))

    from maps import make_all_maps  # imported late: plotting is optional for the analysis
    from interactive import build_interactive_map

    make_all_maps(df, ref, pairs, diag["k_selection"], levers, DATA, OUT / "figures",
                  lisa=lisa, moran=moran, sens=sens, robust=robust)
    html_name = "mapa_interativo_serra_clara.html" if lang == "pt" else "serra_clara_interactive_map.html"
    build_interactive_map(df, ref, pairs, DATA, OUT / html_name, lisa=lisa)
    # GitHub Pages serves docs/index.html (Settings -> Pages -> Deploy from branch -> /docs)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "index.html").write_text((OUT / html_name).read_text(encoding="utf-8"), encoding="utf-8")
    (ROOT / "docs" / ".nojekyll").write_text("")
    from report import build_report
    if not sensitivity:
        print("--fast: report not rebuilt (it needs the sensitivity analysis)")
        return df, pairs, levers
    build_report(df, ref, pairs, levers, profile, scorecard, summary, ROOT, lang,
                 lisa=lisa, moran=moran, k_table=diag["k_selection"], robust=robust, sens=sens,
                 levers_1to1=levers_1to1)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return df, pairs, levers


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sim", action="store_true", help="reuse existing data/ instead of re-simulating")
    ap.add_argument("--lang", choices=["en", "pt"], default="en", help="language of figures, map and report")
    ap.add_argument("--fast", action="store_true", help="skip the sensitivity analysis (~60 s) and the report")
    args = ap.parse_args()
    main(resimulate=not args.no_sim, lang=args.lang, sensitivity=not args.fast)
