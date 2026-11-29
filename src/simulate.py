"""
Simulated dataset for the fictional state of Serra Clara (2021-2024).

Story
-----
Serra Clara has 180 municipalities policed by 12 Regional Police Commands
(RPCs). In 2023 four commands piloted an *Integrated Hotspot & Community
Policing* strategy (IHCP): hotspot patrols, community councils, faster
dispatch and a dedicated homicide investigation unit. Meanwhile the western
"agro-mining frontier" grew fast in population and economic activity.

The question the analysis answers: which municipalities are in the worst
lethal-violence situation, and what are similar neighbouring municipalities
that are doing better *doing differently*?

The data-generating process below is deliberately causal (operational levers
really change crime) so the benchmarking step has a real signal to recover.
All numbers are synthetic.
"""
from __future__ import annotations

import json
from pathlib import Path as FsPath

import numpy as np
import pandas as pd
from matplotlib.path import Path
from sklearn.cluster import KMeans

from geometry import build_territory, polygon_area_km2

YEARS = [2021, 2022, 2023, 2024]
N_COMMANDS = 12
IHCP_COMMANDS = ["RPC-03", "RPC-05", "RPC-08", "RPC-11"]  # adopted in 2023

_MASC = ["Porto", "Morro", "Rio", "Campo", "Alto", "Vale", "Ribeirão", "Arraial"]
_FEM = ["Vila", "Serra", "Lagoa", "Barra", "Ponte", "Cruz", "Pedra", "Chapada"]
_ADJ = [("Verde", "Verde"), ("Alegre", "Alegre"), ("Bonito", "Bonita"), ("Claro", "Clara"),
        ("Dourado", "Dourada"), ("Grande", "Grande"), ("Velho", "Velha"), ("Azul", "Azul"),
        ("Formoso", "Formosa"), ("Novo", "Nova"), ("Branco", "Branca"), ("Belo", "Bela"),
        ("Preto", "Preta"), ("Seco", "Seca"), ("Fundo", "Funda")]
_LOC = ["do Norte", "do Sul", "das Flores", "da Mata", "do Leste", "das Pedras", "do Sertão",
        "dos Ventos", "das Palmeiras", "do Oeste", "dos Bois", "das Garças"]
_SAINTS = ["São Bento", "São Jerônimo", "São Tomé", "São Vicente", "São Lourenço", "São Caetano",
           "São Gabriel", "São Mateus", "São Félix", "São Roque", "Santa Inês", "Santa Luzia",
           "Santa Rita", "Santa Teresa", "Santa Helena", "Santa Cecília", "Santa Quitéria",
           "Nova Esperança", "Nova Aliança", "Nova Vitória", "Nova Canaã", "Bom Sucesso", "Bom Retiro"]


def _names(n, rng):
    """Fictional, grammatically consistent Brazilian-style municipality names."""
    pool = [f"{p} {a[0]}" for p in _MASC for a in _ADJ] + [f"{p} {a[1]}" for p in _FEM for a in _ADJ]
    pool += [f"{p} {l}" for p in _MASC + _FEM for l in _LOC]
    pool += _SAINTS + [f"{s} {l}" for s in _SAINTS for l in _LOC]
    famous = {"Porto Alegre", "Porto Velho", "Campo Grande", "Vila Velha", "Rio Verde", "Rio Claro",
              "Rio Branco", "Ribeirão Preto", "Serra Clara", "Alto Alegre", "Vale Verde", "Rio Grande",
              "Campo Belo", "Lagoa Santa", "Ponte Preta", "Barra Mansa"}
    pool = sorted(set(pool) - famous)
    rng.shuffle(pool)
    return pool[:n]


def _smooth_field(xy, rng, n_bumps=14, scale=1.3):
    """Spatially autocorrelated field (sum of Gaussian bumps), standardised."""
    lo, hi = xy.min(0), xy.max(0)
    centers = rng.uniform(lo, hi, (n_bumps, 2))
    w = rng.normal(0, 1, n_bumps)
    d2 = ((xy[:, None, :] - centers[None]) ** 2).sum(-1)
    f = (w * np.exp(-d2 / (2 * scale ** 2))).sum(1)
    return (f - f.mean()) / f.std()


def _z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def simulate(out_dir: str | FsPath = "data", seed: int = 2024):
    rng = np.random.default_rng(seed)
    out = FsPath(out_dir)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "geo").mkdir(parents=True, exist_ok=True)

    polygons, cent, adjacency, outline, cap = build_territory(seed=7)
    n = len(polygons)
    area = np.array([polygon_area_km2(p) for p in polygons])
    d_cap = np.hypot(*(cent - cent[cap]).T)

    # ---------------------------------------------------------------- commands
    km = KMeans(N_COMMANDS, n_init=20, random_state=3).fit(cent)
    # order commands north->south, west->east so codes look tidy
    order = np.lexsort((km.cluster_centers_[:, 0], -np.round(km.cluster_centers_[:, 1])))
    remap = {old: new for new, old in enumerate(order)}
    command = np.array([f"RPC-{remap[c] + 1:02d}" for c in km.labels_])

    frontier = (cent[:, 0] < np.percentile(cent[:, 0], 28)) & (cent[:, 1] > np.percentile(cent[:, 1], 30))

    # -------------------------------------------------------------- population
    urban = np.exp(-d_cap / 1.4)  # metro gravity
    pop = np.exp(rng.normal(9.9, 0.75, n)) * (1 + 6 * urban) * (area / np.median(area)) ** 0.25
    hubs = rng.choice(np.where(d_cap > 2.5)[0], 6, replace=False)
    pop[hubs] *= rng.uniform(5, 10, 6)
    pop[cap] = 2_450_000
    pop = np.round(pop).astype(int)
    pop_growth = 0.006 + 0.004 * urban + 0.022 * frontier + rng.normal(0, 0.003, n)

    # ---------------------------------------------------- socioeconomic context
    f1, f2, f3 = (_smooth_field(cent, rng) for _ in range(3))
    hdi = np.clip(0.655 + 0.035 * f1 + 0.05 * urban + 0.006 * np.log(pop / 1e4) + rng.normal(0, 0.012, n), 0.53, 0.82)
    unemployment = np.clip(12.5 - 60 * (hdi - 0.66) + 1.6 * f2 + rng.normal(0, 1.0, n), 4, 24)
    youth_share = np.clip(25.5 + 1.6 * f3 + 2.0 * frontier + rng.normal(0, 0.8, n), 20, 33)
    urbanization = np.clip(45 + 40 * urban + 6 * np.log(pop / 2e4) + rng.normal(0, 6, n), 18, 100)
    gini = np.clip(0.50 + 0.025 * f2 + 0.015 * urban + rng.normal(0, 0.012, n), 0.40, 0.65)

    # ------------------------------------------------------ police operations
    cmd_ids = sorted(set(command))
    cmd_eff = {c: rng.normal(0, 1, 4) for c in cmd_ids}
    ce = np.array([cmd_eff[c] for c in command])
    ihcp = np.isin(command, IHCP_COMMANDS)

    officers = np.clip(250 + 35 * ce[:, 0] + 20 * urban + rng.normal(0, 25, n), 140, 420)
    patrol_hours = np.clip(38 + 7 * ce[:, 1] + 10 * ihcp + rng.normal(0, 5, n), 15, 80)       # per 1k inhab./month
    response_time = np.clip(17 + 3.5 * ce[:, 2] + 0.0011 * area - 0.02 * (officers - 250)
                            - 4.5 * ihcp + rng.normal(0, 2.5, n), 6, 45)                      # minutes
    clearance = np.clip(32 + 6 * ce[:, 3] + 16 * ihcp + rng.normal(0, 6, n), 8, 80)            # % LVC solved
    community = ihcp | (rng.uniform(size=n) < 0.12)
    cctv = np.clip(np.exp(rng.normal(0.4, 0.6, n)) * (0.5 + urban) + 1.2 * ihcp, 0, 12)        # cameras per 10k
    youth_prog = rng.uniform(size=n) < (0.25 + 0.35 * ihcp)

    # ---------------------------------------------- lethal violent crime (LVC)
    spatial = _smooth_field(cent, rng, n_bumps=10, scale=1.0)
    base = (3.25
            + 0.22 * _z(unemployment) + 0.16 * _z(youth_share) - 0.12 * _z(hdi)
            + 0.14 * _z(np.log(pop)) + 0.18 * _z(gini) + 0.22 * spatial
            - 0.04 * _z(officers) + 0.22 * _z(response_time) - 0.24 * _z(clearance)
            - 0.06 * _z(cctv)
            + rng.normal(0, 0.12, n))

    rows = []
    for t, y in enumerate(YEARS):
        trend = 0.03 * t + 0.10 * frontier * t
        program = np.zeros(n)
        if y >= 2023:
            k = y - 2022  # 1 in 2023, 2 in 2024
            program = (-0.12 * k) * ihcp - 0.06 * k * community - 0.04 * k * youth_prog
            program += -0.035 * k * _z(clearance) * ihcp
        log_rate = base + trend + program + rng.normal(0, 0.06, n)
        p_t = np.round(pop * (1 + pop_growth) ** t).astype(int)
        mu = np.exp(log_rate) * p_t / 1e5
        lam = rng.gamma(30, mu / 30)  # overdispersion
        lvc = rng.poisson(lam)
        rows.append(pd.DataFrame({"muni_id": np.arange(n), "year": y, "population": p_t, "lvc": lvc}))
    crime = pd.concat(rows, ignore_index=True)

    # ----------------------------------------------------------- save tables
    names = _names(n, rng)
    names[cap] = "Porto Aurora"
    muni = pd.DataFrame({
        "muni_id": np.arange(n), "name": names, "command": command,
        "is_capital": np.arange(n) == cap, "frontier_region": frontier,
        "lon": cent[:, 0].round(5), "lat": cent[:, 1].round(5), "area_km2": area.round(1),
        "hdi": hdi.round(3), "unemployment_pct": unemployment.round(1),
        "youth_share_pct": youth_share.round(1), "urbanization_pct": urbanization.round(1),
        "gini": gini.round(3),
    })
    ops = pd.DataFrame({
        "muni_id": np.arange(n), "command": command,
        "officers_per_100k": officers.round(0), "patrol_hours_per_1k": patrol_hours.round(1),
        "response_time_min": response_time.round(1), "clearance_rate_pct": clearance.round(1),
        "community_policing": community, "youth_prevention_program": youth_prog,
        "cctv_per_10k": cctv.round(2), "ihcp_strategy_2023": ihcp,
    })
    adj = pd.DataFrame(sorted(adjacency), columns=["muni_a", "muni_b"])

    muni.to_csv(out / "raw" / "municipalities.csv", index=False)
    crime.to_csv(out / "raw" / "lvc_counts_2021_2024.csv", index=False)
    ops.to_csv(out / "raw" / "police_operations_2024.csv", index=False)
    adj.to_csv(out / "geo" / "adjacency.csv", index=False)
    _write_geojson(out / "geo" / "serra_clara_municipalities.geojson", polygons, muni)

    inc = _incidents(rng, polygons, crime[crime.year == 2024].lvc.to_numpy(), cap)
    inc.to_csv(out / "raw" / "lvc_incidents_2024.csv", index=False)
    return muni, crime, ops, adj, polygons


def _incidents(rng, polygons, counts, cap):
    """Point events inside each municipality, concentrated around 1-6 urban nuclei."""
    recs = []
    for i, (poly, k) in enumerate(zip(polygons, counts)):
        if k == 0:
            continue
        path = Path(poly)
        lo, hi = poly.min(0), poly.max(0)
        n_nuc = 6 if i == cap else rng.integers(1, 4)
        nuclei = []
        while len(nuclei) < n_nuc:
            c = rng.uniform(lo, hi)
            if path.contains_point(c):
                nuclei.append(c)
        nuclei = np.array(nuclei)
        sd = 0.12 * (hi - lo).mean()
        got = 0
        while got < k:
            c = nuclei[rng.integers(len(nuclei))]
            p = c + rng.normal(0, sd, 2)
            if path.contains_point(p):
                recs.append((i, p[0], p[1]))
                got += 1
    df = pd.DataFrame(recs, columns=["muni_id", "lon", "lat"])
    df.insert(0, "incident_id", np.arange(len(df)))
    df["lon"] = df.lon.round(5)
    df["lat"] = df.lat.round(5)
    return df


def _write_geojson(path, polygons, muni):
    feats = []
    for poly, (_, r) in zip(polygons, muni.iterrows()):
        ring = np.vstack([poly, poly[:1]]).round(5).tolist()
        feats.append({
            "type": "Feature",
            "properties": {"muni_id": int(r.muni_id), "name": r["name"], "command": r.command},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f, ensure_ascii=False)


if __name__ == "__main__":
    simulate()
