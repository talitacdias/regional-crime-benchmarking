# Geospatial Analytics & Regional Performance Benchmarking — Python Case Study

*Case study: lethal violence in 180 municipalities — clustering regions and learning from better-performing neighbours*

**Author:** Talita Dias  
**Stack:** Python · pandas · scikit-learn · SciPy · matplotlib (no ArcGIS, GDAL or PySAL needed)  
**Data:** 100% simulated. The state, its municipalities, the people and every number are fictional.  
**Beyond crime:** the same pipeline benchmarks stores, branches, clinics or sales territories against comparable neighbours ([see how](#beyond-crime-where-this-method-creates-value)).

🗺️ **[Open the interactive map](https://YOUR-USERNAME.github.io/regional-crime-benchmarking/)** · 📓 **[Walkthrough notebook](notebooks/walkthrough.ipynb)** · 📄 **[Full analysis report](REPORT.md)** ([PDF](reports/Report_Regional_Crime_Serra_Clara.pdf))

[![tests](https://github.com/YOUR-USERNAME/regional-crime-benchmarking/actions/workflows/tests.yml/badge.svg)](https://github.com/YOUR-USERNAME/regional-crime-benchmarking/actions/workflows/tests.yml)

![Overview](outputs/figures/01_overview_triptych.png)

## The question

In crime analysis, a state-level average hides the places that need attention most. A police commander needs three answers:

1. **Where is lethal violence high, and is it getting worse or better?**
2. **Which municipalities share the same profile**, so they can get the same kind of response?
3. **When a struggling municipality has a similar neighbour that is doing better, what is that neighbour doing differently?**

The third question drives the project. Two neighbouring towns with the same income, unemployment and youth population share a geography and a context. If one has half the homicide rate of the other, the gap is a lead worth investigating.

> This project rebuilds, in open-source Python, a spatial crime analysis I originally ran in R and ArcGIS on real data (k-means with a fixed k = 4 on crime rates and growth, plus thematic maps). The data and the story here are new and fully simulated, and the method has been extended with spatial statistics, a data-driven choice of k, neighbour benchmarking and a sensitivity analysis.

## Beyond crime: where this method creates value

The pipeline is not specific to policing. It answers a question every organisation with many units has: **"which of our units are underperforming, and what are the similar units that do better doing differently?"** Swap the polygons and the columns, and the same code benchmarks stores, branches, clinics or sales territories against comparable neighbours.

| In this project | Retail / franchises | Banking / branches | Healthcare | Sales / field operations |
|---|---|---|---|---|
| Municipality | Store | Branch | Clinic / hospital | Sales territory |
| Lethal-violence rate | Sales per sq ft, shrinkage | Churn, default rate | Readmissions, wait times | Revenue per account |
| Socioeconomic context | Local income, foot traffic | Customer mix, local economy | Patient age, case mix | Market size, competition |
| Police operations (levers) | Staffing, layout, promotions | Service hours, digital adoption | Protocols, staffing ratios | Visit frequency, pricing, team tenure |
| Police command | Region / district manager | Regional office | Health network | Sales region |

What carries over directly:

* **Fair comparisons.** The context model and the peer matching compare each unit only with units that face similar conditions, so a store in a poor neighbourhood is not judged against one in a rich one.
* **Spatial thinking.** Moran's I and LISA show whether problems cluster geographically, which changes the answer from "fix this store" to "fix this region".
* **Actionable output.** Every struggling unit gets a named, comparable peer to learn from, and the levers that robustly separate good from poor performers.
* **Honest uncertainty.** The sensitivity analysis separates robust findings from fragile ones before anyone spends money on them.

## The story: the state of Serra Clara (2021–2024)

Serra Clara is a fictional coastal state with **180 municipalities**, **12.8 million people** and **12 Regional Police Commands (RPCs)**. The capital, **Porto Aurora**, sits on the east coast.

* In **2023**, four commands (RPC-03, 05, 08 and 11) piloted an **Integrated Hotspot & Community Policing (IHCP)** strategy. It combined hotspot patrols, community councils, faster dispatch and a dedicated homicide-investigation unit.
* Over the same years, the western **agro-mining frontier** grew fast in population and money, and violence grew with it.

The indicator is **Lethal Violent Crime (LVC)**: intentional homicide, robbery followed by death, and assault followed by death, per 100k inhabitants.

## Method

```
counts + population ──► rates per 100k ──► Mean_R vs Mean_T × growth ──► 4 thematic classes (map)
                               │
                               ├─► global Moran's I + LISA ──► significant hot / cold spots
                               │
                               └─► EB-smoothed level + trend ──► k-means (k chosen by the data) ──► cluster map
                                                                     │
socioeconomic context ──► expected rate ──► performance gap          │
                                                                     ▼
            adjacency (shared borders) + similar context ──► benchmark pairs ──► which levers differ?
                                                                     │
                                       other k / other thresholds ──► sensitivity ──► which findings are robust?
```

### 1. Spatial and temporal indicators (`src/indicators.py`)
For each municipality *R* and analysis window:

| Step | Definition |
|---|---|
| Rate | `LVC / population × 100,000` for each year |
| Mean_R | mean of the yearly rates of municipality *R* over the window |
| Mean_T | **unweighted** mean of Mean_R over all municipalities (the reference; it differs from the state rate, total events ÷ total population, which weights large municipalities more) |
| Growth_R | relative change of the rate from the first to the last year of the window |
| Class | Mean_R above or below Mean_T × growth above or below 0 → **4 classes** |
| Low event count | fewer than 3 events per year on average. This is a minimum-volume rule, not a significance test: at that level, going from 1 to 3 homicides counts as "+200%" without meaning anything |

Two windows are mapped, as in the original analysis: the **long view (2021–2024)** and the **recent view (2023–2024)**.

![Classes](outputs/figures/02_mean_vs_growth_classes.png)

### 2. Spatial autocorrelation (`src/spatial.py`)
Before grouping municipalities, the project tests whether violence is **spatially concentrated**:

* **Global Moran's I = 0.67 (p = 0.001):** violent municipalities clearly tend to border violent municipalities.
* **Local Moran's I (LISA)** with 999 conditional permutations finds **39 hot spots** (High-High), mostly on the western frontier and in the north-east, and **45 cold spots** (Low-Low) around the capital at p < 0.05. Because LISA runs 180 tests, p-values are also adjusted with **Benjamini-Hochberg (FDR)**: **27 hot spots and 33 cold spots** survive the correction (black outline on the map), and the overall pattern does not change.

Both are implemented directly in numpy, using the same border-sharing neighbours as the benchmarking step.

![LISA](outputs/figures/10_lisa_hotspots_moran.png)

### 3. Multivariate clustering with a data-driven k (`src/clustering.py`)
* **The features are crime outcomes only:** two level features (mean rate and latest-year rate) and one trend feature. The two level features are correlated, so level weighs more than trend; this is deliberate (severity first), and a 2-feature check (mean rate + trend, equal weight) agrees with the main solution (ARI 0.89). Police operations are deliberately left out so that they can be used *afterwards* to explain the differences, without circular reasoning.
* **Rates are empirical-Bayes smoothed** (Marshall, 1991). Small towns are shrunk towards the state level, so they don't jump between clusters because of one or two events. **The trend** is a log-linear slope over all four years.
* **Features are standardised.** The original analysis used raw counts, so k-means was dominated by the variable with the biggest numbers.
* **k is chosen with four criteria.** For k = 2..8 the project computes silhouette, Calinski-Harabasz, Davies-Bouldin and bootstrap stability (50 resamples, ARI). k = 2 scores highest, but it only splits "high" from "low" and carries no trend information, so excluding it is an **analytical decision driven by the business goal**, not by the data alone. Among k ≥ 3, **k = 5 is the best on all four criteria**, and it is almost as stable as k = 2 (bootstrap ARI 0.87, against 0.62 for the original k = 4).
* **Clusters are named automatically** from their level (compared with the mean of municipal rates) and their median trend, so the labels stay correct for any k or dataset.

![Choosing k](outputs/figures/05_choosing_k.png)

| Cluster | Municipalities | Population | Mean rate 2021–24 | Rate 2024 | Median trend | Share of state LVC | Benchmark target |
|---|---:|---:|---:|---:|---:|---:|:---:|
| 1 · Very high, rising | 33 | 2.3 M | 84.5 | 89.7 | +6.0%/yr | **44%** | ✓ |
| 2 · Medium, rising | 40 | 1.9 M | 35.5 | 45.2 | **+12.8%/yr** | 21% | ✓ |
| 3 · Medium, falling | 34 | 1.7 M | 32.6 | 27.1 | −7.8%/yr | 11% | |
| 4 · Low, stable | 35 | 4.3 M | 14.4 | 14.6 | +3.8%/yr | 20% | |
| 5 · Low, falling | 38 | 2.6 M | 12.0 | 7.2 | −19.0%/yr | 5% | |

The most severe cluster holds **18% of the population but 44% of all lethal violence**, and two thirds of its municipalities are LISA hot spots. The **Medium, rising** cluster is the early warning: its rates are close to the mean of municipal rates, but they climb about 13% a year.

| Cluster map | Level × trend |
|---|---|
| ![Clusters](outputs/figures/03_cluster_map.png) | ![Scatter](outputs/figures/04_cluster_level_vs_trend.png) |

### 4. Performance gap (`src/benchmarking.py`)
A linear model predicts the **log** of each municipality's rate from socioeconomic variables only: HDI, unemployment, youth share, urbanisation, Gini and population. It uses out-of-fold predictions, so a municipality never predicts itself.

`performance gap = observed / expected − 1`

* The model explains **58% of the variation in log-transformed rates** (10-fold cross-validation). In a **spatial cross-validation** (`GroupKFold` by police command, so each region is predicted by a model that never saw it) the R² is **46%**.
* The gap is the violence **not explained by the variables in the model**. Differences in management are one possible explanation, but the residual also contains omitted variables, measurement error, misspecification, unobserved regional features and random noise. It is a lead to investigate, not a measure of police performance.

![Gap](outputs/figures/06_performance_gap_map.png)

### 5. Neighbour benchmarking
For each municipality in a cluster that needs attention (high level or rising trend), the method looks for a peer that meets all four conditions:

1. it **shares a border** (or is a neighbour of a neighbour, if no direct neighbour qualifies);
2. it is in a **better cluster**;
3. it has a **similar socioeconomic profile** (standardised distance ≤ 1.6 on the six context variables);
4. it has a comparable size (population ratio ≤ 4×).

Then the police operations of the two municipalities in each pair are compared, with paired tests: Wilcoxon for numeric variables and the sign test for yes/no variables. The seven p-values are adjusted with **Benjamini-Hochberg (FDR)**.

**Dependence between pairs.** In the default matching a peer can serve several focal municipalities (39 distinct peers for 56 pairs, up to 4 uses each), and pairs are close on the map, so they are not fully independent and the p-values are approximate. As a check, the matching is also run **one-to-one** (Hungarian algorithm, each peer used at most once): with 52 pairs, the same robust levers stay significant after FDR correction.

![Pairs](outputs/figures/07_peer_pairs_map.png)

### 6. Sensitivity analysis (`src/sensitivity.py`)
The whole benchmarking (clustering → matching → tests) is re-run in **25 scenarios**: k = 3..7; 15 combinations of matching thresholds (maximum context distance 1.0–2.5 × maximum population ratio 2–8); and one-to-one matching for k = 3..7. A scenario **supports** a lever when the better neighbour is ahead in more pairs than the focal municipality (ties count for neither) and the FDR-adjusted p < 0.05. A lever is **robust** when at least 80% of the scenarios support it.

![Sensitivity](outputs/figures/11_sensitivity.png)

## Findings (simulated data)

**56 benchmark pairs** were found for the 73 municipalities that need attention. 34% of the pairs cross a command boundary, and those are the most useful ones, because they compare two different management styles.

![Levers](outputs/figures/08_what_better_neighbours_do.png)

* **Three levers are robust.** CCTV coverage (supported in 92% of the scenarios), response time (84%) and community policing (84%). In the main analysis, the better neighbour has more CCTV in 70% of the pairs, a faster response in 63% (median 16.2 vs 19.4 min), and community policing in 39% of the peers against 14% of the focal municipalities.
* **Case clearance and youth programmes are promising but not robust.** They are supported in some scenarios only (60% and 20%), so they are hypotheses, not conclusions.
* **Officer numbers and patrol hours do *not* consistently separate the pairs** (8% and 20% of the scenarios). In this dataset, how the police work matters more than how many police there are.
* **At command level**, the four IHCP commands are the only ones whose 2024 rate is below 22 per 100k. Three of them cut their rate by 26–38% between 2021 and 2024, while RPC-07 and RPC-04, on the western frontier, rose by 25% and 19%.

Example: **Ribeirão Fundo (RPC-04, Very high, 89/100k)** borders **Rio Alegre (RPC-03, IHCP, 17/100k)**, which has a similar socioeconomic profile. Rio Alegre answers calls in 17 minutes instead of 27, has 3.2 cameras per 10k inhabitants instead of 0.4, and runs community policing. Ribeirão Fundo does not.

> ⚠️ These comparisons show *association*, not proof of cause. In real work, each pair is a lead to investigate with the command (field visits, process mapping) before any decision is made. In this simulation the effects of some practices were **deliberately built into the data-generating process**, to show that the method can recover them, so the results are not independent empirical evidence that those practices work.

## Interactive map (GitHub Pages)

`docs/index.html` is a single file with no dependencies. You can switch layers (both class windows, clusters, performance gap, LISA hot spots), hover over a municipality for its indicators, and click a municipality that needs attention to see its benchmark peer and a side-by-side comparison of police operations.

**To publish it:** push the repository to GitHub, then go to **Settings → Pages → Build and deployment → Deploy from a branch → `main` / `/docs` → Save**. After a minute or two the map is live at `https://YOUR-USERNAME.github.io/regional-crime-benchmarking/`. Replace `YOUR-USERNAME` in the links at the top of this README (map and tests badge) with your GitHub user name.

## Repository structure

```
├── README.md
├── REPORT.md                        # analysis report (generated from the results)
├── reports/
│   └── Report_Regional_Crime_Serra_Clara.pdf   # the same report as a PDF
├── run_pipeline.py                  # simulate → indicators → spatial → clusters → benchmarking → sensitivity → maps → report
├── notebooks/
│   └── walkthrough.ipynb            # the whole analysis, step by step, with outputs
├── docs/
│   └── index.html                   # interactive map served by GitHub Pages
├── tests/                           # pytest unit tests (indicators, spatial stats, clustering, benchmarking)
├── .github/workflows/tests.yml      # runs the tests on every push
├── src/
│   ├── geometry.py                  # synthetic municipalities (Voronoi) + adjacency
│   ├── simulate.py                  # the Serra Clara story and its data-generating process
│   ├── indicators.py                # rates, Mean_R / Mean_T, growth, 4 classes, EB smoothing, trend
│   ├── spatial.py                   # global Moran's I and LISA (permutation inference)
│   ├── clustering.py                # data-driven k, k-means, hierarchical comparison, automatic names
│   ├── benchmarking.py              # performance gap, peer matching (default and one-to-one), lever tests, scorecard
│   ├── sensitivity.py               # re-runs the benchmarking under other k, thresholds and one-to-one matching
│   ├── stats_utils.py               # Benjamini-Hochberg FDR adjustment
│   ├── maps.py                      # static maps and charts (matplotlib)
│   ├── interactive.py               # self-contained HTML map
│   ├── report.py                    # Markdown report built from the results
│   └── i18n.py                      # English / Portuguese labels
├── data/
│   ├── raw/                         # municipalities, LVC counts 2021–24, police operations, incidents 2024
│   └── geo/                         # GeoJSON of municipalities (opens in QGIS / ArcGIS / GitHub) + adjacency
└── outputs/
    ├── figures/                     # all maps and charts
    ├── tables/                      # results per municipality, clusters, k selection, LISA, pairs, levers, sensitivity
    └── summary.json
```

## How to run

```bash
pip install -r requirements.txt   # exact versions used to produce the published results
python run_pipeline.py            # regenerates the data and every output (~2 min)
python run_pipeline.py --fast     # skips the sensitivity analysis and the report (~15 s)
python run_pipeline.py --no-sim   # reuses data/ (for example, after you swap in your own data)
python run_pipeline.py --lang pt  # figures, interactive map and report in Portuguese
```

The notebook runs the same steps interactively: `jupyter notebook notebooks/walkthrough.ipynb`.

Unit tests: `pip install pytest && pytest -q` (they also run automatically on GitHub Actions).

## Using real data

The pipeline only needs four inputs with the same columns as the files in `data/raw` and `data/geo`:

1. **counts**: `muni_id, year, population, lvc`
2. **municipalities**: id, name, command and the context variables
3. **police operations**: one row per municipality
4. **geometry**: a GeoJSON of the polygons. Adjacency can be derived from it, for example with `libpysal.weights.Queen.from_dataframe(gdf)`.

To convert a shapefile: `geopandas.read_file("municipalities.shp").to_crs(4326).to_file("municipalities.geojson", driver="GeoJSON")`.
The same code works for **neighbourhoods** instead of municipalities. Only the polygons change.

## Possible extensions

* Apply the pipeline to real public data (for example, Brazil's IPEA Atlas da Violência with IBGE municipal boundaries)
* A spatially constrained clustering (SKATER / max-p) to design contiguous operational regions
* A difference-in-differences estimate of the IHCP effect, using the not-yet-treated commands as controls
* A port of the pipeline to PySpark for neighbourhood-level, daily-incident data

## License
MIT. See `LICENSE`.
