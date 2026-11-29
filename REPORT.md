# Analysis report — Lethal violent crime in Serra Clara (2021–2024)

**Author:** Talita Dias · **Data:** 100% simulated (fictional state, municipalities and numbers) · **Code:** `python run_pipeline.py` · **Walkthrough:** [notebook](notebooks/walkthrough.ipynb)

![Overview](outputs/figures/01_overview_triptych.png)

## 1. Executive summary

- Serra Clara recorded **4,199 lethal violent crimes (LVC) in 2024**, a rate of **32.9 per 100k inhabitants** (32.3 in 2021). The state rate hides a large gap between municipalities.
- **Violence is spatially concentrated:** the global Moran's I is 0.67 (p = 0.001). The LISA analysis found **39 municipalities in hot spots** (High-High) and 45 in cold spots (Low-Low); 27 and 33 remain significant after the multiple-testing (FDR) correction.
- **The number of clusters was chosen by the data: k = 5.** It has the best average rank on four criteria (silhouette, Calinski-Harabasz, Davies-Bouldin and bootstrap stability) among k ≥ 3. The original analysis used a fixed k = 4.
- The most severe cluster, **1 · Very high, rising**, has 33 municipalities: **18% of the population** and **44% of the state's lethal violence**. **2 · Medium, rising** is the early warning: rates not yet extreme, but climbing.
- The **western agro-mining frontier** concentrates the problem: 39% of its municipalities are in the most severe cluster, against 13% in the rest of the state.
- In the **commands with the IHCP strategy**, the rate fell from 16.3 to 11.9 per 100k between 2021 and 2024. In the other commands it went from 40.6 to 43.7.
- **56 benchmark pairs** were formed (struggling municipality × similar, better-performing neighbour). Across 25 sensitivity scenarios, the **robust** findings are **CCTV coverage**, **community policing** and **response time**: the better neighbour is ahead on them, significant after FDR correction, in at least 84% of the scenarios, including when each peer is used only once. **Officer numbers and patrol hours do not consistently separate the pairs.**

## 2. Context and data

Serra Clara is a fictional state with **180 municipalities**, **12.8 million people** and **12 Regional Police Commands (RPCs)**. The capital is **Porto Aurora**, on the east coast. The simulated story has two threads:

1. In 2023, four commands (RPC-03, 05, 08 and 11) adopted the **Integrated Hotspot & Community Policing (IHCP)** strategy: hotspot patrols, community councils, faster dispatch and a dedicated homicide-investigation unit.
2. Over the same years, the **western agro-mining frontier** grew fast in population and money, and violence grew with it.

| Dataset | Content |
|---|---|
| `data/raw/lvc_counts_2021_2024.csv` | LVC cases and population by municipality and year |
| `data/raw/municipalities.csv` | Command, coordinates, area and context (HDI, unemployment, youth share, urbanisation, Gini) |
| `data/raw/police_operations_2024.csv` | Staffing, patrol, response time, clearance, CCTV, programmes |
| `data/raw/lvc_incidents_2024.csv` | Geocoded 2024 incidents (hotspot map) |
| `data/geo/serra_clara_municipalities.geojson` | Municipality polygons (open in QGIS, ArcGIS or GitHub) |

## 3. Methodology

1. **Rate per 100k** for each municipality and year.
2. **Municipal mean vs the mean of all municipalities × growth:** thematic map with 4 classes, drawn for two windows (2021-2024 and 2023-2024). The reference is the unweighted mean of municipal rates (not the state rate, which weights by population). Municipalities with fewer than 3 events per year on average are labelled "low event count": a minimum-volume rule, not a significance test.
3. **Spatial autocorrelation:** global Moran's I and Local Moran's I (LISA), with border-sharing neighbours and 999 permutations. LISA p-values are also adjusted for multiple testing (Benjamini-Hochberg, FDR).
4. **k-means clustering** on the level and trend of the rates, empirical-Bayes smoothed and standardised. **k is chosen by the data** and the result is compared with hierarchical clustering.
5. **Performance gap:** a model predicts the log rate of each municipality from its socioeconomic context only. The gap is the violence **not explained by the variables in the model**.
6. **Neighbour benchmarking:** each municipality in a cluster that needs attention (high level or rising trend) is paired with a neighbour in a better cluster and with a similar socioeconomic profile. Their police operations are then compared with paired tests, with FDR-adjusted p-values.
7. **Sensitivity analysis:** the whole benchmarking is re-run with other values of k, other matching thresholds and one-to-one matching.

Technical details are in the [README](README.md).

## 4. Results

### 4.1 State trend

| Year | LVC cases | Population | Rate per 100k |
|---|---|---|---|
| 2021 | 4,001 | 12,403,035 | 32.3 |
| 2022 | 4,037 | 12,526,144 | 32.2 |
| 2023 | 4,351 | 12,651,146 | 34.4 |
| 2024 | 4,199 | 12,778,088 | 32.9 |

### 4.2 Municipal mean vs the mean of all municipalities × growth

![Classes](outputs/figures/02_mean_vs_growth_classes.png)

| Class | 2021-2024 | 2023-2024 |
|---|---|---|
| Below mean · falling | 52 | 49 |
| Above mean · rising | 39 | 31 |
| Below mean · rising | 37 | 37 |
| Above mean · falling | 27 | 35 |
| Low event count | 25 | 28 |

In the long view, **39 municipalities are above the mean and rising**, the most serious situation.

### 4.3 Spatial autocorrelation (Moran's I and LISA)

![LISA](outputs/figures/10_lisa_hotspots_moran.png)

The **global Moran's I = 0.67** (expected value with no spatial pattern: -0.006; p = 0.001) shows that violent municipalities tend to border violent municipalities. Violence is not scattered at random, which is why it makes sense to look at regions and not only at single municipalities.

| LISA category | Municipalities (p < 0.05) | After FDR correction |
|---|---|---|
| High-High | 39 | 27 |
| Low-Low | 45 | 33 |
| High-Low | 1 | 0 |
| Low-High | 0 | 0 |
| Not significant | 95 | 120 |

44% of the hot spots (High-High) are on the western frontier, and 56% of them belong to the most severe cluster. Porto Aurora is classified as "Low-Low".

Because LISA runs one test per municipality (180 tests), some p < 0.05 results may appear by chance. After the Benjamini-Hochberg (FDR) correction, 27 hot spots and 33 cold spots remain significant; they have a black outline on the map. The overall pattern (hot west and north-east, cold area around the capital) does not change.

### 4.4 How many clusters?

![Choosing k](outputs/figures/05_choosing_k.png)

| k | Silhouette | Calinski-Harabasz | Davies-Bouldin | Bootstrap stability (ARI) | Smallest cluster | Mean rank (k ≥ 3) |
|---|---|---|---|---|---|---|
| 2 | 0.449 | 219.8 | 0.825 | 0.88 | 88 | — |
| 3 | 0.358 | 180.4 | 0.985 | 0.69 | 42 | 3.25 |
| 4 | 0.351 | 174.0 | 0.925 | 0.62 | 41 | 4.25 |
| **5** ✓ | 0.384 | 195.2 | 0.862 | 0.87 | 33 | 1.00 |
| 6 | 0.353 | 181.8 | 0.893 | 0.68 | 23 | 2.50 |
| 7 | 0.335 | 175.7 | 0.957 | 0.64 | 16 | 4.50 |
| 8 | 0.324 | 171.5 | 0.947 | 0.58 | 13 | 5.50 |

k = 2 has the highest silhouette, but it only separates high-rate from low-rate municipalities and carries no information on the trend. Among k ≥ 3, **k = 5 wins on all four criteria** and is almost as stable as k = 2 when the data are resampled. Agreement with Ward hierarchical clustering is ARI = 0.60.

The clustering uses two level features (mean rate and latest-year rate) and one trend feature. Because the two level features are correlated, level weighs more than trend, which is deliberate (severity first). As a check, the clustering was re-run with only two features (mean rate and trend, equal weight): agreement with the main solution is ARI = 0.89.

### 4.5 Violence profiles (clusters)

![Clusters](outputs/figures/03_cluster_map.png)

| Cluster | Municipalities | Population (M) | Mean rate 2021-2024 | Rate 2024 | Median trend (%/yr) | % of state LVC | Benchmark target |
|---|---|---|---|---|---|---|---|
| 1 · Very high, rising | 33 | 2.3 | 84.5 | 89.7 | +6.0 | 44.2 | Yes |
| 2 · Medium, rising | 40 | 1.9 | 35.5 | 45.2 | +12.8 | 20.6 | Yes |
| 3 · Medium, falling | 34 | 1.7 | 32.6 | 27.1 | -7.8 | 10.6 | No |
| 4 · Low, stable | 35 | 4.3 | 14.4 | 14.6 | +3.8 | 19.6 | No |
| 5 · Low, falling | 38 | 2.6 | 12.0 | 7.2 | -19.0 | 5.0 | No |

- **1 · Very high, rising** (33 municipalities, 44% of state LVC) — the immediate priority. It has the highest rates in the state, and they are not falling.
- **2 · Medium, rising** (40 municipalities, 21% of state LVC) — the prevention window. Rates are not yet extreme, but they are climbing.
- **3 · Medium, falling** (34 municipalities, 11% of state LVC) — improving, and a natural source of good practices for its neighbours.
- **4 · Low, stable** (35 municipalities, 20% of state LVC) — low and stable. Keep monitoring.
- **5 · Low, falling** (38 municipalities, 5% of state LVC) — improving, and a natural source of good practices for its neighbours.

Cluster names are generated automatically from the level (compared with the mean of municipal rates) and the median trend.

![Level × trend](outputs/figures/04_cluster_level_vs_trend.png)

### 4.6 Regional Police Commands

| Command | Municipalities | Rate 2021 | Rate 2024 | Change (%) | Priority municipalities | IHCP | Response (min) | Clearance (%) |
|---|---|---|---|---|---|---|---|---|
| RPC-10 | 10 | 70.4 | 80.3 | +14.1 | 8 | No | 22.5 | 16.7 |
| RPC-04 | 12 | 65.0 | 77.5 | +19.2 | 9 | No | 23.7 | 43.3 |
| RPC-02 | 22 | 64.0 | 65.6 | +2.5 | 16 | No | 16.3 | 31.2 |
| RPC-07 | 15 | 51.5 | 64.6 | +25.4 | 13 | No | 14.6 | 25.0 |
| RPC-01 | 8 | 60.6 | 59.8 | -1.3 | 6 | No | 22.9 | 28.3 |
| RPC-12 | 10 | 26.8 | 31.9 | +19.0 | 4 | No | 21.0 | 42.1 |
| RPC-09 | 12 | 29.6 | 31.4 | +6.1 | 7 | No | 21.5 | 30.0 |
| RPC-06 | 20 | 25.7 | 25.3 | -1.6 | 6 | No | 15.3 | 39.2 |
| RPC-03 | 10 | 20.6 | 21.2 | +2.9 | 2 | Yes | 18.1 | 46.7 |
| RPC-11 | 17 | 25.5 | 15.7 | -38.4 | 2 | Yes | 13.3 | 31.5 |
| RPC-05 | 18 | 13.2 | 9.8 | -25.8 | 0 | Yes | 13.8 | 49.2 |
| RPC-08 | 26 | 13.5 | 9.5 | -29.6 | 0 | Yes | 16.2 | 49.8 |

The four IHCP commands are the only ones with a 2024 rate below 25 per 100k. The largest increases were in RPC-07 (+25.4%) and RPC-04 (+19.2%), both on the western frontier.

### 4.7 Performance gap

The socioeconomic context model explains 58% of the variation in **log-transformed** rates, based on out-of-fold predictions (10-fold cross-validation). In a **spatial** cross-validation, where each Regional Police Command is predicted by a model that never saw that region, the R² drops to 46%: the model generalises to new regions, but less precisely.

The gap is the violence **not explained by the variables in the model**. Differences in police management are one possible explanation, but not the only one: the residual also contains omitted variables, measurement error, model misspecification, unobserved regional features and random variation. The municipalities below have much more violence than their socioeconomic context predicts:

![Gap](outputs/figures/06_performance_gap_map.png)

| Municipality | Command | Cluster | Observed rate | Expected rate | Gap (%) |
|---|---|---|---|---|---|
| Lagoa dos Ventos | RPC-06 | 3 · Medium, falling | 24.7 | 8.7 | +185 |
| Porto Verde | RPC-01 | 1 · Very high, rising | 78.2 | 27.5 | +185 |
| Vale Belo | RPC-10 | 1 · Very high, rising | 137.6 | 56.2 | +145 |
| Cruz Nova | RPC-01 | 2 · Medium, rising | 40.4 | 16.5 | +144 |
| Vale Fundo | RPC-01 | 3 · Medium, falling | 62.4 | 25.7 | +143 |
| Porto Bonito | RPC-07 | 3 · Medium, falling | 39.3 | 16.4 | +139 |
| Ribeirão Fundo | RPC-04 | 1 · Very high, rising | 89.2 | 37.7 | +136 |
| Ribeirão Verde | RPC-01 | 1 · Very high, rising | 64.7 | 27.6 | +134 |
| Arraial das Palmeiras | RPC-09 | 2 · Medium, rising | 31.2 | 13.6 | +130 |
| Alto das Garças | RPC-02 | 1 · Very high, rising | 82.0 | 38.7 | +112 |

### 4.8 What the better-performing neighbours do differently

![Pairs](outputs/figures/07_peer_pairs_map.png)

56 pairs were formed for the 73 municipalities in clusters that need attention. The others have no neighbour with a similar context in a better cluster. 34% of the pairs cross a command boundary, which makes it possible to compare different management styles.

![Levers](outputs/figures/08_what_better_neighbours_do.png)

| Operational lever | Better peer vs focal (median or share) | % pairs peer ahead | % pairs focal ahead | p-value | p-value (FDR) |
|---|---|---|---|---|---|
| CCTV per 10k | 1.5 vs 1.0 | 69.6 | 30.4 | 0.00315 | 0.011 |
| Response time (min) | 16.2 vs 19.4 | 62.5 | 35.7 | 0.00862 | 0.0201 |
| Case clearance (%) | 36.2 vs 29.3 | 60.7 | 39.3 | 0.0257 | 0.0449 |
| Patrol hours per 1k | 36.3 vs 33.3 | 58.9 | 39.3 | 0.105 | 0.122 |
| Officers per 100k | 265.0 vs 249.5 | 57.1 | 42.9 | 0.189 | 0.189 |
| Community policing | 39% vs 14% | 30.4 | 5.4 | 0.00258 | 0.011 |
| Youth prevention program | 38% vs 20% | 30.4 | 12.5 | 0.0639 | 0.0895 |

**Dependence between pairs.** The 56 pairs use 39 distinct peers: 11 of them serve more than one focal municipality (up to 4 times), 6 municipalities appear in both roles, and pairs are close on the map (35 share a border and 21 are neighbours of neighbours). The pairs are therefore not fully independent observations, and the p-values should be read as approximate. As a check, the matching was re-run **one-to-one** (Hungarian algorithm: each peer used at most once), giving 52 pairs:

| Operational lever | % pairs peer ahead | % pairs focal ahead | p-value (FDR) |
|---|---|---|---|
| CCTV per 10k | 73.1 | 26.9 | 0.00454 |
| Response time (min) | 65.4 | 34.6 | 0.00601 |
| Case clearance (%) | 67.3 | 32.7 | 0.00601 |
| Patrol hours per 1k | 53.8 | 44.2 | 0.269 |
| Officers per 100k | 63.5 | 36.5 | 0.0858 |
| Community policing | 28.8 | 7.7 | 0.0336 |
| Youth prevention program | 32.7 | 11.5 | 0.0486 |

The robust levers (**CCTV coverage**, **community policing** and **response time**) remain significant with one-to-one matching, so those results do not depend on reusing peers. Case clearance and youth prevention programmes also reach significance here, but not consistently across the other scenarios (section 4.9). The spatial dependence between nearby pairs remains and is not removed by this check.

**Example:** **Ribeirão Fundo** (RPC-04, 1 · Very high, rising, 89.2 per 100k) borders **Rio Alegre** (RPC-03, 16.6 per 100k), which has a similar socioeconomic profile. The differences in police operations:

- Response time: 27.3 min in the focal municipality and 16.9 min in the peer.
- CCTV per 10k inhabitants: 0.4 and 3.2.
- Case clearance: 40% and 52%.
- Community policing: No in the focal municipality and Yes in the peer.

Pairs with the highest focal rates:

| Focal municipality | Rate | Benchmark peer | Peer rate | Response (min) focal → peer | CCTV/10k focal → peer | Community policing focal → peer |
|---|---|---|---|---|---|---|
| Vale Belo (RPC-10) | 137.6 | Chapada Bela (RPC-10) | 46.9 | 23.0 → 17.2 | 0.6 → 1.5 | No → No |
| Pedra Bela (RPC-07) | 108.8 | Lagoa Seca (RPC-07) | 51.9 | 17.0 → 17.5 | 0.8 → 1.4 | No → No |
| Nova Aliança (RPC-02) | 93.9 | Cruz Preta (RPC-02) | 31.9 | 13.2 → 12.9 | 1.4 → 1.5 | No → No |
| Ribeirão Fundo (RPC-04) | 89.2 | Rio Alegre (RPC-03) | 16.6 | 27.3 → 16.9 | 0.4 → 3.2 | No → Yes |
| São Roque da Mata (RPC-04) | 85.4 | Campo do Oeste (RPC-04) | 43.4 | 25.9 → 18.8 | 0.6 → 0.6 | No → No |
| São Roque do Leste (RPC-10) | 83.9 | Chapada das Garças (RPC-10) | 51.5 | 25.2 → 23.8 | 1.0 → 0.6 | Yes → No |
| Serra dos Bois (RPC-02) | 82.4 | Pedra do Norte (RPC-03) | 44.1 | 14.0 → 23.8 | 0.6 → 2.0 | Yes → Yes |
| Porto Verde (RPC-01) | 78.2 | São Vicente dos Bois (RPC-03) | 11.1 | 26.3 → 15.4 | 2.9 → 2.3 | No → Yes |
| Rio Bonito (RPC-02) | 78.0 | Cruz Preta (RPC-02) | 31.9 | 15.6 → 12.9 | 2.7 → 1.5 | No → No |
| Rio das Flores (RPC-07) | 76.9 | Vale Bonito (RPC-07) | 43.2 | 15.7 → 11.8 | 0.6 → 1.1 | No → No |
| Arraial Preto (RPC-10) | 73.5 | Nova Vitória das Garças (RPC-10) | 45.9 | 18.7 → 22.9 | 0.4 → 2.8 | No → No |
| Morro Claro (RPC-07) | 71.6 | Santa Helena dos Ventos (RPC-07) | 49.1 | 15.8 → 13.3 | 0.5 → 1.3 | No → No |

The full table is in `outputs/tables/peer_pairs.csv`. The interactive map (`docs/index.html`, published with GitHub Pages) shows each comparison when you click a municipality.

### 4.9 Sensitivity: do the findings hold?

The whole benchmarking (clustering → matching → tests) was re-run in **25 scenarios**: k from 3 to 7; 15 combinations of matching thresholds (maximum context distance from 1.0 to 2.5 × maximum population ratio from 2 to 8); and one-to-one matching with k from 3 to 7. The number of pairs ranged from 20 to 86. A scenario **supports** a lever when the better neighbour is ahead in more pairs than the focal municipality (ties count for neither) and the FDR-adjusted p-value is below 0.05. A lever is **robust** when at least 80% of the scenarios support it.

![Sensitivity](outputs/figures/11_sensitivity.png)

| Operational lever | Scenarios supporting it | Median % pairs peer ahead | Robust? |
|---|---|---|---|
| CCTV per 10k | 92% | 69.6 | ✓ Yes |
| Community policing | 84% | 29.8 | ✓ Yes |
| Response time (min) | 84% | 63.5 | ✓ Yes |
| Case clearance (%) | 60% | 60.6 | No |
| Patrol hours per 1k | 20% | 54.7 | No |
| Youth prevention program | 20% | 30.4 | No |
| Officers per 100k | 8% | 57.1 | No |

**Conclusion:** **CCTV coverage**, **community policing** and **response time** are robust findings that do not depend on k or on the chosen thresholds. The other levers appear only in some scenarios and should be treated as hypotheses, not conclusions.

## 5. Recommendations

1. **Prioritise the municipalities of the 1 · Very high, rising cluster that sit in LISA hot spots and have the largest performance gap.** There, violence is high, regionally concentrated and not explained by the socioeconomic context, which calls for a local investigation of the causes.
2. **Act regionally, not only municipality by municipality:** violence is spatially concentrated (Moran = 0.67), so operations coordinated across neighbouring municipalities and commands should work better than isolated actions.
3. **Treat 2 · Medium, rising as prevention:** monitor monthly and act before these municipalities reach the most severe cluster.
4. **Use the pairs as a plan for peer visits**, focused on the robust levers (**CCTV coverage**, **community policing** and **response time**): take teams from the focal municipalities to their benchmark peers to map processes.
5. **Do not answer the problem with headcount alone:** officer numbers and patrol hours do not consistently separate the pairs.
6. **Evaluate IHCP rigorously**, with a difference-in-differences design against the commands that have not adopted it yet, before expanding it to the western frontier.

## 6. Limitations

- **The data are simulated.** The effects were built into the data-generating process to show that the method can recover them. With real data, the pair comparisons show **association, not causation**.
- **Smoothing reduces noise but does not remove it.** Small municipalities still have unstable rates, even with empirical-Bayes smoothing and the "low event count" rule.
- **Matching controls only for what is observed.** Unmeasured factors, such as organised crime or trafficking routes, may explain part of the differences.
- **Pairs are not fully independent.** One-to-one matching removes peer reuse, but spatial dependence between nearby pairs remains, so the p-values are approximate.
- **The performance gap is a regression residual.** It measures what the model's variables do not explain, not the effect of management.
- **Multiple testing.** LISA and lever p-values are shown before and after FDR correction; large, contiguous hot spots are more reliable than isolated ones.

## 7. Next steps

- Apply the pipeline to **real public data** (for example, Brazil's IPEA Atlas da Violência with IBGE municipal boundaries)
- Spatially constrained regionalisation (SKATER / max-p) to design operational regions
- Causal evaluation of IHCP (difference-in-differences)
- Application at **neighbourhood** level with daily data (PySpark)

## 8. Beyond crime: where this method creates value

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
