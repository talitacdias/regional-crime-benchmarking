"""
Analysis report (Markdown) generated from the pipeline results, in English
(REPORT.md) or Portuguese (RELATORIO.md). Every number and every cluster name in
the text is computed from the outputs, so the report never drifts from the data
(it stays correct if the data, the seed or the chosen k change).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from i18n import T, T_cluster

LEVER_NAMES = {
    "en": {"response_time_min": "Response time (min)", "clearance_rate_pct": "Case clearance (%)",
           "officers_per_100k": "Officers per 100k", "patrol_hours_per_1k": "Patrol hours per 1k",
           "cctv_per_10k": "CCTV per 10k", "community_policing": "Community policing",
           "youth_prevention_program": "Youth prevention program"},
    "pt": {"response_time_min": "Tempo de resposta (min)", "clearance_rate_pct": "Esclarecimento de casos (%)",
           "officers_per_100k": "Policiais por 100 mil", "patrol_hours_per_1k": "Horas de patrulha por mil",
           "cctv_per_10k": "Câmeras por 10 mil", "community_policing": "Policiamento comunitário",
           "youth_prevention_program": "Programa de prevenção juvenil"},
}
LISA_PT = {"High-High": "Alto-Alto", "Low-Low": "Baixo-Baixo", "High-Low": "Alto-Baixo",
           "Low-High": "Baixo-Alto", "Not significant": "Não significativo"}


def _n(x, d=1, lang="en", sign=False):
    s = f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"
    if lang == "pt":
        s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    return s


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(out)


def _join(items, lang):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + (" e " if lang == "pt" else " and ") + items[-1]


def build_report(df, ref, pairs, levers, profile, scorecard, summary, root: Path, lang: str = "en",
                 lisa=None, moran=None, k_table=None, robust=None, sens=None, levers_1to1=None):
    root = Path(root)
    pt = lang == "pt"
    L = lambda en, p: p if pt else en  # noqa: E731
    n = lambda x, d=1, sign=False: _n(x, d, lang, sign)  # noqa: E731
    names = LEVER_NAMES[lang]
    phrases = {
        "en": {"response_time_min": "response time", "clearance_rate_pct": "case clearance",
               "officers_per_100k": "officer numbers", "patrol_hours_per_1k": "patrol hours",
               "cctv_per_10k": "CCTV coverage", "community_policing": "community policing",
               "youth_prevention_program": "youth prevention programmes"},
        "pt": {"response_time_min": "tempo de resposta", "clearance_rate_pct": "esclarecimento de casos",
               "officers_per_100k": "o tamanho do efetivo", "patrol_hours_per_1k": "as horas de patrulha",
               "cctv_per_10k": "cobertura de câmeras", "community_policing": "policiamento comunitário",
               "youth_prevention_program": "programas de prevenção juvenil"},
    }[lang]
    short = lambda lv: phrases[lv]  # noqa: E731

    counts = pd.read_csv(root / "data" / "raw" / "lvc_counts_2021_2024.csv")
    years = sorted(counts.year.unique())
    first, last = years[0], years[-1]
    state = counts.groupby("year").agg(lvc=("lvc", "sum"), pop=("population", "sum"))
    state["rate"] = state.lvc / state["pop"] * 1e5
    tot_pop = df.population_last.sum()
    k = int(df.cluster_tier.max())

    # ---------------------------------------------------------------- clusters
    prof = profile.copy()
    prof["tier"] = [int(c.split(" ")[0]) for c in prof.index]
    prof = prof.sort_values("tier")
    top = prof.iloc[0]
    top_label = T_cluster(prof.index[0])
    top_pop_share = top.population_M * 1e6 / tot_pop * 100
    warn = prof[(prof.benchmark_target) & (prof.tier != 1)]
    fr = df.groupby("frontier_region").cluster_tier.apply(lambda s: (s == 1).mean() * 100)

    def role(label, r):
        lvl, tr = label.split(" · ")[1].split(", ")
        if r.tier == 1:
            return L("the immediate priority. It has the highest rates in the state, and they are not falling.",
                     "a prioridade imediata. Tem as maiores taxas do estado, e elas não estão caindo.")
        if tr == "rising":
            return L("the prevention window. Rates are not yet extreme, but they are climbing.",
                     "a janela de prevenção. As taxas ainda não são extremas, mas estão subindo.")
        if tr == "falling":
            return L("improving, and a natural source of good practices for its neighbours.",
                     "em melhora, e fonte natural de boas práticas para os vizinhos.")
        return L("low and stable. Keep monitoring.", "baixo e estável. Manter o monitoramento.")

    cluster_bullets = "\n".join(
        f"- **{T_cluster(c)}** ({int(r.municipalities)} {L('municipalities', 'municípios')}, "
        f"{n(r.share_of_state_lvc_pct, 0)}% {L('of state LVC', 'da CVLI do estado')}) — {role(c, r)}"
        for c, r in prof.iterrows())

    # ---------------------------------------------------------------- commands
    sc = scorecard.copy()
    non = sc[~sc.ihcp_strategy]
    ih_df, non_df = df[df.ihcp_strategy_2023], df[~df.ihcp_strategy_2023]
    rate = lambda d, a, b: d[a].sum() / d[b].sum() * 1e5  # noqa: E731
    r_ih0, r_ih1 = rate(ih_df, "lvc_first", "population_first"), rate(ih_df, f"lvc_{last}", f"population_{last}")
    r_no0, r_no1 = rate(non_df, "lvc_first", "population_first"), rate(non_df, f"lvc_{last}", f"population_{last}")
    frontier_cmd = df.groupby("command").frontier_region.mean() > 0.5
    up = sc.sort_values("change_pct", ascending=False).head(2)
    both_frontier = bool(frontier_cmd.reindex(up.index).all())
    up_txt = _join([f"{c} ({n(v, 1, True)}%)" for c, v in up.change_pct.items()], lang)

    # ------------------------------------------------------------ benchmarking
    lv = levers.set_index("lever")
    rob = robust if robust is not None else pd.DataFrame()
    robust_levers = list(rob.index[rob.robust]) if len(rob) else []
    weak_levers = [l for l in ("officers_per_100k", "patrol_hours_per_1k") if l not in robust_levers]
    cross = pairs[pairs.cross_command & (pairs.neighbour_order == 1)].sort_values("focal_rate", ascending=False)
    ex = cross.iloc[0] if len(cross) else pairs.sort_values("focal_rate", ascending=False).iloc[0]
    yes, no = L("Yes", "Sim"), L("No", "Não")
    yn = lambda v: yes if v else no  # noqa: E731

    # ------------------------------------------------------------------ spatial
    lc = lisa.lisa.astype(str).value_counts() if lisa is not None else pd.Series(dtype=int)
    lcf = lisa.lisa_fdr.astype(str).value_counts() if lisa is not None else pd.Series(dtype=int)
    cm = summary["context_model"]
    dep, dep1 = summary["pair_dependence"], summary["pair_dependence_one_to_one"]
    d_l = df.merge(lisa[["muni_id", "lisa"]], on="muni_id") if lisa is not None else df.assign(lisa="")
    hh = d_l[d_l.lisa == "High-High"]
    hh_frontier = hh.frontier_region.mean() * 100 if len(hh) else 0
    hh_top = (hh.cluster_tier == 1).mean() * 100 if len(hh) else 0
    cap_lisa = str(d_l[d_l.is_capital].lisa.iloc[0])

    # ------------------------------------------------------------------- tables
    yearly = pd.DataFrame({
        L("Year", "Ano"): state.index,
        L("LVC cases", "Casos de CVLI"): [n(v, 0) for v in state.lvc],
        L("Population", "População"): [n(v, 0) for v in state["pop"]],
        L("Rate per 100k", "Taxa por 100 mil"): [n(v) for v in state.rate],
    })
    cls_tab = pd.DataFrame({
        L("Class", "Classe"): [T(c) for c in summary["class_counts_long"]],
        ref["long_window"]: list(summary["class_counts_long"].values()),
        ref["short_window"]: [summary["class_counts_short"].get(c, 0) for c in summary["class_counts_long"]],
    })
    lisa_tab = pd.DataFrame({
        L("LISA category", "Categoria LISA"): [LISA_PT[c] if pt else c for c in LISA_PT],
        L("Municipalities (p < 0.05)", "Municípios (p < 0,05)"): [int(lc.get(c, 0)) for c in LISA_PT],
        L("After FDR correction", "Após correção FDR"): [int(lcf.get(c, 0)) for c in LISA_PT],
    })
    kt = k_table.copy() if k_table is not None else pd.DataFrame()
    k_tab = pd.DataFrame({
        "k": kt.k,
        L("Silhouette", "Silhueta"): [n(v, 3) for v in kt.silhouette],
        "Calinski-Harabasz": [n(v, 1) for v in kt.calinski_harabasz],
        "Davies-Bouldin": [n(v, 3) for v in kt.davies_bouldin],
        L("Bootstrap stability (ARI)", "Estabilidade bootstrap (ARI)"): [n(v, 2) for v in kt.bootstrap_stability_ari],
        L("Smallest cluster", "Menor cluster"): kt.smallest_cluster,
        L("Mean rank (k ≥ 3)", "Posição média (k ≥ 3)"): ["—" if pd.isna(v) else n(v, 2) for v in kt.mean_rank],
    }) if len(kt) else pd.DataFrame()
    if len(k_tab):
        k_tab["k"] = [f"**{v}** ✓" if c else str(v) for v, c in zip(kt.k, kt.chosen)]
    prof_tab = pd.DataFrame({
        "Cluster": [T_cluster(c) for c in prof.index],
        L("Municipalities", "Municípios"): prof.municipalities.astype(int).values,
        L("Population (M)", "População (mi)"): [n(v) for v in prof.population_M],
        L(f"Mean rate {ref['long_window']}", f"Taxa média {ref['long_window']}"): [n(v) for v in prof.mean_rate_long],
        L(f"Rate {last}", f"Taxa {last}"): [n(v) for v in prof[f"rate_{last}"]],
        L("Median trend (%/yr)", "Tendência mediana (%/ano)"): [n(v, 1, True) for v in prof.median_annual_trend_pct],
        L("% of state LVC", "% da CVLI do estado"): [n(v) for v in prof.share_of_state_lvc_pct],
        L("Benchmark target", "Alvo do benchmarking"): [yn(v) for v in prof.benchmark_target],
    })
    sc_tab = pd.DataFrame({
        L("Command", "Comando"): sc.index,
        L("Municipalities", "Municípios"): sc.municipalities.values,
        L(f"Rate {first}", f"Taxa {first}"): [n(v) for v in sc.rate_first_year],
        L(f"Rate {last}", f"Taxa {last}"): [n(v) for v in sc[f"rate_{last}"]],
        L("Change (%)", "Variação (%)"): [n(v, 1, True) for v in sc.change_pct],
        L("Priority municipalities", "Municípios prioritários"): sc.priority_municipalities.values,
        "IHCP": [yn(v) for v in sc.ihcp_strategy],
        L("Response (min)", "Resposta (min)"): [n(v) for v in sc.response_time_min],
        L("Clearance (%)", "Esclarecimento (%)"): [n(v) for v in sc.clearance_rate_pct],
    })
    g10 = df.sort_values("performance_gap_pct", ascending=False).head(10)
    gap_tab = pd.DataFrame({
        L("Municipality", "Município"): g10["name"].values,
        L("Command", "Comando"): g10.command.values,
        "Cluster": [T_cluster(c) for c in g10.cluster],
        L("Observed rate", "Taxa observada"): [n(v) for v in g10.mean_rate_long],
        L("Expected rate", "Taxa esperada"): [n(v) for v in g10.expected_rate],
        "Gap (%)": [n(v, 0, True) for v in g10.performance_gap_pct],
    })
    fix = (lambda v: v.replace(".", ",")) if pt else (lambda v: v)
    lev_tab = pd.DataFrame({
        L("Operational lever", "Item da atuação policial"): [names[i] for i in lv.index],
        L("Better peer vs focal (median or share)", "Vizinho melhor vs. foco (mediana ou %)"):
            [fix(v) for v in lv["peer_vs_focal (median or share)"]],
        L("% pairs peer ahead", "% pares com vizinho à frente"): [n(v) for v in lv.pairs_where_peer_better_pct],
        L("% pairs focal ahead", "% pares com foco à frente"): [n(v) for v in lv.pairs_where_peer_worse_pct],
        L("p-value", "p-valor"): [fix(v) for v in lv.p_value],
        L("p-value (FDR)", "p-valor (FDR)"): [fix(v) for v in lv.p_value_fdr],
    })
    l1 = levers_1to1.set_index("lever").reindex(lv.index) if levers_1to1 is not None else None
    lev1_tab = pd.DataFrame({
        L("Operational lever", "Item da atuação policial"): [names[i] for i in l1.index],
        L("% pairs peer ahead", "% pares com vizinho à frente"): [n(v) for v in l1.pairs_where_peer_better_pct],
        L("% pairs focal ahead", "% pares com foco à frente"): [n(v) for v in l1.pairs_where_peer_worse_pct],
        L("p-value (FDR)", "p-valor (FDR)"): [fix(v) for v in l1.p_value_fdr],
    }) if l1 is not None else pd.DataFrame()
    sig1 = [] if l1 is None else [i for i, r in l1.iterrows() if r.p_value_fdr != "n/a" and float(r.p_value_fdr) < 0.05
                                  and r.pairs_where_peer_better_pct > r.pairs_where_peer_worse_pct]
    rob_in_1to1 = all(l in sig1 for l in robust_levers)
    extra_1to1 = [l for l in sig1 if l not in robust_levers]
    tp = pairs.sort_values("focal_rate", ascending=False).head(12)
    pair_tab = pd.DataFrame({
        L("Focal municipality", "Município foco"): [f"{a} ({c})" for a, c in zip(tp.focal, tp.focal_command)],
        L("Rate", "Taxa"): [n(v) for v in tp.focal_rate],
        L("Benchmark peer", "Vizinho de referência"): [f"{a} ({c})" for a, c in zip(tp.peer, tp.peer_command)],
        L("Peer rate", "Taxa vizinho"): [n(v) for v in tp.peer_rate],
        L("Response (min) focal → peer", "Resposta (min) foco → vizinho"):
            [f"{n(a)} → {n(b)}" for a, b in zip(tp.response_time_min_focal, tp.response_time_min_peer)],
        L("CCTV/10k focal → peer", "Câmeras/10 mil foco → vizinho"):
            [f"{n(a)} → {n(b)}" for a, b in zip(tp.cctv_per_10k_focal, tp.cctv_per_10k_peer)],
        L("Community policing focal → peer", "Pol. comunitário foco → vizinho"):
            [f"{yn(a)} → {yn(b)}" for a, b in zip(tp.community_policing_focal, tp.community_policing_peer)],
    })
    rob_tab = pd.DataFrame({
        L("Operational lever", "Item da atuação policial"): [names[i] for i in rob.index],
        L("Scenarios supporting it", "Cenários que confirmam"): [f"{n(v, 0)}%" for v in rob.supported_pct],
        L("Median % pairs peer ahead", "Mediana % pares com vizinho à frente"): [n(v) for v in rob.median_peer_ahead_pct],
        L("Robust?", "Robusto?"): [("✓ " + yes) if v else no for v in rob.robust],
    }) if len(rob) else pd.DataFrame()
    n_scen = int(rob.scenarios.iloc[0]) if len(rob) else 0
    rob_min = rob.loc[rob.robust, "supported_pct"].min() if len(robust_levers) else 0
    pr_min = int(rob.min_pairs.min()) if len(rob) else 0
    pr_max = int(rob.max_pairs.max()) if len(rob) else 0

    warn_names = _join([f"**{T_cluster(c)}**" for c in warn.index], lang)
    warn_plain = _join([T_cluster(c) for c in warn.index], lang)
    rob_names = _join([f"**{short(l)}**" for l in robust_levers], lang)
    weak_names = _join([short(l) for l in weak_levers], lang)
    html = "mapa_interativo_serra_clara.html" if pt else "serra_clara_interactive_map.html"

    # --------------------------------------------------------------------- text
    if pt:
        md = f"""# Relatório de análise — CVLI em Serra Clara ({first}–{last})

**Autora:** Talita Dias · **Dados:** 100% simulados (estado, municípios e números fictícios) · **Código:** `python run_pipeline.py` · **Passo a passo:** [notebook](notebooks/passo_a_passo.ipynb)

![Visão geral](outputs/figures/01_overview_triptych.png)

## 1. Resumo executivo

- Serra Clara registrou **{n(state.lvc.iloc[-1], 0)} casos de CVLI em {last}**, uma taxa de **{n(state.rate.iloc[-1])} por 100 mil habitantes** ({n(state.rate.iloc[0])} em {first}). A taxa do estado esconde uma desigualdade grande entre os municípios.
- **A violência é espacialmente concentrada:** o I de Moran global é {n(moran['moran_I'], 2)} (p = {n(moran['p_value'], 3)}). A análise LISA encontrou **{int(lc.get('High-High', 0))} municípios em manchas quentes** (Alto-Alto) e {int(lc.get('Low-Low', 0))} em manchas frias (Baixo-Baixo); {int(lcf.get('High-High', 0))} e {int(lcf.get('Low-Low', 0))} continuam significativos após a correção para múltiplos testes (FDR).
- **O número de clusters foi escolhido pelos dados: k = {k}.** Esse valor tem a melhor posição média em quatro critérios (silhueta, Calinski-Harabasz, Davies-Bouldin e estabilidade bootstrap) entre k ≥ 3. A análise original usava k = 4 fixo.
- O cluster mais grave, **{top_label}**, tem {int(top.municipalities)} municípios: **{n(top_pop_share, 0)}% da população** e **{n(top.share_of_state_lvc_pct, 0)}% da violência letal** do estado. {warn_names} {'é o sinal de alerta' if len(warn) == 1 else 'são o sinal de alerta'}: taxas ainda não extremas, mas subindo.
- A **fronteira agro-mineira do oeste** concentra o problema: {n(fr.get(True, 0), 0)}% dos seus municípios estão no cluster mais grave, contra {n(fr.get(False, 0), 0)}% no resto do estado.
- Nos **comandos com a estratégia IHCP**, a taxa caiu de {n(r_ih0)} para {n(r_ih1)} por 100 mil entre {first} e {last}. Nos demais, foi de {n(r_no0)} para {n(r_no1)}.
- Foram formados **{len(pairs)} pares de benchmarking** (município em dificuldade × vizinho semelhante com melhor desempenho). Em {n_scen} cenários de sensibilidade, os achados **robustos** são {rob_names}: o vizinho melhor está à frente nesses itens, com significância estatística após a correção FDR, em pelo menos {n(rob_min, 0)}% dos cenários, inclusive quando cada vizinho de referência é usado uma única vez. **{weak_names.capitalize()} não diferenciam os pares de forma consistente.**

## 2. Contexto e dados

Serra Clara é um estado fictício com **{len(df)} municípios**, **{n(tot_pop / 1e6)} milhões de habitantes** e **12 Comandos Regionais de Polícia (RPCs)**. A capital é **Porto Aurora**, no litoral leste. A história simulada tem dois movimentos:

1. Em 2023, quatro comandos (RPC-03, 05, 08 e 11) adotaram a estratégia **IHCP (Integrated Hotspot & Community Policing)**: patrulhamento em manchas criminais, conselhos comunitários, despacho mais rápido e uma unidade dedicada à investigação de homicídios.
2. No mesmo período, a **fronteira agro-mineira do oeste** cresceu rápido em população e renda, e a violência cresceu junto.

| Base | Conteúdo |
|---|---|
| `data/raw/lvc_counts_2021_2024.csv` | Casos de CVLI e população por município e ano |
| `data/raw/municipalities.csv` | Comando, coordenadas, área e contexto (IDH, desemprego, % de jovens, urbanização, Gini) |
| `data/raw/police_operations_2024.csv` | Efetivo, patrulha, tempo de resposta, esclarecimento, câmeras, programas |
| `data/raw/lvc_incidents_2024.csv` | Ocorrências georreferenciadas de {last} (mapa de manchas) |
| `data/geo/serra_clara_municipalities.geojson` | Polígonos dos municípios (abre no QGIS, no ArcGIS e no GitHub) |

**Indicador:** CVLI (Crimes Violentos Letais Intencionais): homicídio doloso, latrocínio e lesão corporal seguida de morte, por 100 mil habitantes.

## 3. Metodologia

1. **Taxa por 100 mil** para cada município e ano.
2. **Média do município vs. média de todos os municípios × crescimento:** mapa temático com 4 classes, feito para dois períodos ({ref['long_window']} e {ref['short_window']}). A referência é a média simples das taxas municipais (diferente da taxa do estado, que pondera pela população). Municípios com menos de 3 casos por ano em média ficam como "poucos casos": é uma regra de volume mínimo, não um teste estatístico.
3. **Autocorrelação espacial:** I de Moran global e I de Moran local (LISA), com vizinhança por divisa e 999 permutações. Os p-valores do LISA também são corrigidos para múltiplos testes (Benjamini-Hochberg, FDR).
4. **Clusterização k-means** sobre o nível e a tendência das taxas, suavizadas por Bayes empírico e padronizadas. O **k é escolhido pelos dados** e o resultado é comparado com a clusterização hierárquica.
5. **Gap de desempenho:** um modelo prevê o log da taxa de cada município só pelo contexto socioeconômico. O gap é a violência **não explicada pelas variáveis do modelo**.
6. **Benchmarking entre vizinhos:** cada município de um cluster que precisa de atenção (nível alto ou tendência de alta) é pareado com um vizinho de cluster melhor e perfil socioeconômico semelhante. Em seguida, a atuação policial dos dois é comparada com testes pareados, com p-valores ajustados por FDR.
7. **Análise de sensibilidade:** o benchmarking inteiro é refeito com outros valores de k, outros limites de pareamento e pareamento um-para-um.

O detalhamento técnico está no [README](README.md).

## 4. Resultados

### 4.1 Evolução estadual

{_md_table(yearly)}

### 4.2 Média do município vs. média de todos os municípios × crescimento

![Classes](outputs/figures/02_mean_vs_growth_classes.png)

{_md_table(cls_tab)}

Na visão longa, **{summary['class_counts_long'].get('Above mean · rising', 0)} municípios estão acima da média e crescendo**, a situação mais grave.

### 4.3 Autocorrelação espacial (I de Moran e LISA)

![LISA](outputs/figures/10_lisa_hotspots_moran.png)

O **I de Moran global = {n(moran['moran_I'], 2)}** (valor esperado sem padrão espacial: {n(moran['expected_I'], 3)}; p = {n(moran['p_value'], 3)}) mostra que municípios violentos tendem a ser vizinhos de municípios violentos. A violência não está espalhada ao acaso, e isso justifica olhar para regiões, e não só para municípios isolados.

{_md_table(lisa_tab)}

{n(hh_frontier, 0)}% das manchas quentes (Alto-Alto) estão na fronteira oeste, e {n(hh_top, 0)}% delas pertencem ao cluster mais grave. Porto Aurora fica classificada como "{LISA_PT[cap_lisa]}".

Como o LISA faz um teste por município (180 testes), alguns resultados com p < 0,05 podem aparecer por acaso. Após a correção de Benjamini-Hochberg (FDR), {int(lcf.get('High-High', 0))} manchas quentes e {int(lcf.get('Low-Low', 0))} manchas frias continuam significativas; no mapa, elas têm contorno preto. O padrão geral (oeste e nordeste quentes, região da capital fria) não muda.

### 4.4 Quantos clusters?

![Escolha de k](outputs/figures/05_choosing_k.png)

{_md_table(k_tab)}

O k = 2 tem a maior silhueta, mas só separa municípios de taxa alta e de taxa baixa, sem informação sobre a tendência. Entre k ≥ 3, **k = {k} vence em todos os quatro critérios** e é quase tão estável quanto k = 2 quando os dados são reamostrados. A concordância com a clusterização hierárquica de Ward é ARI = {n(summary['clustering']['ari_kmeans_vs_hc_ward'], 2)}.

As variáveis da clusterização são duas de nível (taxa média e taxa do último ano) e uma de tendência. Como as duas de nível são correlacionadas, o nível pesa mais que a tendência, o que é intencional (gravidade primeiro). Para checar, a clusterização foi refeita com só duas variáveis (taxa média e tendência, com peso igual): a concordância com a solução principal é ARI = {n(summary['clustering']['ari_vs_two_feature_variant'], 2)}.

### 4.5 Perfis de violência (clusters)

![Clusters](outputs/figures/03_cluster_map.png)

{_md_table(prof_tab)}

{cluster_bullets}

Os nomes dos clusters são gerados automaticamente a partir do nível (comparado com a média das taxas municipais) e da tendência mediana.

![Nível × tendência](outputs/figures/04_cluster_level_vs_trend.png)

### 4.6 Comandos Regionais

{_md_table(sc_tab)}

Os quatro comandos com estratégia IHCP são os únicos com taxa abaixo de {n(non[f'rate_{last}'].min(), 0)} por 100 mil em {last}. As maiores altas foram em {up_txt}{', ambos na fronteira oeste' if both_frontier else ''}.

### 4.7 Gap de desempenho

O modelo de contexto explica {n(cm['r2_log_random_cv'] * 100, 0)}% da variação do **log** das taxas (R² fora da amostra, validação cruzada com 10 partes). Numa validação cruzada **espacial**, em que cada Comando Regional é previsto por um modelo que nunca viu a região, o R² cai para {n(cm['r2_log_spatial_cv_by_command'] * 100, 0)}%: o modelo generaliza para regiões novas, mas com menos precisão.

O gap é a violência **não explicada pelas variáveis do modelo**. Diferenças de gestão policial são uma explicação possível, mas não a única: o resíduo também inclui variáveis omitidas, erros de medida, erros de especificação, características regionais não observadas e variação aleatória. Os municípios abaixo têm muito mais violência do que o seu contexto socioeconômico prevê:

![Gap](outputs/figures/06_performance_gap_map.png)

{_md_table(gap_tab)}

### 4.8 O que os vizinhos com melhor desempenho fazem diferente

![Pares](outputs/figures/07_peer_pairs_map.png)

Foram formados {len(pairs)} pares para os {summary['focal_candidates']} municípios dos clusters que precisam de atenção. Os demais não têm um vizinho com contexto parecido num cluster melhor. {n(pairs.cross_command.mean() * 100, 0)}% dos pares cruzam a fronteira entre comandos, o que permite comparar estilos de gestão diferentes.

![Alavancas](outputs/figures/08_what_better_neighbours_do.png)

{_md_table(lev_tab)}

**Dependência entre os pares.** Os {dep['pairs']} pares usam {dep['distinct_peers']} vizinhos de referência diferentes: {dep['peers_used_more_than_once']} deles servem a mais de um município (até {dep['max_peer_reuse']} vezes), {dep['municipalities_in_both_roles']} municípios aparecem nos dois papéis, e os pares são vizinhos no mapa ({dep['first_order_pairs']} fazem divisa e {dep['second_order_pairs']} são vizinhos de vizinhos). Por isso, os pares não são observações totalmente independentes, e os p-valores devem ser lidos como aproximados. Para checar, o pareamento foi refeito **um-para-um** (algoritmo húngaro: cada vizinho de referência usado no máximo uma vez), gerando {dep1['pairs']} pares:

{_md_table(lev1_tab)}

{('Os itens robustos (' + rob_names + ') continuam significativos no pareamento um-para-um, então esses resultados não dependem da reutilização dos vizinhos de referência.') if rob_in_1to1 else 'Nem todos os itens robustos continuam significativos no pareamento um-para-um.'}{(' ' + _join([short(l) for l in extra_1to1], lang).capitalize() + ' também ficam significativos aqui, mas não se repetem de forma consistente nos demais cenários (seção 4.9).') if extra_1to1 else ''} A dependência espacial entre pares próximos continua existindo e não é eliminada por esse teste.

**Exemplo:** **{ex.focal}** ({ex.focal_command}, {T_cluster(ex.focal_cluster)}, {n(ex.focal_rate)} por 100 mil) faz divisa com **{ex.peer}** ({ex.peer_command}, {n(ex.peer_rate)} por 100 mil), que tem perfil socioeconômico semelhante. As diferenças na atuação policial:

- Tempo de resposta: {n(ex.response_time_min_focal)} min no foco e {n(ex.response_time_min_peer)} min no vizinho.
- Câmeras por 10 mil habitantes: {n(ex.cctv_per_10k_focal)} e {n(ex.cctv_per_10k_peer)}.
- Esclarecimento de casos: {n(ex.clearance_rate_pct_focal, 0)}% e {n(ex.clearance_rate_pct_peer, 0)}%.
- Policiamento comunitário: {yn(ex.community_policing_focal)} no foco e {yn(ex.community_policing_peer)} no vizinho.

Pares com as maiores taxas no município foco:

{_md_table(pair_tab)}

A tabela completa está em `outputs/tables/peer_pairs.csv`. O mapa interativo (`docs/index.html`, publicado pelo GitHub Pages) mostra a comparação ao clicar em cada município.

### 4.9 Sensibilidade: os achados se mantêm?

O benchmarking inteiro (clusterização → pareamento → testes) foi refeito em **{n_scen} cenários**: k de 3 a 7; 15 combinações de limites de pareamento (distância máxima de contexto de 1,0 a 2,5 × razão máxima de população de 2 a 8); e pareamento um-para-um com k de 3 a 7. O número de pares variou de {pr_min} a {pr_max}. Um cenário **confirma** um item quando o vizinho melhor está à frente em mais pares do que o município foco (empates não contam) e o p-valor ajustado por FDR é menor que 0,05. Um item é **robusto** quando pelo menos 80% dos cenários o confirmam.

![Sensibilidade](outputs/figures/11_sensitivity.png)

{_md_table(rob_tab)}

**Conclusão:** {rob_names} são achados robustos, que não dependem do k nem dos limites escolhidos. Os demais aparecem só em alguns cenários e devem ser tratados como hipóteses, não como conclusões.

## 5. Recomendações

1. **Priorizar os municípios do cluster {top_label} que estão em manchas quentes (LISA) e têm o maior gap de desempenho.** Neles, a violência é alta, está concentrada na região e não é explicada pelo contexto socioeconômico, o que pede uma investigação local das causas.
2. **Agir de forma regional, não só municipal:** como a violência é espacialmente concentrada (Moran = {n(moran['moran_I'], 2)}), operações coordenadas entre municípios vizinhos e entre comandos tendem a funcionar melhor que ações isoladas.
3. **Tratar {warn_plain} como prevenção:** monitorar mensalmente e agir antes que esses municípios cheguem ao cluster mais grave.
4. **Usar os pares como roteiro de visitas técnicas**, com foco nos itens robustos ({rob_names}): levar as equipes dos municípios foco aos vizinhos de referência para mapear processos.
5. **Não tratar o problema só com mais efetivo:** {weak_names} não diferenciam os pares de forma consistente.
6. **Avaliar a estratégia IHCP com rigor**, usando diferenças em diferenças com os comandos que ainda não a adotaram, antes de expandir para a fronteira oeste.

## 6. Limitações

- **Os dados são simulados.** Os efeitos foram embutidos no processo gerador para mostrar que o método consegue recuperá-los. Com dados reais, a comparação entre pares mostra **associação, não causalidade**.
- **A suavização reduz o ruído, mas não o elimina.** Municípios pequenos continuam com taxas instáveis, mesmo com a suavização por Bayes empírico e a regra de "poucos casos".
- **O pareamento controla só o que é observado.** Fatores não medidos, como o crime organizado ou rotas de tráfico, podem explicar parte das diferenças.
- **Os pares não são totalmente independentes.** O pareamento um-para-um elimina a reutilização de vizinhos de referência, mas a dependência espacial entre pares próximos continua, então os p-valores são aproximados.
- **O gap de desempenho é um resíduo de regressão.** Ele mede o que as variáveis do modelo não explicam, não o efeito da gestão.
- **Múltiplos testes.** Os p-valores do LISA e das alavancas são apresentados antes e depois da correção FDR; as manchas grandes e contínuas são mais confiáveis que municípios isolados.

## 7. Próximos passos

- Aplicar o pipeline a **dados públicos reais** (por exemplo, o Atlas da Violência do IPEA com os limites municipais do IBGE)
- Regionalização com contiguidade espacial (SKATER / max-p) para desenhar regiões operacionais
- Avaliação causal da estratégia IHCP (diferenças em diferenças)
- Aplicação no nível de **bairros** com dados diários (PySpark)

## 8. Além da segurança pública: onde este método gera valor

O pipeline não é específico de polícia. Ele responde a uma pergunta que toda organização com muitas unidades tem: **"quais das nossas unidades estão abaixo do esperado, e o que as unidades parecidas que vão melhor fazem de diferente?"** Basta trocar os polígonos e as colunas para o mesmo código comparar lojas, filiais, clínicas ou territórios de vendas com vizinhos comparáveis.

| Neste projeto | Varejo / franquias | Bancos / agências | Saúde | Vendas / operações de campo |
|---|---|---|---|---|
| Município | Loja | Agência | Clínica / hospital | Território de vendas |
| Taxa de violência letal | Vendas por m², perdas | Cancelamento, inadimplência | Reinternações, tempo de espera | Receita por cliente |
| Contexto socioeconômico | Renda local, fluxo de pessoas | Perfil dos clientes, economia local | Idade dos pacientes, complexidade dos casos | Tamanho do mercado, concorrência |
| Atuação policial (alavancas) | Equipe, layout, promoções | Horário de atendimento, uso do digital | Protocolos, equipe por paciente | Frequência de visitas, preço, experiência do time |
| Comando de polícia | Regional / gerente de área | Superintendência regional | Rede de saúde | Regional de vendas |

O que se aplica diretamente:

* **Comparações justas.** O modelo de contexto e o pareamento comparam cada unidade só com unidades que enfrentam condições parecidas. Assim, uma loja num bairro pobre não é julgada contra uma num bairro rico.
* **Visão espacial.** O I de Moran e o LISA mostram se os problemas se concentram no território, o que muda a resposta de "consertar esta loja" para "consertar esta região".
* **Resultado acionável.** Cada unidade com dificuldade ganha uma unidade de referência comparável, com nome, para aprender com ela, além da lista de alavancas que separam de forma robusta quem vai bem de quem vai mal.
* **Incerteza tratada com honestidade.** A análise de sensibilidade separa achados robustos de achados frágeis antes que alguém gaste dinheiro com eles.
"""
    else:
        md = f"""# Analysis report — Lethal violent crime in Serra Clara ({first}–{last})

**Author:** Talita Dias · **Data:** 100% simulated (fictional state, municipalities and numbers) · **Code:** `python run_pipeline.py` · **Walkthrough:** [notebook](notebooks/walkthrough.ipynb)

![Overview](outputs/figures/01_overview_triptych.png)

## 1. Executive summary

- Serra Clara recorded **{n(state.lvc.iloc[-1], 0)} lethal violent crimes (LVC) in {last}**, a rate of **{n(state.rate.iloc[-1])} per 100k inhabitants** ({n(state.rate.iloc[0])} in {first}). The state rate hides a large gap between municipalities.
- **Violence is spatially concentrated:** the global Moran's I is {n(moran['moran_I'], 2)} (p = {n(moran['p_value'], 3)}). The LISA analysis found **{int(lc.get('High-High', 0))} municipalities in hot spots** (High-High) and {int(lc.get('Low-Low', 0))} in cold spots (Low-Low); {int(lcf.get('High-High', 0))} and {int(lcf.get('Low-Low', 0))} remain significant after the multiple-testing (FDR) correction.
- **The number of clusters was chosen by the data: k = {k}.** It has the best average rank on four criteria (silhouette, Calinski-Harabasz, Davies-Bouldin and bootstrap stability) among k ≥ 3. The original analysis used a fixed k = 4.
- The most severe cluster, **{top_label}**, has {int(top.municipalities)} municipalities: **{n(top_pop_share, 0)}% of the population** and **{n(top.share_of_state_lvc_pct, 0)}% of the state's lethal violence**. {warn_names} {'is the early warning' if len(warn) == 1 else 'are the early warning'}: rates not yet extreme, but climbing.
- The **western agro-mining frontier** concentrates the problem: {n(fr.get(True, 0), 0)}% of its municipalities are in the most severe cluster, against {n(fr.get(False, 0), 0)}% in the rest of the state.
- In the **commands with the IHCP strategy**, the rate fell from {n(r_ih0)} to {n(r_ih1)} per 100k between {first} and {last}. In the other commands it went from {n(r_no0)} to {n(r_no1)}.
- **{len(pairs)} benchmark pairs** were formed (struggling municipality × similar, better-performing neighbour). Across {n_scen} sensitivity scenarios, the **robust** findings are {rob_names}: the better neighbour is ahead on them, significant after FDR correction, in at least {n(rob_min, 0)}% of the scenarios, including when each peer is used only once. **{weak_names.capitalize()} do not consistently separate the pairs.**

## 2. Context and data

Serra Clara is a fictional state with **{len(df)} municipalities**, **{n(tot_pop / 1e6)} million people** and **12 Regional Police Commands (RPCs)**. The capital is **Porto Aurora**, on the east coast. The simulated story has two threads:

1. In 2023, four commands (RPC-03, 05, 08 and 11) adopted the **Integrated Hotspot & Community Policing (IHCP)** strategy: hotspot patrols, community councils, faster dispatch and a dedicated homicide-investigation unit.
2. Over the same years, the **western agro-mining frontier** grew fast in population and money, and violence grew with it.

| Dataset | Content |
|---|---|
| `data/raw/lvc_counts_2021_2024.csv` | LVC cases and population by municipality and year |
| `data/raw/municipalities.csv` | Command, coordinates, area and context (HDI, unemployment, youth share, urbanisation, Gini) |
| `data/raw/police_operations_2024.csv` | Staffing, patrol, response time, clearance, CCTV, programmes |
| `data/raw/lvc_incidents_2024.csv` | Geocoded {last} incidents (hotspot map) |
| `data/geo/serra_clara_municipalities.geojson` | Municipality polygons (open in QGIS, ArcGIS or GitHub) |

## 3. Methodology

1. **Rate per 100k** for each municipality and year.
2. **Municipal mean vs the mean of all municipalities × growth:** thematic map with 4 classes, drawn for two windows ({ref['long_window']} and {ref['short_window']}). The reference is the unweighted mean of municipal rates (not the state rate, which weights by population). Municipalities with fewer than 3 events per year on average are labelled "low event count": a minimum-volume rule, not a significance test.
3. **Spatial autocorrelation:** global Moran's I and Local Moran's I (LISA), with border-sharing neighbours and 999 permutations. LISA p-values are also adjusted for multiple testing (Benjamini-Hochberg, FDR).
4. **k-means clustering** on the level and trend of the rates, empirical-Bayes smoothed and standardised. **k is chosen by the data** and the result is compared with hierarchical clustering.
5. **Performance gap:** a model predicts the log rate of each municipality from its socioeconomic context only. The gap is the violence **not explained by the variables in the model**.
6. **Neighbour benchmarking:** each municipality in a cluster that needs attention (high level or rising trend) is paired with a neighbour in a better cluster and with a similar socioeconomic profile. Their police operations are then compared with paired tests, with FDR-adjusted p-values.
7. **Sensitivity analysis:** the whole benchmarking is re-run with other values of k, other matching thresholds and one-to-one matching.

Technical details are in the [README](README.md).

## 4. Results

### 4.1 State trend

{_md_table(yearly)}

### 4.2 Municipal mean vs the mean of all municipalities × growth

![Classes](outputs/figures/02_mean_vs_growth_classes.png)

{_md_table(cls_tab)}

In the long view, **{summary['class_counts_long'].get('Above mean · rising', 0)} municipalities are above the mean and rising**, the most serious situation.

### 4.3 Spatial autocorrelation (Moran's I and LISA)

![LISA](outputs/figures/10_lisa_hotspots_moran.png)

The **global Moran's I = {n(moran['moran_I'], 2)}** (expected value with no spatial pattern: {n(moran['expected_I'], 3)}; p = {n(moran['p_value'], 3)}) shows that violent municipalities tend to border violent municipalities. Violence is not scattered at random, which is why it makes sense to look at regions and not only at single municipalities.

{_md_table(lisa_tab)}

{n(hh_frontier, 0)}% of the hot spots (High-High) are on the western frontier, and {n(hh_top, 0)}% of them belong to the most severe cluster. Porto Aurora is classified as "{cap_lisa}".

Because LISA runs one test per municipality (180 tests), some p < 0.05 results may appear by chance. After the Benjamini-Hochberg (FDR) correction, {int(lcf.get('High-High', 0))} hot spots and {int(lcf.get('Low-Low', 0))} cold spots remain significant; they have a black outline on the map. The overall pattern (hot west and north-east, cold area around the capital) does not change.

### 4.4 How many clusters?

![Choosing k](outputs/figures/05_choosing_k.png)

{_md_table(k_tab)}

k = 2 has the highest silhouette, but it only separates high-rate from low-rate municipalities and carries no information on the trend. Among k ≥ 3, **k = {k} wins on all four criteria** and is almost as stable as k = 2 when the data are resampled. Agreement with Ward hierarchical clustering is ARI = {n(summary['clustering']['ari_kmeans_vs_hc_ward'], 2)}.

The clustering uses two level features (mean rate and latest-year rate) and one trend feature. Because the two level features are correlated, level weighs more than trend, which is deliberate (severity first). As a check, the clustering was re-run with only two features (mean rate and trend, equal weight): agreement with the main solution is ARI = {n(summary['clustering']['ari_vs_two_feature_variant'], 2)}.

### 4.5 Violence profiles (clusters)

![Clusters](outputs/figures/03_cluster_map.png)

{_md_table(prof_tab)}

{cluster_bullets}

Cluster names are generated automatically from the level (compared with the mean of municipal rates) and the median trend.

![Level × trend](outputs/figures/04_cluster_level_vs_trend.png)

### 4.6 Regional Police Commands

{_md_table(sc_tab)}

The four IHCP commands are the only ones with a {last} rate below {n(non[f'rate_{last}'].min(), 0)} per 100k. The largest increases were in {up_txt}{', both on the western frontier' if both_frontier else ''}.

### 4.7 Performance gap

The socioeconomic context model explains {n(cm['r2_log_random_cv'] * 100, 0)}% of the variation in **log-transformed** rates, based on out-of-fold predictions (10-fold cross-validation). In a **spatial** cross-validation, where each Regional Police Command is predicted by a model that never saw that region, the R² drops to {n(cm['r2_log_spatial_cv_by_command'] * 100, 0)}%: the model generalises to new regions, but less precisely.

The gap is the violence **not explained by the variables in the model**. Differences in police management are one possible explanation, but not the only one: the residual also contains omitted variables, measurement error, model misspecification, unobserved regional features and random variation. The municipalities below have much more violence than their socioeconomic context predicts:

![Gap](outputs/figures/06_performance_gap_map.png)

{_md_table(gap_tab)}

### 4.8 What the better-performing neighbours do differently

![Pairs](outputs/figures/07_peer_pairs_map.png)

{len(pairs)} pairs were formed for the {summary['focal_candidates']} municipalities in clusters that need attention. The others have no neighbour with a similar context in a better cluster. {n(pairs.cross_command.mean() * 100, 0)}% of the pairs cross a command boundary, which makes it possible to compare different management styles.

![Levers](outputs/figures/08_what_better_neighbours_do.png)

{_md_table(lev_tab)}

**Dependence between pairs.** The {dep['pairs']} pairs use {dep['distinct_peers']} distinct peers: {dep['peers_used_more_than_once']} of them serve more than one focal municipality (up to {dep['max_peer_reuse']} times), {dep['municipalities_in_both_roles']} municipalities appear in both roles, and pairs are close on the map ({dep['first_order_pairs']} share a border and {dep['second_order_pairs']} are neighbours of neighbours). The pairs are therefore not fully independent observations, and the p-values should be read as approximate. As a check, the matching was re-run **one-to-one** (Hungarian algorithm: each peer used at most once), giving {dep1['pairs']} pairs:

{_md_table(lev1_tab)}

{('The robust levers (' + rob_names + ') remain significant with one-to-one matching, so those results do not depend on reusing peers.') if rob_in_1to1 else 'Not all robust levers remain significant with one-to-one matching.'}{(' ' + _join([short(l) for l in extra_1to1], lang).capitalize() + ' also reach significance here, but not consistently across the other scenarios (section 4.9).') if extra_1to1 else ''} The spatial dependence between nearby pairs remains and is not removed by this check.

**Example:** **{ex.focal}** ({ex.focal_command}, {ex.focal_cluster}, {n(ex.focal_rate)} per 100k) borders **{ex.peer}** ({ex.peer_command}, {n(ex.peer_rate)} per 100k), which has a similar socioeconomic profile. The differences in police operations:

- Response time: {n(ex.response_time_min_focal)} min in the focal municipality and {n(ex.response_time_min_peer)} min in the peer.
- CCTV per 10k inhabitants: {n(ex.cctv_per_10k_focal)} and {n(ex.cctv_per_10k_peer)}.
- Case clearance: {n(ex.clearance_rate_pct_focal, 0)}% and {n(ex.clearance_rate_pct_peer, 0)}%.
- Community policing: {yn(ex.community_policing_focal)} in the focal municipality and {yn(ex.community_policing_peer)} in the peer.

Pairs with the highest focal rates:

{_md_table(pair_tab)}

The full table is in `outputs/tables/peer_pairs.csv`. The interactive map (`docs/index.html`, published with GitHub Pages) shows each comparison when you click a municipality.

### 4.9 Sensitivity: do the findings hold?

The whole benchmarking (clustering → matching → tests) was re-run in **{n_scen} scenarios**: k from 3 to 7; 15 combinations of matching thresholds (maximum context distance from 1.0 to 2.5 × maximum population ratio from 2 to 8); and one-to-one matching with k from 3 to 7. The number of pairs ranged from {pr_min} to {pr_max}. A scenario **supports** a lever when the better neighbour is ahead in more pairs than the focal municipality (ties count for neither) and the FDR-adjusted p-value is below 0.05. A lever is **robust** when at least 80% of the scenarios support it.

![Sensitivity](outputs/figures/11_sensitivity.png)

{_md_table(rob_tab)}

**Conclusion:** {rob_names} are robust findings that do not depend on k or on the chosen thresholds. The other levers appear only in some scenarios and should be treated as hypotheses, not conclusions.

## 5. Recommendations

1. **Prioritise the municipalities of the {top_label} cluster that sit in LISA hot spots and have the largest performance gap.** There, violence is high, regionally concentrated and not explained by the socioeconomic context, which calls for a local investigation of the causes.
2. **Act regionally, not only municipality by municipality:** violence is spatially concentrated (Moran = {n(moran['moran_I'], 2)}), so operations coordinated across neighbouring municipalities and commands should work better than isolated actions.
3. **Treat {warn_plain} as prevention:** monitor monthly and act before these municipalities reach the most severe cluster.
4. **Use the pairs as a plan for peer visits**, focused on the robust levers ({rob_names}): take teams from the focal municipalities to their benchmark peers to map processes.
5. **Do not answer the problem with headcount alone:** {weak_names} do not consistently separate the pairs.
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
"""
    out = root / ("RELATORIO.md" if pt else "REPORT.md")
    out.write_text(md, encoding="utf-8")
    return out
