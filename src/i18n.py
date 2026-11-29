"""
Minimal translation layer for figures and the interactive map (EN / PT-BR).

Usage: set_lang("pt") once, then wrap any display string with T("English text").
Strings without a translation fall back to English.
"""
from __future__ import annotations

LANG = "en"

PT = {
    # classes
    "Above mean · rising": "Acima da média · crescimento",
    "Above mean · falling": "Acima da média · redução",
    "Below mean · rising": "Abaixo da média · crescimento",
    "Below mean · falling": "Abaixo da média · redução",
    "Not significant": "Não significativo",
    "Low event count": "Poucos casos",
    # clusters
    "Critical": "Crítico", "Rising": "Em alta", "Improving": "Melhorando", "Low": "Baixo", "Stable": "Estável",
    # maps
    "Unweighted mean of municipal rates = {v} per 100k": "Média simples das taxas municipais = {v} por 100 mil",
    "Lethal violent crime: municipal mean rate vs the mean of all municipalities, and its growth":
        "CVLI: média de cada município vs. a média de todos os municípios, e seu crescimento",
    "Thick lines = Regional Police Command boundaries. Low event count = fewer than 3 events/year on average (volume rule, not a test). Simulated data.":
        "Linhas grossas = limites dos Comandos Regionais. Poucos casos = menos de 3 casos/ano em média (regra de volume, não é um teste). Dados simulados.",
    "k-means cluster (n) · mean rate · trend": "Cluster k-means (n) · taxa média · tendência",
    "Lethal-violence profiles (k-means, k = {k})": "Perfis de violência letal (k-means, k = {k})",
    "Silhouette (higher = better)": "Silhueta (maior = melhor)",
    "Calinski-Harabasz (higher = better)": "Calinski-Harabasz (maior = melhor)",
    "Davies-Bouldin (lower = better)": "Davies-Bouldin (menor = melhor)",
    "Bootstrap stability, ARI (higher = better)": "Estabilidade bootstrap, ARI (maior = melhor)",
    "Choosing k: k = {k} (red) has the best average rank on the four criteria among k ≥ 3 (k = 2, shaded, only splits high from low)":
        "Escolha de k: k = {k} (vermelho) tem a melhor posição média nos quatro critérios entre k ≥ 3 (k = 2, sombreado, só separa alto de baixo)",
    "High-High (hot spot)": "Alto-Alto (mancha quente)", "Low-Low (cold spot)": "Baixo-Baixo (mancha fria)",
    "High-Low (outlier)": "Alto-Baixo (atípico)", "Low-High (outlier)": "Baixo-Alto (atípico)",
    "Local Moran's I (p < 0.05, 999 permutations; black outline = also significant after FDR)":
        "I de Moran local (p < 0,05, 999 permutações; contorno preto = também significativo após FDR)",
    "One-to-one matching": "Pareamento um-para-um",
    "Statistically significant hot and cold spots": "Manchas quentes e frias estatisticamente significativas",
    "Municipality (standardised log rate)": "Município (log da taxa padronizado)",
    "Average of its neighbours (spatial lag)": "Média dos vizinhos (defasagem espacial)",
    "Moran's I = {i} (p = {p})": "I de Moran = {i} (p = {p})",
    "Variable: EB-smoothed mean rate (log). Neighbours = municipalities sharing a border (row-standardised). Simulated data.":
        "Variável: taxa média suavizada por EB (log). Vizinhos = municípios que fazem divisa (pesos padronizados por linha). Dados simulados.",
    "Number of clusters": "Número de clusters",
    "Matching thresholds (max. context distance · max. population ratio)":
        "Limites de pareamento (distância máx. de contexto · razão máx. de população)",
    "Sensitivity: % of pairs where the better neighbour is ahead": "Sensibilidade: % dos pares em que o vizinho melhor está à frente",
    "* = peer ahead and FDR-adjusted p < 0.05 in that scenario. Percentage after each lever = share of scenarios supporting it; ✓ = robust (≥ 80%). Colour = peer-ahead minus focal-ahead.":
        "* = vizinho à frente e p ajustado (FDR) < 0,05 no cenário. % após cada item = cenários que o confirmam; ✓ = robusto (≥ 80%). Cor = vizinho à frente menos foco à frente.",
    "○ = focal municipality (high level or rising trend). Solid arrow = shares a border; dashed = neighbour of a neighbour.":
        "○ = município foco (nível alto ou tendência de alta). Seta contínua = faz divisa; tracejada = vizinho de vizinho.",
    "/yr": "/ano", "/100k": "/100 mil",
    "Very low": "Muito baixa", "Low ": "Baixa", "Moderate": "Moderada", "High": "Alta",
    "Very high": "Muito alta", "Extreme": "Extrema",
    "Incident density 2024 (kernel estimate, n = {n})": "Densidade de ocorrências 2024 (kernel, n = {n})",
    "Where the 2024 incidents concentrate": "Onde as ocorrências de 2024 se concentram",
    "Mean rate vs mean of municipal rates · growth": "Média vs. média das taxas municipais · crescimento",
    "{y} hotspots": "Manchas criminais {y}",
    "Serra Clara — lethal violent crime, spatial and temporal view (simulated data)":
        "Serra Clara — CVLI, visão espacial e temporal (dados simulados)",
    "Observed vs expected rate (%)": "Taxa observada vs. esperada (%)",
    "Performance gap: violence beyond what the\nsocioeconomic context predicts":
        "Gap de desempenho: violência além do que o\ncontexto socioeconômico prevê",
    "Red = more violence than similar municipalities would predict; blue = less. Context model: HDI, unemployment, youth share,\nurbanisation, Gini, population (out-of-fold linear model on log rate).":
        "Vermelho = mais violência do que o contexto prevê; azul = menos. Modelo de contexto: IDH, desemprego, % de jovens,\nurbanização, Gini, população (modelo linear fora da amostra sobre o log da taxa).",
    "Cluster": "Cluster",
    "{n} benchmark pairs: struggling municipality → similar,\nbetter-performing neighbour":
        "{n} pares de benchmarking: município em dificuldade → vizinho\nsemelhante com melhor desempenho",
    "○ = focal municipality (Critical / Rising). Solid arrow = shares a border; dashed = neighbour of a neighbour.":
        "○ = município foco (Crítico / Em alta). Seta contínua = faz divisa; tracejada = vizinho de vizinho.",
    "Within-cluster sum of squares": "Soma de quadrados intra-cluster",
    "Mean silhouette": "Silhueta média",
    "Number of clusters (k)": "Número de clusters (k)",
    "Choosing k: k = 4 (red) is a design choice — four action tiers for the police commands.\nThe diagnostics show no clearly better alternative beyond the trivial k = 2.":
        "Escolha de k: k = 4 (vermelho) é uma escolha de desenho — quatro níveis de ação para os comandos.\nOs diagnósticos não mostram alternativa claramente melhor além do trivial k = 2.",
    "Mean rate {w} per 100k (EB-smoothed, log scale)": "Taxa média {w} por 100 mil (suavizada EB, escala log)",
    "Annual trend (%/yr)": "Tendência anual (%/ano)",
    "mean of municipal rates": "média das taxas municipais",
    "Cluster (bubble size = population)": "Cluster (tamanho = população)",
    "Clusters in the level × trend plane": "Clusters no plano nível × tendência",
    "Faster response time": "Tempo de resposta menor", "Youth prevention program": "Programa de prevenção juvenil",
    "Community policing": "Policiamento comunitário", "More CCTV per 10k": "Mais câmeras por 10 mil",
    "Higher case clearance": "Maior esclarecimento de casos", "More officers per 100k": "Mais policiais por 100 mil",
    "More patrol hours per 1k": "Mais horas de patrulha por mil",
    "Better neighbour is ahead": "Vizinho melhor está à frente",
    "Struggling municipality is ahead": "Município em dificuldade está à frente",
    "Share of benchmark pairs (ties not shown)": "% dos pares de benchmarking (empates não mostrados)",
    "What the better-performing neighbours do differently": "O que os vizinhos com melhor desempenho fazem diferente",
    "Paired tests: Wilcoxon (numeric) / sign test (yes-no), Benjamini-Hochberg (FDR) adjusted. *** p<0.01  ** p<0.05  * p<0.10":
        "Testes pareados: Wilcoxon (numéricas) / teste do sinal (sim-não), ajustados por Benjamini-Hochberg (FDR). *** p<0,01  ** p<0,05  * p<0,10",
    # interactive
    "Response time (min)": "Tempo de resposta (min)", "Case clearance (%)": "Esclarecimento de casos (%)",
    "Officers per 100k": "Policiais por 100 mil", "Patrol hours per 1k": "Horas de patrulha por mil",
    "CCTV per 10k": "Câmeras por 10 mil", "Youth prevention program ": "Programa de prevenção juvenil",
    "≥ +100% worse than expected": "≥ +100% pior que o esperado", "+50%": "+50%", "as expected": "como esperado",
    "−25%": "−25%", "≤ −60% better than expected": "≤ −60% melhor que o esperado",
}


def set_lang(lang: str) -> None:
    global LANG
    LANG = lang


def T(s: str, **kw) -> str:
    out = PT.get(s, s) if LANG == "pt" else s
    return out.format(**kw) if kw else out


CLUSTER_PT = {"Very high": "Muito alto", "High": "Alto", "Medium": "Médio", "Low": "Baixo",
              "rising": "em alta", "falling": "em queda", "stable": "estável"}


def T_cluster(label: str) -> str:
    """'1 · Very high, rising' -> '1 · Muito alto, em alta'"""
    num, name = label.split(" · ", 1)
    if LANG != "pt":
        return label
    return f"{num} · " + ", ".join(CLUSTER_PT.get(p, p) for p in name.split(", "))
