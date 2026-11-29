"""
Self-contained interactive map (single HTML file, no external libraries,
works offline and on GitHub Pages).

Layers: mean-vs-growth classes (both windows), clusters, performance gap.
Hover a municipality for its indicators; click it to see its benchmark peer
and the side-by-side comparison of police operations.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import i18n
from i18n import T, T_cluster
from maps import CLASS_COLORS, LISA_COLORS, TIER_COLORS, load_polygons, set_k

LEVER_LABELS = {
    "response_time_min": ("Response time (min)", -1),
    "clearance_rate_pct": ("Case clearance (%)", 1),
    "officers_per_100k": ("Officers per 100k", 1),
    "patrol_hours_per_1k": ("Patrol hours per 1k", 1),
    "cctv_per_10k": ("CCTV per 10k", 1),
    "community_policing": ("Community policing", 1),
    "youth_prevention_program": ("Youth prevention program", 1),
}


def _gap_color(g):
    stops = [(-60, (33, 102, 172)), (-25, (146, 197, 222)), (0, (240, 240, 240)),
             (50, (244, 165, 130)), (120, (178, 24, 43))]
    g = max(-60, min(120, g))
    for (x0, c0), (x1, c1) in zip(stops, stops[1:]):
        if g <= x1:
            t = (g - x0) / (x1 - x0)
            return "#%02x%02x%02x" % tuple(int(a + (b - a) * t) for a, b in zip(c0, c1))
    return "#b2182b"


def build_interactive_map(df, ref, pairs, data_dir: Path, out: Path, lisa=None):
    set_k(int(df.cluster_tier.max()))
    if lisa is not None:
        df = df.merge(lisa[["muni_id", "lisa"]], on="muni_id")
    else:
        df = df.assign(lisa="Not significant")
    polygons = load_polygons(Path(data_dir) / "geo" / "serra_clara_municipalities.geojson")
    df = df.sort_values("muni_id").reset_index(drop=True)
    allv = np.vstack(polygons)
    k = np.cos(np.deg2rad(allv[:, 1].mean()))
    x0, y1 = allv[:, 0].min() * k, allv[:, 1].max()
    scale = 640 / ((allv[:, 1].max() - allv[:, 1].min()))

    def proj(p):
        return [round((p[0] * k - x0) * scale + 10, 1), round((y1 - p[1]) * scale + 10, 1)]

    width = int((allv[:, 0].max() * k - x0) * scale + 140)  # room for the capital label
    peer_of = {int(r.focal_id): int(r.peer_id) for r in pairs.itertuples()}
    years = sorted(int(c.split("_")[1]) for c in df.columns if c.startswith("rate_") and c[5:].isdigit())

    munis = []
    for i, r in df.iterrows():
        munis.append({
            "id": int(r.muni_id), "name": r["name"], "cmd": r.command, "cap": bool(r.is_capital),
            "pts": " ".join(f"{a},{b}" for a, b in map(proj, polygons[i])),
            "c": proj((r.lon, r.lat)),
            "pop": int(r.population_last), "rates": [round(float(r[f"rate_{y}"]), 1) for y in years],
            "mean": round(float(r.mean_rate_long), 1), "growth": round(float(r.growth_long) * 100, 1),
            "trend": round(float(r.annual_trend) * 100, 1),
            "class_long": T(str(r.class_long)), "class_short": T(str(r.class_short)),
            "tier": int(r.cluster_tier), "cluster": T_cluster(r.cluster), "focal": bool(r.cluster_focal),
            "gap": round(float(r.performance_gap_pct), 1), "ihcp": bool(r.ihcp_strategy_2023),
            "ops": {lv: (bool(r[lv]) if isinstance(r[lv], (bool, np.bool_)) else float(r[lv])) for lv in LEVER_LABELS},
            "peer": peer_of.get(int(r.muni_id)),
            "colors": {"class_long": CLASS_COLORS[str(r.class_long)], "class_short": CLASS_COLORS[str(r.class_short)],
                       "cluster": TIER_COLORS[int(r.cluster_tier)], "gap": _gap_color(float(r.performance_gap_pct)),
                       "lisa": LISA_COLORS[str(r.lisa)]},
        })

    legends = {
        "class_long": [[T(k_), v] for k_, v in CLASS_COLORS.items()],
        "class_short": [[T(k_), v] for k_, v in CLASS_COLORS.items()],
        "cluster": [[T_cluster(c), TIER_COLORS[int(c.split(" ")[0])]] for c in sorted(df.cluster.unique())],
        "lisa": [[T(n_), c] for n_, c in [("High-High (hot spot)", LISA_COLORS["High-High"]),
                                          ("Low-Low (cold spot)", LISA_COLORS["Low-Low"]),
                                          ("High-Low (outlier)", LISA_COLORS["High-Low"]),
                                          ("Low-High (outlier)", LISA_COLORS["Low-High"]),
                                          ("Not significant", LISA_COLORS["Not significant"])]],
        "gap": [[T("≥ +100% worse than expected"), "#b2182b"], ["+50%", "#f4a582"], [T("as expected"), "#f0f0f0"],
                ["−25%", "#92c5de"], [T("≤ −60% better than expected"), "#2166ac"]],
    }
    levers = {k_: (T(lab), d) for k_, (lab, d) in LEVER_LABELS.items()}
    payload = {"munis": munis, "legends": legends, "years": years, "levers": levers,
               "ref": {k_: (round(v, 1) if isinstance(v, float) else v) for k_, v in ref.items()},
               "w": width, "h": 660}
    html = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    html = html.replace("__LONG__", ref["long_window"]).replace("__SHORT__", ref["short_window"])
    if i18n.LANG == "pt":
        for en, pt in TEMPLATE_PT:
            assert en in html, en
            html = html.replace(en, pt)
    Path(out).write_text(html, encoding="utf-8")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Serra Clara · Lethal violence clusters & neighbour benchmarking</title>
<style>
:root{--ink:#1f2328;--muted:#656d76;--line:#d0d7de;--bg:#f6f8fa;--card:#fff;--accent:#2166ac}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--ink);background:var(--bg)}
header{padding:18px 24px 6px}h1{font-size:20px;margin:0 0 4px}header p{margin:0;color:var(--muted);max-width:900px}
.wrap{display:grid;grid-template-columns:minmax(380px,auto) 380px;gap:16px;padding:12px 24px 24px;align-items:start}
@media(max-width:980px){.wrap{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.controls{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}
.controls button{border:1px solid var(--line);background:#fff;border-radius:999px;padding:5px 12px;cursor:pointer;font:inherit;font-size:13px;color:var(--ink)}
.controls button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
.controls label{margin-left:auto;font-size:13px;color:var(--muted);display:flex;align-items:center;gap:4px}
svg{width:100%;height:auto;max-height:76vh;display:block}
polygon{stroke:#fff;stroke-width:.6;cursor:pointer;transition:opacity .15s}
polygon:hover{stroke:#000;stroke-width:1.6}
polygon.sel{stroke:#000;stroke-width:2.2}polygon.peer{stroke:#000;stroke-width:2.2;stroke-dasharray:4 2}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:8px;font-size:12px;color:var(--muted)}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px;border:1px solid #0002}
#tip{position:fixed;pointer-events:none;background:#fff;border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:0 4px 14px #0002;display:none;max-width:260px;z-index:9}
#tip b{font-size:13px}.k{color:var(--muted)}
h2{font-size:15px;margin:0 0 8px}h3{font-size:13px;margin:14px 0 6px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
table{width:100%;border-collapse:collapse;font-size:12.5px}td,th{padding:4px 6px;border-bottom:1px solid #eaeef2;text-align:right}td:first-child,th:first-child{text-align:left}
th{color:var(--muted);font-weight:600}.better{color:#1a7f37;font-weight:600}.worse{color:#b2182b;font-weight:600}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;color:#fff}
.empty{color:var(--muted)}footer{padding:0 24px 24px;color:var(--muted);font-size:12px}
</style></head><body>
<header><h1>Serra Clara · Lethal violent crime clusters & neighbour benchmarking</h1>
<p>Hover a municipality for its indicators. <b>Click</b> a high-level or rising municipality to see the similar neighbour that is doing better and how their police operations compare. All data are simulated.</p></header>
<div class="wrap">
 <div class="card">
  <div class="controls" id="ctl">
   <button data-l="class_long" class="on">Mean × growth __LONG__</button>
   <button data-l="class_short">Mean × growth __SHORT__</button>
   <button data-l="cluster">Clusters (k-means)</button>
   <button data-l="gap">Performance gap</button>
   <button data-l="lisa">Hot spots (LISA)</button>
   <label><input type="checkbox" id="arrows"> benchmark arrows</label>
  </div>
  <svg id="map"></svg>
  <div class="legend" id="legend"></div>
 </div>
 <div class="card" id="panel"><h2>Municipality details</h2><p class="empty">Click a municipality on the map.</p></div>
</div>
<div id="tip"></div>
<footer>Method: rate per 100k → municipal mean vs state mean × growth (4 classes) → k-means (k chosen by the data) on EB-smoothed level and trend → Local Moran's I → context model for performance gap → matched neighbour pairs. Author: Talita Dias.</footer>
<script>
const D=__DATA__;const NS="http://www.w3.org/2000/svg";
const svg=document.getElementById("map");svg.setAttribute("viewBox",`0 0 ${D.w} ${D.h}`);
const byId={};let layer="class_long";
const gPoly=document.createElementNS(NS,"g"),gArr=document.createElementNS(NS,"g");
svg.append(gPoly,gArr);
svg.insertAdjacentHTML("afterbegin",'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="#111"/></marker></defs>');
D.munis.forEach(m=>{byId[m.id]=m;const p=document.createElementNS(NS,"polygon");p.setAttribute("points",m.pts);
 p.addEventListener("mousemove",e=>tip(e,m));p.addEventListener("mouseleave",()=>T.style.display="none");
 p.addEventListener("click",()=>select(m));m.el=p;gPoly.append(p);
 if(m.cap){svg.insertAdjacentHTML("beforeend",`<text x="${m.c[0]+8}" y="${m.c[1]+4}" font-size="11" font-weight="700" fill="#111" pointer-events="none" paint-order="stroke" stroke="#fff" stroke-width="3">★ ${m.name}</text>`)}});
D.munis.filter(m=>m.peer!==null).forEach(m=>{const q=byId[m.peer];const l=document.createElementNS(NS,"line");
 l.setAttribute("x1",m.c[0]);l.setAttribute("y1",m.c[1]);l.setAttribute("x2",q.c[0]);l.setAttribute("y2",q.c[1]);
 l.setAttribute("stroke","#111");l.setAttribute("stroke-width","1.2");l.setAttribute("marker-end","url(#ah)");l.setAttribute("pointer-events","none");gArr.append(l)});
gArr.style.display="none";
document.getElementById("arrows").onchange=e=>gArr.style.display=e.target.checked?"":"none";
document.querySelectorAll("#ctl button").forEach(b=>b.onclick=()=>{document.querySelectorAll("#ctl button").forEach(x=>x.classList.remove("on"));b.classList.add("on");layer=b.dataset.l;paint()});
function paint(){D.munis.forEach(m=>m.el.setAttribute("fill",m.colors[layer]));
 document.getElementById("legend").innerHTML=D.legends[layer].map(([l,c])=>`<span><i style="background:${c}"></i>${l}</span>`).join("")}
const T=document.getElementById("tip");
function tip(e,m){T.innerHTML=`<b>${m.name}</b> <span class="k">· ${m.cmd}</span><br>
 <span class="k">Population</span> ${m.pop.toLocaleString()}<br>
 <span class="k">Rate/100k</span> ${D.years.map((y,i)=>y+": "+m.rates[i]).join(" · ")}<br>
 <span class="k">Mean ${D.ref.long_window}</span> ${m.mean} <span class="k">(all municipalities ${D.ref.mean_T_long})</span><br>
 <span class="k">Growth</span> ${fmt(m.growth)}% · <span class="k">trend</span> ${fmt(m.trend)}%/yr<br>
 <span class="k">Cluster</span> ${m.cluster} · <span class="k">gap</span> ${fmt(m.gap)}%`;
 T.style.display="block";T.style.left=Math.min(e.clientX+14,innerWidth-275)+"px";T.style.top=(e.clientY+14)+"px"}
const fmt=v=>(v>0?"+":"")+v;
function val(lv,v){return typeof v==="boolean"?(v?"Yes":"No"):(+v).toFixed(lv==="cctv_per_10k"?2:1)}
function select(m){D.munis.forEach(x=>x.el.classList.remove("sel","peer"));m.el.classList.add("sel");
 const P=document.getElementById("panel");const pill=x=>`<span class="pill" style="background:${x.colors.cluster}">${x.cluster}</span>`;
 let h=`<h2>${m.name} ${m.cap?"★":""}</h2><div>${m.cmd} · ${pill(m)}${m.ihcp?' · <span class="k">IHCP strategy since 2023</span>':""}</div>
 <h3>Lethal violence</h3><table><tr><th></th>${D.years.map(y=>`<th>${y}</th>`).join("")}</tr><tr><td>Rate /100k</td>${m.rates.map(r=>`<td>${r}</td>`).join("")}</tr></table>
 <p class="k" style="margin:6px 0 0">Class ${D.ref.long_window}: <b style="color:var(--ink)">${m.class_long}</b><br>Performance gap: <b style="color:var(--ink)">${fmt(m.gap)}%</b> vs. what its context predicts</p>`;
 if(m.peer!==null){const q=byId[m.peer];q.el.classList.add("peer");
  h+=`<h3>Benchmark peer</h3><div><b>${q.name}</b> · ${q.cmd} · ${pill(q)}</div>
  <p class="k" style="margin:4px 0">Similar socioeconomic profile, mean rate ${q.mean} vs ${m.mean}, trend ${fmt(q.trend)}%/yr vs ${fmt(m.trend)}%/yr.</p>
  <table><tr><th>Police operations</th><th>Selected</th><th>Peer</th></tr>`+
  Object.entries(D.levers).map(([lv,[lab,dir]])=>{const a=m.ops[lv],b=q.ops[lv];const d=(+b-+a)*dir;
   const cls=d>0?"better":d<0?"worse":"";return `<tr><td>${lab}</td><td>${val(lv,a)}</td><td class="${cls}">${val(lv,b)}</td></tr>`}).join("")+
  `</table><p class="k" style="font-size:12px">Green = the peer is ahead on that lever; red = behind.</p>`}
 else if(m.focal){h+=`<h3>Benchmark peer</h3><p class="empty">No bordering (or second-order) municipality with a better cluster and a similar context was found.</p>`}
 else{h+=`<h3>Police operations</h3><table>`+Object.entries(D.levers).map(([lv,[lab]])=>`<tr><td>${lab}</td><td>${val(lv,m.ops[lv])}</td></tr>`).join("")+`</table>`}
 P.innerHTML=h}
paint();
</script></body></html>
"""


TEMPLATE_PT = [
    ('<html lang="en">', '<html lang="pt-BR">'),
    ("<title>Serra Clara · Lethal violence clusters & neighbour benchmarking</title>",
     "<title>Serra Clara · Clusters de violência letal e benchmarking entre vizinhos</title>"),
    ("<h1>Serra Clara · Lethal violent crime clusters & neighbour benchmarking</h1>",
     "<h1>Serra Clara · Clusters de CVLI e benchmarking entre vizinhos</h1>"),
    ("Hover a municipality for its indicators. <b>Click</b> a high-level or rising municipality to see the similar neighbour that is doing better and how their police operations compare. All data are simulated.",
     "Passe o mouse sobre um município para ver seus indicadores. <b>Clique</b> em um município de nível alto ou em alta para ver o vizinho semelhante que está melhor e comparar a atuação policial dos dois. Todos os dados são simulados."),
    (">Mean × growth ", ">Média × crescimento "),
    (">Clusters (k-means)<", ">Clusters (k-means)<"),
    (">Performance gap<", ">Gap de desempenho<"),
    (">Hot spots (LISA)<", ">Manchas (LISA)<"),
    ("> benchmark arrows<", "> setas de benchmarking<"),
    ("<h2>Municipality details</h2><p class=\"empty\">Click a municipality on the map.</p>",
     "<h2>Detalhes do município</h2><p class=\"empty\">Clique em um município no mapa.</p>"),
    ("Method: rate per 100k → municipal mean vs state mean × growth (4 classes) → k-means (k chosen by the data) on EB-smoothed level and trend → Local Moran's I → context model for performance gap → matched neighbour pairs. Author: Talita Dias.",
     "Método: taxa por 100 mil → média municipal vs. média estadual × crescimento (4 classes) → k-means (k escolhido pelos dados) sobre nível e tendência suavizados (EB) → I de Moran local → modelo de contexto para o gap de desempenho → pares de vizinhos semelhantes. Autora: Talita Dias."),
    ('<span class="k">Population</span>', '<span class="k">População</span>'),
    ('<span class="k">Rate/100k</span>', '<span class="k">Taxa/100 mil</span>'),
    ('<span class="k">Mean ${D.ref.long_window}</span>', '<span class="k">Média ${D.ref.long_window}</span>'),
    ('<span class="k">(all municipalities ${D.ref.mean_T_long})</span>', '<span class="k">(todos os municípios ${D.ref.mean_T_long})</span>'),
    ('<span class="k">Growth</span>', '<span class="k">Crescimento</span>'),
    ('<span class="k">trend</span> ${fmt(m.trend)}%/yr', '<span class="k">tendência</span> ${fmt(m.trend)}%/ano'),
    ('<span class="k">gap</span>', '<span class="k">gap</span>'),
    ('(v?"Yes":"No")', '(v?"Sim":"Não")'),
    ("IHCP strategy since 2023", "estratégia IHCP desde 2023"),
    ("<h3>Lethal violence</h3>", "<h3>Violência letal</h3>"),
    ("<td>Rate /100k</td>", "<td>Taxa /100 mil</td>"),
    ("Class ${D.ref.long_window}:", "Classe ${D.ref.long_window}:"),
    ("Performance gap: <b", "Gap de desempenho: <b"),
    ("</b> vs. what its context predicts", "</b> vs. o que o contexto prevê"),
    ("<h3>Benchmark peer</h3><div>", "<h3>Vizinho de referência</h3><div>"),
    ("Similar socioeconomic profile, mean rate ${q.mean} vs ${m.mean}, trend ${fmt(q.trend)}%/yr vs ${fmt(m.trend)}%/yr.",
     "Perfil socioeconômico semelhante, taxa média ${q.mean} vs ${m.mean}, tendência ${fmt(q.trend)}%/ano vs ${fmt(m.trend)}%/ano."),
    ("<th>Police operations</th><th>Selected</th><th>Peer</th>", "<th>Atuação policial</th><th>Selecionado</th><th>Vizinho</th>"),
    ("Green = the peer is ahead on that lever; red = behind.", "Verde = o vizinho está à frente nesse item; vermelho = atrás."),
    ("<h3>Benchmark peer</h3><p class=\"empty\">No bordering (or second-order) municipality with a better cluster and a similar context was found.</p>",
     "<h3>Vizinho de referência</h3><p class=\"empty\">Nenhum município vizinho (ou vizinho de vizinho) com cluster melhor e contexto semelhante foi encontrado.</p>"),
    ("<h3>Police operations</h3><table>", "<h3>Atuação policial</h3><table>"),
]
