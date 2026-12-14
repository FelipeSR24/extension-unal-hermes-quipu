"""M2. Redes: quién trabaja con quién.

Red bipartita director - entidad contratante (proyectos Hermes establecidos desde 2018 con
director y entidad registrados): un director y una entidad se unen si tienen al menos un
proyecto juntos; el peso es el número de proyectos y el valor (SMMLV).

Métodos
1. Estructura: tamaño, densidad, componentes y distribución de grados (con cuántas entidades
   trabaja cada director y con cuántos directores cada entidad).
2. Centralidad: grado, fuerza (valor) e intermediación (betweenness) en el componente principal.
   La intermediación alta identifica a quienes conectan partes de la red que de otro modo
   quedarían separadas (intermediarios).
3. Comunidades: algoritmo de Louvain (Blondel et al., 2008; maximiza la modularidad Q de Newman
   y Girvan, 2004). Las redes poco densas tienen Q alto aun al azar (Guimerà, Sales-Pardo y Amaral,
   2004), así que se compara Q con la de 99 redes aleatorias con los mismos grados (modelo de
   configuración bipartito): prueba z y p-valor empírico. Limitación: la Q usada es la de redes de
   un solo tipo de nodo; la modularidad bipartita de Barber (2007) sería la medida específica.
4. Facultades que comparten clientes: proyección facultad - facultad; peso = entidades en común,
   similitud de Jaccard = comunes / total de entidades de ambas. Agrupamiento jerárquico
   aglomerativo (enlace promedio) con distancia 1 - Jaccard y número de grupos por silueta
   (Aprendizaje Automático; James et al., 2021): contraste de Louvain que no usa la red.
5. Fragilidad: qué parte del valor queda en entidades que pierden a todos los directores con
   que han trabajado, si se retiran los directores de mayor valor, frente a retiros al azar
   (tolerancia a ataques dirigidos frente a fallas aleatorias; Albert, Jeong y Barabási, 2000).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .m0_datos import DatosIntegrados
from .m1_capacidades import nombre_unidad, paso_bases

SEMILLA = 2026
REPETICIONES_NULO = 99      # p empírico mínimo = 1/100 (Davison y Hinkley, 1997)
REPETICIONES_AZAR = 100
FRACCIONES = [0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
MIN_COMUNIDAD = 5          # nodos mínimos para describir una comunidad
MIN_ENTIDADES_COMUNES = 3  # para dibujar el enlace entre dos facultades

DESCRIPCIONES = {
    "estructura": "Tamaño, densidad, componentes, grados y prueba de la estructura de comunidades.",
    "directores_centrales": "Los 20 directores (código) con mayor intermediación: grado, proyectos, valor y betweenness.",
    "entidades_centrales": "Las 20 entidades con mayor intermediación en la red.",
    "comunidades": "Comunidades de Louvain (5 o más nodos): tamaño, valor, facultad, servicio y entidades principales.",
    "facultades_comparten": "Pares de facultades con más entidades contratantes en común y su similitud de Jaccard.",
    "fragilidad": "Valor que queda en entidades sin ningún director conocido al retirar directores (mayor valor vs azar).",
}


@dataclass
class Resultado:
    tablas: dict[str, pd.DataFrame]
    figuras: list[Path] = field(default_factory=list)
    lectura: str = ""


# ----------------------------------------------------------------------------
# Paso 1. Construcción de la red
# ----------------------------------------------------------------------------

def paso_red(d: DatosIntegrados) -> tuple[pd.DataFrame, pd.DataFrame, nx.Graph]:
    """Devuelve (proyectos desde 2018, proyectos con director y entidad, red bipartita).
    Los nodos son tuplas ('D', código) y ('E', nombre) para que no se confundan."""
    h, _ = paso_bases(d)
    h["facultad_n"] = h["facultad"].map(nombre_unidad)
    h["unidad"] = h["facultad_n"] if d.sede is not None else h["sede"] + " - " + h["facultad_n"]
    e = h.dropna(subset=["director", "entidad"]).copy()
    G = nx.Graph()
    for (di, en), g in e.groupby(["director", "entidad"]):
        G.add_edge(("D", di), ("E", en), proyectos=len(g), valor=float(g["valor_smmlv"].sum()))
    for n in G:
        G.nodes[n]["tipo"] = "director" if n[0] == "D" else "entidad"
    return h, e, G


def _lado(G, tipo):
    return [n for n, t in G.nodes(data="tipo") if t == tipo]


def componente_principal(G: nx.Graph) -> nx.Graph:
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


# ----------------------------------------------------------------------------
# Paso 2. Estructura y centralidad
# ----------------------------------------------------------------------------

def paso_estructura(G: nx.Graph, gc: nx.Graph) -> list[tuple[str, object]]:
    dn, en = _lado(G, "director"), _lado(G, "entidad")
    gd, ge = pd.Series(dict(G.degree(dn))), pd.Series(dict(G.degree(en)))
    valor = sum(w for *_, w in G.edges(data="valor"))
    valor_gc = sum(w for *_, w in gc.edges(data="valor"))
    return [
        ("Directores", len(dn)), ("Entidades", len(en)), ("Relaciones director-entidad (aristas)", G.number_of_edges()),
        ("Densidad bipartita (aristas / posibles)", f"{G.number_of_edges() / (len(dn) * len(en)):.4f}"),
        ("Componentes conexos", nx.number_connected_components(G)),
        ("Componente principal: % de nodos", f"{len(gc) / len(G) * 100:.1f} %"),
        ("Componente principal: % del valor", f"{valor_gc / valor * 100:.1f} %"),
        ("Entidades por director: mediana (máximo)", f"{gd.median():.0f} ({gd.max()})"),
        ("Directores con una sola entidad", f"{(gd == 1).mean() * 100:.1f} %"),
        ("Directores por entidad: mediana (máximo)", f"{ge.median():.0f} ({ge.max()})"),
        ("Entidades con un solo director", f"{(ge == 1).mean() * 100:.1f} %"),
        ("Diámetro del componente principal (pasos)", nx.diameter(gc) if len(gc) <= 3000 else "no calculado"),
    ]


def paso_centralidad(G: nx.Graph, gc: nx.Graph) -> pd.DataFrame:
    bc = nx.betweenness_centrality(gc, seed=SEMILLA)
    filas = []
    for n in G:
        filas.append({"tipo": G.nodes[n]["tipo"], "actor": n[1], "grado": G.degree(n),
                      "proyectos": G.degree(n, weight="proyectos"), "valor_smmlv": round(G.degree(n, weight="valor"), 0),
                      "intermediacion": bc.get(n, 0.0)})
    t = pd.DataFrame(filas)
    t["intermediacion"] = t["intermediacion"].round(4)
    return t.sort_values("intermediacion", ascending=False)


# ----------------------------------------------------------------------------
# Paso 3. Comunidades con prueba frente a un modelo nulo
# ----------------------------------------------------------------------------

def _louvain(G, peso=None, semilla=SEMILLA):
    com = nx.community.louvain_communities(G, weight=peso, seed=semilla)
    return com, nx.community.modularity(G, com, weight=peso)


def modularidad_barber(G: nx.Graph, comunidades) -> float:
    """Modularidad bipartita de Barber (2007), sin pesos:
    Q_B = (1/m) suma_{i director, j entidad} (A_ij - k_i d_j / m) [i y j en la misma comunidad].
    A diferencia de la Q de Newman, el modelo nulo solo admite aristas entre los dos tipos de nodo."""
    m = G.number_of_edges()
    q = 0.0
    for c in comunidades:
        dirs = [n for n in c if n[0] == "D"]
        ents = [n for n in c if n[0] == "E"]
        aristas = sum(1 for a, b in G.subgraph(c).edges())
        q += aristas - sum(G.degree(i) for i in dirs) * sum(G.degree(j) for j in ents) / m
    return q / m


def prueba_modularidad(gc: nx.Graph, repeticiones: int = REPETICIONES_NULO) -> dict:
    """Modularidad bipartita de Barber (sin pesos) de la partición de Louvain, frente a la misma
    medida en redes bipartitas aleatorias con los mismos grados (modelo de configuración).
    Louvain optimiza la Q de Newman; aquí la partición se evalúa con la medida bipartita."""
    com_obs, _ = _louvain(gc)
    q_obs = modularidad_barber(gc, com_obs)
    dn, en = _lado(gc, "director"), _lado(gc, "entidad")
    gd, ge = [gc.degree(n) for n in dn], [gc.degree(n) for n in en]
    rng = np.random.default_rng(SEMILLA)
    qs = []
    for _ in range(repeticiones):
        a = rng.permutation(gd).tolist()
        m = nx.bipartite.configuration_model(a, ge, seed=int(rng.integers(1e9)))
        r = nx.Graph(m)
        r.remove_edges_from(nx.selfloop_edges(r))
        # el modelo de configuración numera 0..len(a)-1 a los directores y el resto a las entidades
        r = nx.relabel_nodes(r, {i: ("D", i) if i < len(a) else ("E", i) for i in r.nodes})
        qs.append(modularidad_barber(r, _louvain(r, semilla=int(rng.integers(1e9)))[0]))
    qs = np.array(qs)
    return {"Q_observado": q_obs, "Q_nulo_media": qs.mean(), "Q_nulo_de": qs.std(ddof=1),
            "z": (q_obs - qs.mean()) / qs.std(ddof=1), "p_empirico": (np.sum(qs >= q_obs) + 1) / (len(qs) + 1)}


def paso_comunidades(gc: nx.Graph, e: pd.DataFrame) -> tuple[pd.DataFrame, list, float]:
    com, q = _louvain(gc)                  # una sola versión: sin pesos, como la prueba
    # Orden por el valor de los proyectos dentro de cada comunidad (así coinciden tabla y colores)
    com = sorted(com, key=lambda c: -sum(w for a, b, w in gc.subgraph(c).edges(data="valor")))
    valor_total = e["valor_smmlv"].sum()
    filas = []
    for i, c in enumerate(com, start=1):
        if len(c) < MIN_COMUNIDAD:
            continue
        dirs = {n[1] for n in c if n[0] == "D"}
        ents = {n[1] for n in c if n[0] == "E"}
        p = e[e["director"].isin(dirs) & e["entidad"].isin(ents)]
        top_e = p.groupby("entidad")["valor_smmlv"].sum().sort_values(ascending=False).head(3).index
        fac = p["unidad"].value_counts(normalize=True)
        filas.append({"comunidad": i, "directores": len(dirs), "entidades": len(ents), "proyectos": len(p),
                      "valor_smmlv": round(p["valor_smmlv"].sum(), 0),
                      "%_valor": round(p["valor_smmlv"].sum() / valor_total * 100, 1),
                      "unidad_principal": f"{fac.index[0]} ({fac.iloc[0] * 100:.0f} %)" if len(fac) else "",
                      "unidades_distintas": p["unidad"].nunique(),
                      "servicio_principal": p["servicio"].mode().iat[0] if len(p) else "",
                      "entidades_principales": "; ".join(top_e)})
    return pd.DataFrame(filas), com, q


# ----------------------------------------------------------------------------
# Paso 4. Facultades que comparten clientes
# ----------------------------------------------------------------------------

def paso_facultades(h: pd.DataFrame) -> tuple[pd.DataFrame, nx.Graph]:
    fe = h.dropna(subset=["entidad"])
    conj = fe.groupby("unidad")["entidad"].agg(set)
    proyectos = fe.groupby("unidad").size()
    F = nx.Graph()
    for u in conj.index:
        F.add_node(u, proyectos=int(proyectos[u]), entidades=len(conj[u]))
    filas = []
    for a, b in combinations(conj.index, 2):
        comunes = len(conj[a] & conj[b])
        if comunes:
            jac = comunes / len(conj[a] | conj[b])
            F.add_edge(a, b, comunes=comunes, jaccard=jac)
            filas.append({"unidad_1": a, "unidad_2": b, "entidades_en_comun": comunes, "jaccard": round(jac, 3)})
    t = pd.DataFrame(filas)
    if len(t):
        t = t.sort_values(["entidades_en_comun", "jaccard"], ascending=False).head(20)
    return t, F



MIN_ENTIDADES_GRUPOS = 10   # facultades con menos entidades distintas no se agrupan (regla del analista)


def grupos_por_clientes(h: pd.DataFrame, k_max: int = 8) -> tuple[pd.DataFrame | None, object]:
    """Agrupamiento jerárquico aglomerativo de las facultades por los clientes que comparten
    (Aprendizaje Automático; James et al., 2021, sec. 12.4.2). La distancia entre dos facultades es
    1 - Jaccard (Jaccard, 1912): 0 si tienen exactamente las mismas entidades, 1 si no comparten
    ninguna. Enlace promedio, porque no supone distancias euclidianas (Ward sí). El número de grupos se
    elige por el coeficiente de silueta (Rousseeuw, 1987). Complementa a Louvain con un método visto
    en la especialización y que no depende de la red bipartita."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_score
    fe = h.dropna(subset=["entidad"])
    conj = fe.groupby("unidad")["entidad"].agg(set)
    conj = conj[conj.map(len) >= MIN_ENTIDADES_GRUPOS]
    if len(conj) < 4:
        return None, None
    nombres = list(conj.index)
    D = np.zeros((len(nombres), len(nombres)))
    for i, j in combinations(range(len(nombres)), 2):
        a, b = conj.iloc[i], conj.iloc[j]
        D[i, j] = D[j, i] = 1 - len(a & b) / len(a | b)
    Z = linkage(squareform(D, checks=False), method="average")
    mejor = None
    for k in range(2, min(k_max, len(nombres) - 1) + 1):
        et = fcluster(Z, k, criterion="maxclust")
        if len(set(et)) < 2:
            continue
        sil = silhouette_score(D, et, metric="precomputed")
        if mejor is None or sil > mejor[1]:
            mejor = (k, sil, et)
    k, sil, et = mejor
    out = pd.DataFrame({"unidad": nombres, "grupo": et, "entidades": [len(c) for c in conj]})
    out = out.sort_values(["grupo", "entidades"], ascending=[True, False]).reset_index(drop=True)
    out.attrs.update(k=k, silueta=sil, jaccard_medio=float(1 - D[np.triu_indices(len(nombres), 1)].mean()))
    return out, (Z, nombres)


def fig_dendrograma(Z_nombres, k: int):
    from scipy.cluster.hierarchy import dendrogram
    _estilo()
    Z, nombres = Z_nombres
    fig, ax = plt.subplots(figsize=(9, max(4, 0.22 * len(nombres))))
    corte = Z[-(k - 1), 2] if k > 1 else None
    dendrogram(Z, labels=[n[:45] for n in nombres], orientation="right", ax=ax, color_threshold=corte,
               above_threshold_color="#999999", leaf_font_size=7)
    if corte is not None:
        ax.axvline(corte, color="#c00000", ls="--", lw=0.8)
    ax.set_xlabel("Distancia (1 - Jaccard), enlace promedio")
    ax.set_title(f"Facultades agrupadas por los clientes que comparten ({k} grupos; línea roja: corte)")
    fig.tight_layout()
    return fig

# ----------------------------------------------------------------------------
# Paso 5. Fragilidad
# ----------------------------------------------------------------------------

def paso_fragilidad(e: pd.DataFrame) -> pd.DataFrame:
    """Para cada fracción de directores retirados: % del valor (y de entidades) que queda en
    entidades con al menos un director conocido. Retiro dirigido (de mayor a menor valor) y al azar."""
    rel = e.groupby(["entidad", "director"]).size().reset_index()[["entidad", "director"]]
    valor_ent = e.groupby("entidad")["valor_smmlv"].sum()
    orden = e.groupby("director")["valor_smmlv"].sum().sort_values(ascending=False).index.to_numpy()
    total_v, total_e = valor_ent.sum(), len(valor_ent)

    def conservado(retirados: set) -> tuple[float, float]:
        vivas = set(rel.loc[~rel["director"].isin(retirados), "entidad"])
        return valor_ent[valor_ent.index.isin(vivas)].sum() / total_v * 100, len(vivas) / total_e * 100

    rng = np.random.default_rng(SEMILLA)
    filas = []
    for f in FRACCIONES:
        k = int(round(f * len(orden)))
        v_d, e_d = conservado(set(orden[:k]))
        az = np.array([conservado(set(rng.choice(orden, k, replace=False))) for _ in range(REPETICIONES_AZAR)]) if k else np.array([[100.0, 100.0]])
        filas.append({"%_directores_retirados": f * 100, "directores_retirados": k,
                      "valor_conservado_%_dirigido": round(v_d, 1),
                      "valor_conservado_%_azar": round(az[:, 0].mean(), 1),
                      "valor_azar_IC95": f"{np.percentile(az[:, 0], 2.5):.1f} a {np.percentile(az[:, 0], 97.5):.1f}",
                      "entidades_conservadas_%_dirigido": round(e_d, 1),
                      "entidades_conservadas_%_azar": round(az[:, 1].mean(), 1)})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

PALETA = ["#1f4e79", "#c55a11", "#548235", "#7030a0", "#bf9000", "#2e75b6", "#c00000", "#00897b"]


def _estilo():
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})   # 300 ppp: calidad de impresión


def fig_red(gc: nx.Graph, com: list, etiquetas: int = 8):
    """Componente principal: directores (círculos) y entidades (cuadrados), color = comunidad
    (las 8 de mayor valor), tamaño = valor."""
    _estilo()
    pos = nx.spring_layout(gc, seed=SEMILLA, k=1.2 / np.sqrt(len(gc)), iterations=60, weight="proyectos")
    color = {n: "#cfcfcf" for n in gc}
    for i, c in enumerate(com[:len(PALETA)]):
        for n in c:
            color[n] = PALETA[i]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    nx.draw_networkx_edges(gc, pos, ax=ax, width=0.3, alpha=0.25, edge_color="#888888")
    for tipo, forma in (("director", "o"), ("entidad", "s")):
        nodos = _lado(gc, tipo)
        tam = [6 + 55 * np.sqrt(gc.degree(n, weight="valor") / 1000) for n in nodos]
        nx.draw_networkx_nodes(gc, pos, nodelist=nodos, node_shape=forma, node_size=tam, ax=ax,
                               node_color=[color[n] for n in nodos], linewidths=0, alpha=0.85)
    ents = sorted(_lado(gc, "entidad"), key=lambda n: -gc.degree(n, weight="valor"))[:etiquetas]
    for n in ents:
        import textwrap
        txt = textwrap.fill(n[1], 26)              # nombre completo en varias líneas
        ax.annotate(txt, pos[n], fontsize=6.5, xytext=(4, 4), textcoords="offset points",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    ax.set_title("Red director (círculos) - entidad (cuadrados), componente principal\n"
                 "Color = comunidad de Louvain (las 8 de mayor valor; gris = otras). Tamaño = valor", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    return fig


def fig_grados(G: nx.Graph):
    """Distribución complementaria acumulada de grados en escala log-log."""
    _estilo()
    fig, ax = plt.subplots(figsize=(6, 4))
    for tipo, nombre, c in (("director", "Entidades por director", "#1f4e79"), ("entidad", "Directores por entidad", "#c55a11")):
        g = np.sort([G.degree(n) for n in _lado(G, tipo)])
        ccdf = 1 - np.arange(len(g)) / len(g)
        ax.loglog(g, ccdf, marker="o", ms=3, ls="none", color=c, alpha=0.7, label=nombre)
    ax.set_xlabel("Grado k (número de contrapartes)")
    ax.set_ylabel("P(grado >= k)")
    ax.set_title("Distribución de grados: la mayoría tiene 1 o 2 contrapartes y unos pocos muchas", fontsize=9)
    ax.grid(alpha=0.3, which="both"); ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def fig_facultades(F: nx.Graph, minimo: int = MIN_ENTIDADES_COMUNES):
    """Todas las unidades con proyectos con entidad, en un círculo agrupadas por sede. Enlace si
    comparten `minimo` o más entidades (grosor = entidades en común). Tamaño = proyectos con entidad.
    Las unidades sin enlaces también se dibujan (en gris claro) para que ninguna desaparezca."""
    _estilo()
    H = F.copy()
    H.remove_edges_from([(a, b) for a, b, w in F.edges(data="comunes") if w < minimo])
    fig, ax = plt.subplots(figsize=(9, 9))
    if len(H) == 0:
        ax.text(0.5, 0.5, "Sin unidades con entidades registradas", ha="center"); ax.axis("off")
        return fig
    sede = {n: (n.split(" - ")[0] if " - " in n else "") for n in H}
    orden = sorted(H, key=lambda n: (sede[n], -H.nodes[n]["proyectos"]))
    ang = {n: 2 * np.pi * i / len(orden) for i, n in enumerate(orden)}
    pos = {n: (np.cos(a), np.sin(a)) for n, a in ang.items()}
    w = np.array([H[a][b]["comunes"] for a, b in H.edges()])
    if len(w):
        nx.draw_networkx_edges(H, pos, ax=ax, width=0.3 + 4 * w / w.max(), alpha=0.3, edge_color="#1f4e79")
    sedes = sorted(set(sede.values()))
    col = {s_: PALETA[i % len(PALETA)] for i, s_ in enumerate(sedes)}
    p = np.array([H.nodes[n]["proyectos"] for n in H])
    aislada = {n: H.degree(n) == 0 for n in H}
    nx.draw_networkx_nodes(H, pos, ax=ax, node_size=30 + 500 * np.sqrt(p / p.max()),
                           node_color=["#d9d9d9" if aislada[n] else col[sede[n]] for n in H],
                           edgecolors=[col[sede[n]] for n in H], linewidths=1, alpha=0.9)
    for n, a in ang.items():
        txt = n.split(" - ", 1)[-1].replace("Facultad de ", "Fac. ").replace("Instituto de ", "Inst. ")
        import textwrap
        txt = textwrap.fill(txt, 34)
        grados = np.degrees(a)
        voltear = 90 < grados < 270
        ax.text(1.08 * np.cos(a), 1.08 * np.sin(a), txt + (" (sin enlace)" if aislada[n] else ""), fontsize=6.5,
                rotation=grados + (180 if voltear else 0), rotation_mode="anchor",
                ha="right" if voltear else "left", va="center", color=col[sede[n]],
                style="italic" if aislada[n] else "normal")
    for s_, c in col.items():
        if s_:
            ax.scatter([], [], color=c, label=s_, s=40)
    if len(sedes) > 1:
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(-0.05, 1.02))
    ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.75, 1.75); ax.set_aspect("equal")
    ax.set_title(f"Unidades que comparten entidades contratantes (enlace: {minimo} o más en común;\n"
                 "grosor = entidades en común; tamaño = proyectos con entidad; gris = sin enlace)", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    return fig


def fig_fragilidad(frag: pd.DataFrame):
    _estilo()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = frag["%_directores_retirados"]
    ax.plot(x, frag["valor_conservado_%_dirigido"], marker="o", color="#c00000", label="Retiro de los de mayor valor")
    lo = frag["valor_azar_IC95"].str.split(" a ").str[0].astype(float)
    hi = frag["valor_azar_IC95"].str.split(" a ").str[1].astype(float)
    ax.plot(x, frag["valor_conservado_%_azar"], marker="o", color="#1f4e79", label="Retiro al azar (media)")
    ax.fill_between(x, lo, hi, color="#1f4e79", alpha=0.15, label="Azar, IC 95 %")
    ax.set_xlabel("% de directores retirados")
    ax.set_ylabel("% del valor en entidades con\nalgún director conocido")
    ax.set_ylim(0, 102); ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Fragilidad: la relación con los clientes depende de pocos directores", fontsize=9)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Ejecución
# ----------------------------------------------------------------------------

def ejecutar(d: DatosIntegrados, carpeta: Path) -> Resultado:
    h, e, G = paso_red(d)
    gc = componente_principal(G)
    est = paso_estructura(G, gc)
    cen = paso_centralidad(G, gc)
    comunidades, com, q_pesos = paso_comunidades(gc, e)
    prueba = prueba_modularidad(gc)
    fac_t, F = paso_facultades(h)
    grupos, arbol = grupos_por_clientes(h)
    frag = paso_fragilidad(e)

    est += [("Comunidades de Louvain en el componente principal", len(com)),
            (f"Comunidades con {MIN_COMUNIDAD} o más nodos", len(comunidades)),
            ("Modularidad bipartita de Barber (sin pesos): observada", f"{prueba['Q_observado']:.3f}"),
            (f"Modularidad bipartita de Barber: redes al azar ({REPETICIONES_NULO}), media (DE)",
             f"{prueba['Q_nulo_media']:.3f} ({prueba['Q_nulo_de']:.3f})"),
            ("Prueba frente al modelo nulo: z (p empírico)", f"{prueba['z']:.1f} ({prueba['p_empirico']:.3f})")]
    estructura = pd.DataFrame(est, columns=["medida", "valor"])
    estructura["valor"] = estructura["valor"].astype(str)

    carpeta.mkdir(parents=True, exist_ok=True)
    figuras = []
    minimo = 1 if d.sede else MIN_ENTIDADES_COMUNES
    for fig, nombre in ((fig_red(gc, com), "1_red_director_entidad.png"), (fig_grados(G), "2_grados.png"),
                        (fig_facultades(F, minimo), "3_facultades_comparten.png"),
                        (fig_fragilidad(frag), "4_fragilidad.png")):
        figuras.append(carpeta / nombre); fig.savefig(figuras[-1]); plt.close(fig)
    if grupos is not None:
        fig = fig_dendrograma(arbol, grupos.attrs["k"])
        figuras.append(carpeta / "5_dendrograma_facultades.png"); fig.savefig(figuras[-1]); plt.close(fig)

    dir_c = cen[cen["tipo"] == "director"].drop(columns="tipo").head(20)
    ent_c = cen[cen["tipo"] == "entidad"].drop(columns="tipo").head(20)
    tablas = {"estructura": estructura, "directores_centrales": dir_c, "entidades_centrales": ent_c,
              "comunidades": comunidades.head(20), "facultades_comparten": fac_t, "fragilidad": frag}
    lectura = _lectura(d, h, e, G, estructura, cen, comunidades, prueba, fac_t, frag, F, minimo)
    if grupos is not None:
        tablas["grupos_por_clientes"] = (grupos, pd.DataFrame([grupos.attrs]))
        i = lectura.find("6. FRAGILIDAD")
        lectura = lectura[:i] + _lectura_grupos(grupos) + "\n" + lectura[i:]
    return Resultado(tablas, figuras, lectura)


def _lectura_grupos(g: pd.DataFrame) -> str:
    lineas = "\n".join(f"  - Grupo {k}: {', '.join(v['unidad'].head(5))}{' y otras' if len(v) > 5 else ''} ({len(v)} unidades)."
                        for k, v in g.groupby("grupo"))
    return f"""5b. GRUPOS DE FACULTADES POR CLIENTES COMPARTIDOS (hoja grupos_por_clientes, figura 5)
- Método del curso de Aprendizaje Automático: agrupamiento jerárquico aglomerativo con distancia
  1 - Jaccard entre los conjuntos de entidades de cada facultad (con al menos {MIN_ENTIDADES_GRUPOS} entidades) y enlace
  promedio. Número de grupos por el coeficiente de silueta: k = {g.attrs['k']} (silueta = {g.attrs['silueta']:.2f}).
- El índice de Jaccard medio entre facultades es {g.attrs['jaccard_medio']:.3f}: comparten muy pocos clientes, así que los
  grupos son débiles{' (silueta menor que 0,25: no hay una estructura clara)' if g.attrs['silueta'] < 0.25 else ''}.
{lineas}
- Lectura: {_lectura_sedes(g)} Este método no usa la red de directores, solo los clientes de cada
  facultad, así que sirve de contraste para las comunidades de Louvain.
"""


def _lectura_sedes(g: pd.DataFrame) -> str:
    if not g["unidad"].str.contains(" - ").all():
        return "los grupos reúnen facultades que atienden a las mismas entidades."
    sede = g["unidad"].str.split(" - ").str[0]
    puros = sum(sede[g["grupo"] == k].nunique() == 1 for k in g["grupo"].unique())
    return (f"{puros} de los {g['grupo'].nunique()} grupos reúnen facultades de una sola sede: los clientes se "
            "comparten sobre todo dentro de cada sede.")


def _texto_p(prueba: dict) -> str:
    minimo = 1 / (REPETICIONES_NULO + 1)
    if prueba["p_empirico"] <= minimo + 1e-12:
        return f"Ninguna red aleatoria lo alcanzó\n  (ese p es el mínimo posible con {REPETICIONES_NULO} redes)."
    k = round(prueba["p_empirico"] * (REPETICIONES_NULO + 1) - 1)
    return f"{k} de las {REPETICIONES_NULO} redes aleatorias lo igualaron o superaron."


def _lectura(d, h, e, G, estructura, cen, comunidades, prueba, fac_t, frag, F, minimo) -> str:
    v = dict(estructura.values)
    alcance = d.sede or "toda la universidad"
    dirs = cen[cen["tipo"] == "director"]
    ents = cen[cen["tipo"] == "entidad"]
    rho = dirs[["grado", "intermediacion"]].corr(method="spearman").iloc[0, 1]
    f = frag.set_index("%_directores_retirados")
    f10 = f.loc[10.0] if 10.0 in f.index else f.iloc[-1]
    txt = f"""M2 REDES - LECTURA DE RESULTADOS
Alcance: {alcance}. Corte de datos: {d.fecha_corte.date()}.

1. PREGUNTA
¿Quién trabaja con quién? ¿Hay grupos estables de directores y entidades, quiénes los conectan y
qué tan frágil es la relación con los clientes?

2. LA RED (hoja estructura, figuras 1 y 2)
- {len(e)} de {len(h)} proyectos desde 2018 tienen director y entidad registrados (los cursos abiertos
  al público no tienen entidad). Con ellos se forma una red de {v['Directores']} directores y {v['Entidades']} entidades
  unidos por {v['Relaciones director-entidad (aristas)']} relaciones.
- Componente principal: {v['Componente principal: % de nodos']} de los actores y {v['Componente principal: % del valor']} del valor están conectados entre sí
  (directa o indirectamente). El resto son grupos pequeños aislados.
- Densidad {v['Densidad bipartita (aristas / posibles)']}: cada director trabaja con muy pocas de las entidades posibles.
  {v['Directores con una sola entidad']} de los directores trabajó con una sola entidad y {v['Entidades con un solo director']} de las entidades con un
  solo director. La distribución de grados (figura 2) tiene cola larga: pocos actores muy conectados.

3. CENTRALIDAD (hojas directores_centrales y entidades_centrales)
- La intermediación mide qué tanto un actor está en los caminos más cortos entre otros: quien
  la tiene alta es un puente entre grupos que de otro modo no se conectarían.
- Entidades más centrales: {'; '.join(a.rstrip('.') for a in ents['actor'].head(5))}.
- Directores más centrales: {', '.join(dirs['actor'].head(5))} (código).
- Correlación de Spearman entre grado e intermediación de los directores: {rho:.2f}. Trabajar con
  más entidades suele significar ser más puente, pero no siempre: la hoja muestra quién conecta
  grupos distintos con pocas entidades.

4. COMUNIDADES (hoja comunidades, figura 1)
- Louvain agrupa directores y entidades que trabajan más entre sí que con el resto.
  La partición se evalúa con la modularidad bipartita de Barber (2007), Q_B = {prueba['Q_observado']:.3f}
  (sin pesos), que solo admite aristas entre directores y entidades en el modelo nulo.
- Prueba frente al azar: en {REPETICIONES_NULO} redes bipartitas aleatorias con los mismos grados, Q_B promedio = {prueba['Q_nulo_media']:.3f}.
  Las redes poco densas tienen modularidad alta incluso al azar; por eso se compara. La red real tiene
  Q_B = {prueba['Q_observado']:.3f} (z = {prueba['z']:.1f}, p = {prueba['p_empirico']:.3f}). {_texto_p(prueba)}
  {'La estructura de comunidades es real, no producto de cuántas relaciones tiene cada actor.' if prueba['p_empirico'] < 0.05 else 'No hay evidencia de que la estructura sea distinta del azar.'}
- Comunidades de mayor valor:
"""
    for _, c in comunidades.head(5).iterrows():
        txt += (f"  - {c['comunidad']}: {c['directores']} directores, {c['entidades']} entidades, {c['%_valor']:.1f} % del valor;"
                f" {c['unidad_principal']}; {c['servicio_principal'].lower()}.\n"
                f"    Entidades: {c['entidades_principales']}.\n")
    if len(fac_t):
        p0 = fac_t.iloc[0]
        txt += f"""
5. UNIDADES QUE COMPARTEN CLIENTES (hoja facultades_comparten, figura 3)
- Dos unidades se unen si contrataron con las mismas entidades. La similitud de Jaccard es la
  proporción de entidades en común sobre el total de entidades de ambas (0 a 1).
- Par con más clientes en común: {p0['unidad_1']} y {p0['unidad_2']}
  ({p0['entidades_en_comun']} entidades; Jaccard = {p0['jaccard']:.2f}). Son candidatos naturales a ofertas conjuntas.
- En la figura aparecen las {len(F)} unidades con proyectos con entidad registrada; se dibuja el enlace
  cuando comparten {minimo} o más entidades.
"""
        sueltas = [n for n in F if all(w < minimo for *_, w in F.edges(n, data="comunes"))]
        if sueltas:
            txt += ("- Sin enlace con ese umbral (comparten menos entidades o tienen pocos proyectos con entidad,\n"
                    "  porque su oferta es sobre todo de cursos abiertos): " + "; ".join(sueltas) + ".\n")
    txt += f"""
6. FRAGILIDAD (hoja fragilidad, figura 4)
- Se mide qué parte del valor queda en entidades que pierden a todos los directores con quienes
  han trabajado (la relación tendría que empezar de cero).
- Si se retira el 10 % de directores de mayor valor, ese valor sin director conocido es el
  {100 - f10['valor_conservado_%_dirigido']:.1f} %; con un retiro al azar del mismo tamaño, el {100 - f10['valor_conservado_%_azar']:.1f} % (IC 95 % del valor conservado:
  {f10['valor_azar_IC95']}). El retiro dirigido causa {(100 - f10['valor_conservado_%_dirigido']) / max(100 - f10['valor_conservado_%_azar'], 0.1):.0f} veces más pérdida que el azar.
  Con el 20 %: {100 - f.loc[20.0, 'valor_conservado_%_dirigido']:.1f} % frente a {100 - f.loc[20.0, 'valor_conservado_%_azar']:.1f} %.
- Lectura: la relación con los clientes que más aportan depende de pocas personas. Es la misma
  concentración de M1 vista como red: un riesgo para la continuidad de la extensión.

7. CÓMO USARLO
- Para cada entidad importante conviene que haya más de un director con experiencia con ella.
- Las comunidades muestran equipos de facto; las unidades que comparten clientes pueden
  coordinar su oferta en lugar de competir.
"""
    return txt
