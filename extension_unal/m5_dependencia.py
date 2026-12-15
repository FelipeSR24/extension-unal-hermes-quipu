"""M5. Dependencia de pocos directores: la relación con las entidades contratantes.

Red bipartita director - entidad contratante (proyectos Hermes establecidos desde 2018 con
director y entidad registrados): un director y una entidad se unen si tienen al menos un
proyecto juntos; el peso es el número de proyectos y el valor (SMMLV).

Métodos
1. Estructura: tamaño, densidad, componentes y grados (con cuántas entidades trabaja cada
   director y con cuántos directores cada entidad).
2. Fragilidad: qué parte del valor queda en entidades que pierden a todos los directores con
   que han trabajado, si se retiran los directores de mayor valor, frente a retiros al azar
   (tolerancia a ataques dirigidos frente a fallas aleatorias; Albert, Jeong y Barabási, 2000),
   con intervalo de percentiles de los retiros al azar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .m0_datos import DatosIntegrados
from .m4_portafolio import paso_bases

SEMILLA = 2026
REPETICIONES_AZAR = 100
FRACCIONES = [0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]

DESCRIPCIONES = {
    "estructura": "Tamaño, densidad, componentes y grados de la red director-entidad.",
    "fragilidad": "Valor que queda en entidades con algún director conocido al retirar directores (mayor valor vs azar).",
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
    h = paso_bases(d)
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
    frag = paso_fragilidad(e)
    estructura = pd.DataFrame(est, columns=["medida", "valor"])
    estructura["valor"] = estructura["valor"].astype(str)

    carpeta.mkdir(parents=True, exist_ok=True)
    fig = fig_fragilidad(frag)
    figuras = [carpeta / "1_fragilidad.png"]
    fig.savefig(figuras[-1]); plt.close(fig)

    tablas = {"estructura": estructura, "fragilidad": frag}
    lectura = _lectura(d, e, estructura, frag)
    return Resultado(tablas, figuras, lectura)


def _lectura(d, e, estructura, frag) -> str:
    v = dict(estructura.values)
    f10 = frag[frag["%_directores_retirados"] == 10].iloc[0]
    return f"""M5 DEPENDENCIA DE POCOS DIRECTORES - LECTURA DE RESULTADOS
Corte de datos: {d.fecha_corte.date()}.

1. RED (hoja estructura)
- {v['Directores']} directores y {v['Entidades']} entidades con {v['Relaciones director-entidad (aristas)']} relaciones;
  densidad {v['Densidad bipartita (aristas / posibles)']}.
- Entidades con un solo director: {v['Entidades con un solo director']}. Directores con una sola entidad: {v['Directores con una sola entidad']}.

2. FRAGILIDAD (hoja fragilidad; figura 1)
- Si se retira el 10 % de los directores de mayor valor, queda con algún director conocido el
  {f10['valor_conservado_%_dirigido']:.0f} % del valor; con retiros al azar quedaría el {f10['valor_conservado_%_azar']:.0f} % (IC 95 %: {f10['valor_azar_IC95']}).
- La diferencia entre el retiro dirigido y el azar mide cuánto depende la relación con las
  entidades de un grupo pequeño de directores.
"""
