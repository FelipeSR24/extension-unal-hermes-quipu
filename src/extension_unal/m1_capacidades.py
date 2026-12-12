"""M1. Capacidades: qué se contrata, con quién, por cuánto y quién lo hace.

Fuentes
- Hermes: proyectos establecidos que iniciaron desde 2018 (portafolio, clientes y directores).
  El valor es el de Hermes (Quipu lo sobreestima) y se expresa en salarios mínimos (SMMLV) del
  año de inicio, para comparar años distintos sin el efecto de la inflación.
- RUP: contratos certificables con su clasificación UNSPSC (catálogo de bienes y servicios de
  Naciones Unidas que usa Colombia Compra Eficiente). Es la experiencia que la universidad puede
  acreditar en una licitación: la mejor medida disponible de sus capacidades.

Métodos
1. Portafolio: proyectos y valor por tipo de servicio (submodalidad agrupada).
2. Clientes: tipo de entidad y concentración del valor entre entidades: curva de Lorenz,
   coeficiente de Gini (IC por bootstrap), índice de Herfindahl-Hirschman (HHI) y número de
   entidades que suman el 80 % del valor. Recurrencia: entidades que contratan más de una vez.
3. Especialización: tabla facultad x segmento UNSPSC (RUP), con UN segmento por contrato (el que
   más clases UNSPSC tiene en ese contrato) para que cada contrato cuente una sola vez, como exige la
   independencia de la prueba. Chi-cuadrado de independencia (p-valor por Monte Carlo cuando hay
   frecuencias esperadas bajas), V de Cramér, residuos ajustados de Haberman con umbral de
   Bonferroni (son muchas celdas a la vez) y análisis de correspondencias simple (Greenacre, 2017),
   que resume la tabla en un mapa de dos dimensiones.
4. Directores: concentración de proyectos y valor, y diversidad (modalidades y tipos de entidad).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .estadistica import chi_cuadrado
from .integracion import DatosIntegrados
from .m4_indicadores import codificar_directores

INICIO = pd.Timestamp("2018-01-01")
# Salario mínimo mensual legal vigente por año (decretos del Ministerio del Trabajo; 2015: Decreto
# 2731 de 2014; 2026: Decreto 1469 de 2025 y Decreto 0159 de 2026, transitorio, mismo valor).
SMMLV = {2013: 589500, 2014: 616000, 2015: 644350, 2016: 689455, 2017: 737717, 2018: 781242, 2019: 828116,
         2020: 877803, 2021: 908526, 2022: 1000000, 2023: 1160000, 2024: 1300000, 2025: 1423500, 2026: 1750905}
MIN_FILA_CA = 30         # contratos mínimos para que una unidad defina los ejes (nacional)
MIN_FILA_CA_SEDE = 10    # lo mismo con una sola sede; las demás unidades entran como suplementarias
SEGMENTOS_CA = 8         # segmentos UNSPSC más frecuentes; el resto se agrupa
SEMILLA = 2026

GRUPOS_SERVICIO = [  # (palabra clave en submodalidad, grupo)
    ("Consultor", "Consultorías y asesorías"), ("Concepto", "Consultorías y asesorías"),
    ("Interventor", "Interventorías"), ("Laboratorio", "Laboratorio y otros servicios"),
    ("Otros Servicios", "Laboratorio y otros servicios"), ("Diplomado", "Diplomados"),
    ("Curso", "Cursos"), ("Evento", "Eventos académicos"), ("Congreso", "Eventos académicos"),
    ("Conferencia", "Eventos académicos"), ("Seminario", "Eventos académicos"), ("Taller", "Eventos académicos"),
    ("Coloquio", "Eventos académicos"), ("Solidaria", "Extensión solidaria"),
]

SEGMENTO_CORTO = {
    "Servicios de Gestión, Servicios Profesionales de Empresa y Servicios Administrativos": "Gestión y administración",
    "Servicios Basados en Ingeniería, Investigación y Tecnología": "Ingeniería e investigación",
    "Servicios Educativos y de Formación": "Educación y formación",
    "Servicios Políticos y de Asuntos Cívicos": "Asuntos políticos y cívicos",
    "Servicios Medioambientales": "Medio ambiente",
    "Servicios de Salud": "Salud",
    "Servicios Financieros y de Seguros": "Financieros y seguros",
    "Servicios Públicos y Servicios Relacionados con el Sector Público": "Sector público",
    "Instrumentos Musicales, Juegos, Juguetes, Artes, Artesanías y Equipo educativo, Materiales, Accesorios y Suministros":
        "Artes y equipo educativo",
    "Servicios de Edificación, Construcción de Instalaciones y Mantenimiento": "Construcción y mantenimiento",
    "Terrenos, Edificios, Estructuras y Vías": "Terrenos y vías",
    "Servicios de Contratación Agrícola, Pesquera, Forestal y de Fauna": "Agropecuario y forestal",
}
MINUSCULAS = {"De", "Del", "La", "Las", "Los", "Y", "E", "En", "Para", "A", "El"}


def nombre_unidad(texto: str) -> str:
    """'FACULTAD DE CIENCIAS HUMANAS Y ECONÓMICAS' -> 'Facultad de Ciencias Humanas y Económicas'."""
    if not isinstance(texto, str) or not texto.strip():
        return "Nivel de sede (sin facultad)"
    texto = texto.replace("¿", "").replace("\ufffd", "")   # caracteres perdidos en la exportación
    pal = texto.strip().title().split(" ")
    return " ".join(p.lower() if i and p in MINUSCULAS else p for i, p in enumerate(pal))


DESCRIPCIONES = {
    "portafolio": "Proyectos establecidos desde 2018 por tipo de servicio: cantidad, valor total y mediano (SMMLV).",
    "clientes": "Valor y proyectos por tipo de entidad contratante y tipo de servicio.",
    "concentracion": "Concentración del valor entre entidades y directores: Gini (IC 95 %), HHI y cuántos suman el 80 %.",
    "entidades_principales": "Las 20 entidades de mayor valor: proyectos, valor, facultades y servicios.",
    "especializacion": ("Facultad x segmento UNSPSC principal (RUP, un segmento por contrato): prueba chi-cuadrado "
                        "(con p de Monte Carlo) y combinaciones por encima de lo esperado (residuo ajustado, Bonferroni)."),
    "correspondencias": "Análisis de correspondencias: inercia por dimensión y coordenadas de facultades y segmentos.",
    "directores_principales": "Los 20 directores de mayor valor (código): proyectos, modalidades, entidades y valor.",
}


@dataclass
class Resultado:
    tablas: dict[str, pd.DataFrame]
    figuras: list[Path] = field(default_factory=list)
    lectura: str = ""


# ----------------------------------------------------------------------------
# Paso 1. Bases
# ----------------------------------------------------------------------------

def grupo_servicio(sub: pd.Series, modalidad: pd.Series) -> pd.Series:
    out = pd.Series("Otros", index=sub.index, dtype="object")
    texto = sub.fillna("").astype(str)
    for clave, grupo in reversed(GRUPOS_SERVICIO):  # la primera coincidencia de la lista gana
        out[texto.str.contains(clave, case=False)] = grupo
    out[(out == "Otros") & modalidad.fillna("").str.startswith("Educación Continua")] = "Cursos"
    return out


def tipo_entidad(orden: pd.Series, tipologia: pd.Series) -> pd.Series:
    """Primer orden no vacío ('; Nacional' -> 'Nacional'). Sin entidad y abierto al público ->
    'Abierto al público' (educación continua con inscripciones)."""
    o = orden.fillna("").astype(str).str.split(";").map(lambda xs: next((x.strip() for x in xs if x.strip()), ""))
    o = o.replace("", np.nan)
    o = o.where(o.notna(), np.where(tipologia.eq("Abiertas al público").fillna(False).astype(bool), "Abierto al público", "Sin dato"))
    return o


def paso_bases(d: DatosIntegrados) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Proyectos Hermes establecidos desde 2018 y contratos RUP (una fila por contrato, con su segmento principal)."""
    h = d.proyectos[d.proyectos["establecido"].fillna(False) & (d.proyectos["fecha_inicio"] >= INICIO)].copy()
    anio = h["fecha_inicio"].dt.year
    v = h["valor_proyecto"].where(h["valor_proyecto"] > 1)
    h["valor_smmlv"] = v / anio.map(SMMLV)
    h["servicio"] = grupo_servicio(h["submodalidad"], h["modalidad"])
    h["tipo_entidad"] = tipo_entidad(h["orden_entidad"], h["tipologia_ecp"])
    llave = codificar_directores(d)
    h["director"] = h["documento_director"].map(llave.set_index("documento_director")["codigo"])
    h["entidad"] = h["entidad_documento"].map(d.entidades["nombre"])

    r = d.rup.copy() if d.rup is not None else pd.DataFrame()
    if len(r):
        if d.sede is not None:
            r = r[r["sede"] == d.sede]
        fac = r["facultad"].map(nombre_unidad)
        r["unidad"] = fac if d.sede is not None else r["sede"].fillna("Sin sede") + " - " + fac
        r = r.dropna(subset=["segmento"])
        # Un segmento por contrato: el que tiene más filas UNSPSC en el contrato (empate: orden alfabético).
        # Así cada contrato es una sola observación en la tabla de contingencia (independencia).
        cuenta = r.groupby(["id_contrato", "segmento"]).size().rename("_k").reset_index()
        principal = (cuenta.sort_values(["id_contrato", "_k", "segmento"], ascending=[True, False, True])
                     .drop_duplicates("id_contrato")[["id_contrato", "segmento"]])
        r = r.drop_duplicates("id_contrato").drop(columns="segmento").merge(principal, on="id_contrato")
    return h, r


# ----------------------------------------------------------------------------
# Paso 2. Portafolio y clientes
# ----------------------------------------------------------------------------

def paso_portafolio(h: pd.DataFrame) -> pd.DataFrame:
    g = h.groupby("servicio").agg(proyectos=("codigo_hermes", "size"), valor_total_smmlv=("valor_smmlv", "sum"),
                                  valor_mediano_smmlv=("valor_smmlv", "median"))
    g["%_proyectos"] = (g["proyectos"] / g["proyectos"].sum() * 100).round(1)
    g["%_valor"] = (g["valor_total_smmlv"] / g["valor_total_smmlv"].sum() * 100).round(1)
    g = g.sort_values("valor_total_smmlv", ascending=False).round({"valor_total_smmlv": 0, "valor_mediano_smmlv": 1})
    return g.reset_index()


def paso_clientes(h: pd.DataFrame) -> pd.DataFrame:
    t = h.pivot_table(index="tipo_entidad", columns="servicio", values="valor_smmlv", aggfunc="sum", fill_value=0)
    t = (t / t.values.sum() * 100).round(1)
    resumen = h.groupby("tipo_entidad").agg(proyectos=("codigo_hermes", "size"), valor_smmlv=("valor_smmlv", "sum"))
    resumen["%_valor"] = (resumen["valor_smmlv"] / resumen["valor_smmlv"].sum() * 100).round(1)
    out = resumen.join(t.add_prefix("% del valor total: ")).sort_values("valor_smmlv", ascending=False)
    return out.round({"valor_smmlv": 0}).reset_index()


# ----------------------------------------------------------------------------
# Paso 3. Concentración
# ----------------------------------------------------------------------------

def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def concentracion(valores: pd.Series, nombre: str, b: int = 1000) -> dict:
    """Gini con IC 95 % por bootstrap (percentiles), HHI (0 a 10.000) y cuántos suman el 80 %."""
    x = valores[valores > 0].to_numpy(float)
    rng = np.random.default_rng(SEMILLA)
    boot = [gini(rng.choice(x, len(x), replace=True)) for _ in range(b)]
    cuota = np.sort(x)[::-1] / x.sum()
    n80 = int(np.searchsorted(np.cumsum(cuota), 0.8) + 1)
    hhi = float((cuota * 100) ** 2 @ np.ones(len(cuota)))
    return {"conjunto": nombre, "cantidad": len(x), "gini": round(gini(x), 3),
            "gini_IC95": f"{np.percentile(boot, 2.5):.3f} a {np.percentile(boot, 97.5):.3f}",
            "HHI": round(hhi, 0),
            # Umbrales de las Merger Guidelines 2023 (DOJ y FTC, sec. 2.1): < 1.000 no concentrado,
            # 1.000 a 1.800 moderado, > 1.800 alto. Es una convención de mercados que aquí se usa como
            # referencia para la dependencia de clientes, no como prueba estadística.
            "lectura_HHI": "no concentrado" if hhi < 1000 else ("moderado" if hhi <= 1800 else "alto"),
            "participacion_top10_%": round(cuota[:10].sum() * 100, 1),
            "cuantos_suman_80%": n80, "%_que_suman_80%": round(n80 / len(x) * 100, 1)}


def paso_concentracion(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    ent = h.dropna(subset=["entidad"]).groupby("entidad")["valor_smmlv"].sum()
    dire = h.dropna(subset=["director"]).groupby("director")["valor_smmlv"].sum()
    dproy = h.dropna(subset=["director"]).groupby("director").size().astype(float)
    t = pd.DataFrame([concentracion(ent, "Valor entre entidades contratantes"),
                      concentracion(dire, "Valor entre directores"),
                      concentracion(dproy, "Proyectos entre directores")])
    return t, ent, dire


def paso_entidades(h: pd.DataFrame, top: int = 20) -> tuple[pd.DataFrame, dict]:
    e = h.dropna(subset=["entidad"])
    g = e.groupby("entidad").agg(
        tipo=("tipo_entidad", lambda s: s.mode().iat[0]), proyectos=("codigo_hermes", "size"),
        valor_smmlv=("valor_smmlv", "sum"), facultades=("facultad", "nunique"),
        servicio_principal=("servicio", lambda s: s.mode().iat[0]),
        anios_con_proyectos=("fecha_inicio", lambda s: s.dt.year.nunique()))
    g["%_valor"] = (g["valor_smmlv"] / g["valor_smmlv"].sum() * 100).round(1)
    rec = g["proyectos"] >= 2
    info = {"entidades": len(g), "recurrentes": int(rec.sum()),
            "%_recurrentes": round(rec.mean() * 100, 1),
            "%_valor_recurrentes": round(g.loc[rec, "valor_smmlv"].sum() / g["valor_smmlv"].sum() * 100, 1)}
    out = g.sort_values("valor_smmlv", ascending=False).head(top).round({"valor_smmlv": 0}).reset_index()
    return out, info


def paso_directores(h: pd.DataFrame, top: int = 20) -> tuple[pd.DataFrame, dict]:
    e = h.dropna(subset=["director"])
    g = e.groupby("director").agg(
        sede=("sede", lambda s: s.mode().iat[0]), proyectos=("codigo_hermes", "size"),
        valor_smmlv=("valor_smmlv", "sum"), modalidades=("modalidad", "nunique"),
        servicios=("servicio", "nunique"), tipos_entidad=("tipo_entidad", "nunique"),
        entidades=("entidad", "nunique"), servicio_principal=("servicio", lambda s: s.mode().iat[0]))
    info = {"directores": len(g), "%_con_un_proyecto": round((g["proyectos"] == 1).mean() * 100, 1),
            "%_con_2_o_mas_servicios": round((g["servicios"] >= 2).mean() * 100, 1),
            "mediana_proyectos": float(g["proyectos"].median())}
    out = g.sort_values("valor_smmlv", ascending=False).head(top).round({"valor_smmlv": 0}).reset_index()
    return out, info


# ----------------------------------------------------------------------------
# Paso 4. Especialización: chi-cuadrado y análisis de correspondencias
# ----------------------------------------------------------------------------

def tabla_contingencia(r: pd.DataFrame, minimo: int = MIN_FILA_CA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabla unidad x segmento. Devuelve (activas, suplementarias): las unidades con menos de
    `minimo` contratos no definen los ejes del análisis de correspondencias (sus perfiles serían
    inestables), pero se proyectan en el mapa como puntos suplementarios para que ninguna falte."""
    top = r["segmento"].value_counts().head(SEGMENTOS_CA).index
    seg = r["segmento"].where(r["segmento"].isin(top), "Otros segmentos")
    t = pd.crosstab(r["unidad"], seg)
    grande = t.sum(axis=1) >= minimo
    return t[grande], t[~grande]


def residuos_ajustados(t: pd.DataFrame) -> pd.DataFrame:
    """Residuos ajustados de Haberman (1973): (observado - esperado) / raíz(E (1 - fila/n)(1 - columna/n)).
    Bajo independencia siguen aproximadamente una N(0, 1). Como se miran todas las celdas a la vez,
    el umbral se corrige por Bonferroni (umbral_bonferroni)."""
    n = t.values.sum()
    fr, fc = t.sum(axis=1).values[:, None] / n, t.sum(axis=0).values[None, :] / n
    e = fr * fc * n
    return pd.DataFrame((t.values - e) / np.sqrt(e * (1 - fr) * (1 - fc)), index=t.index, columns=t.columns)


SALTO = "\n"   # salto de línea para f-strings anidados (Python 3.11 no admite la barra invertida en ellos)


def umbral_bonferroni(celdas: int, alfa: float = 0.05) -> float:
    """z para una prueba unilateral por celda con error global alfa: z_{1 - alfa / (2 k)}."""
    from scipy import stats
    return float(stats.norm.ppf(1 - alfa / (2 * celdas)))


def correspondencias(t: pd.DataFrame, suplementarias: pd.DataFrame | None = None) -> dict:
    """Análisis de correspondencias simple por descomposición en valores singulares de la matriz de
    residuos estandarizados. Coordenadas principales de filas y columnas. Las filas suplementarias
    se ubican con la fórmula de transición (perfil de la fila por las coordenadas estándar de las
    columnas): aparecen en el mapa sin cambiar los ejes."""
    n = t.values.sum()
    p = t.values / n
    r, c = p.sum(axis=1), p.sum(axis=0)
    s = (p - np.outer(r, c)) / np.sqrt(np.outer(r, c))
    u, sv, vt = np.linalg.svd(s, full_matrices=False)
    filas = (u * sv) / np.sqrt(r)[:, None]
    cols = (vt.T * sv) / np.sqrt(c)[:, None]
    inercia = sv ** 2
    out = {"inercia": inercia, "pct": inercia / inercia.sum() * 100,
           "filas": pd.DataFrame(filas[:, :2], index=t.index, columns=["dim1", "dim2"]),
           "columnas": pd.DataFrame(cols[:, :2], index=t.columns, columns=["dim1", "dim2"]),
           "masa_filas": pd.Series(r, index=t.index), "suplementarias": None}
    if suplementarias is not None and len(suplementarias):
        sup = suplementarias[suplementarias.sum(axis=1) > 0]
        estandar = vt.T[:, :2] / np.sqrt(c)[:, None]
        perfil = sup.values / sup.values.sum(axis=1, keepdims=True)
        out["suplementarias"] = pd.DataFrame(perfil @ estandar, index=sup.index, columns=["dim1", "dim2"])
        out["contratos_suplementarias"] = sup.sum(axis=1)
    return out


def paso_especializacion(r: pd.DataFrame, minimo: int = MIN_FILA_CA):
    t, sup = tabla_contingencia(r, minimo)
    if t.shape[0] < 3 or t.shape[1] < 3:
        return t, None, None, None
    largo = t.stack().rename("contratos").reset_index().rename(columns={"level_1": "segmento"})
    largo.columns = ["unidad", "segmento", "contratos"]
    prueba = chi_cuadrado(largo.loc[largo.index.repeat(largo["contratos"])], "unidad", "segmento")
    res = residuos_ajustados(t)
    tab = res.stack().rename("residuo_ajustado").reset_index()
    tab.columns = ["unidad", "segmento", "residuo_ajustado"]
    tab = tab.merge(largo, on=["unidad", "segmento"])
    tab["%_de_la_unidad"] = (tab["contratos"] / tab["unidad"].map(t.sum(axis=1)) * 100).round(1)
    z_b = umbral_bonferroni(t.size)
    tab["supera_bonferroni"] = np.where(tab["residuo_ajustado"] > z_b, "Sí", "No")
    tab = tab[(tab["residuo_ajustado"] > 1.96) & (tab["segmento"] != "Otros segmentos")]
    tab.attrs["z_bonferroni"] = z_b
    tab = tab.sort_values(["unidad", "residuo_ajustado"], ascending=[True, False]).round({"residuo_ajustado": 1})
    ca = correspondencias(t, sup)
    return t, prueba, tab, ca


def tabla_correspondencias(ca: dict) -> pd.DataFrame:
    k = len(ca["inercia"])
    inercia = pd.DataFrame({"elemento": [f"Dimensión {i + 1}" for i in range(k)], "tipo": "inercia",
                            "dim1": ca["inercia"].round(4), "dim2": ca["pct"].round(1)})
    inercia = inercia.rename(columns={"dim1": "inercia", "dim2": "%_explicado"})
    f = ca["filas"].round(3).reset_index().rename(columns={"unidad": "elemento"}).assign(tipo="facultad")
    if ca["suplementarias"] is not None:
        f = pd.concat([f, ca["suplementarias"].round(3).reset_index().rename(columns={"unidad": "elemento"})
                       .assign(tipo="facultad (suplementaria: pocos contratos)")], ignore_index=True)
    c = ca["columnas"].round(3).reset_index().rename(columns={"segmento": "elemento"}).assign(tipo="segmento UNSPSC")
    return inercia, pd.concat([f, c], ignore_index=True)[["tipo", "elemento", "dim1", "dim2"]]


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def _estilo():
    plt.rcParams.update({"figure.dpi": 120, "font.size": 9})


def fig_portafolio(port: pd.DataFrame):
    _estilo()
    p = port.sort_values("valor_total_smmlv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    axs[0].barh(p["servicio"], p["%_proyectos"], color="#7f9cbf")
    axs[0].set_xlabel("% de proyectos")
    axs[1].barh(p["servicio"], p["%_valor"], color="#1f4e79")
    axs[1].set_xlabel("% del valor (SMMLV)")
    for ax, col in zip(axs, ["%_proyectos", "%_valor"]):
        for y, v in enumerate(p[col]):
            ax.text(v + 0.5, y, f"{v:.0f} %", va="center", fontsize=7.5)
        ax.grid(alpha=0.3, axis="x")
        ax.set_xlim(0, p[col].max() * 1.18)
    fig.suptitle("Portafolio: muchos cursos, pero el valor está en consultorías e interventorías"
                 if p["%_valor"].iloc[-1] > p["%_proyectos"].iloc[-1] else "Portafolio por tipo de servicio", fontsize=9.5)
    fig.tight_layout()
    return fig


def fig_lorenz(ent: pd.Series, dire: pd.Series, conc: pd.DataFrame):
    _estilo()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for serie, nombre, color, g in ((ent, "Entidades", "#1f4e79", conc.loc[0, "gini"]),
                                    (dire, "Directores", "#c55a11", conc.loc[1, "gini"])):
        x = np.sort(serie[serie > 0].to_numpy())
        y = np.concatenate([[0], np.cumsum(x) / x.sum()])
        ax.plot(np.linspace(0, 1, len(y)) * 100, y * 100, color=color, lw=1.6, label=f"{nombre} (Gini = {g:.2f})")
    ax.plot([0, 100], [0, 100], color="grey", ls="--", lw=0.8, label="Igualdad perfecta")
    ax.set_xlabel("% acumulado de actores (de menor a mayor valor)")
    ax.set_ylabel("% acumulado del valor")
    ax.set_title("Curva de Lorenz: concentración del valor", fontsize=9.5)
    ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def _corto(t: str, n: int = 34) -> str:
    t = SEGMENTO_CORTO.get(t, t).replace("Facultad de ", "Fac. ")
    return t if len(t) <= n else t[: n - 1] + "…"


def _separar_etiquetas(ax, puntos, textos, **kw):
    """Coloca etiquetas evitando que se monten: si una cae cerca de otra ya puesta, la baja un poco."""
    ax.figure.canvas.draw()
    a_ejes = ax.transAxes.inverted()
    puestas = []
    for (x, y), txt in zip(puntos, textos):
        px, py = a_ejes.transform(ax.transData.transform((x, y)))
        dy = 0.012
        for _ in range(12):
            if all(abs(px - qx) > 0.16 or abs(py + dy - qy) > 0.028 for qx, qy in puestas):
                break
            dy -= 0.03
        puestas.append((px, py + dy))
        ax.annotate(txt, (x, y), xytext=(px + 0.006, py + dy), textcoords="axes fraction", **kw)


def fig_correspondencias(ca: dict):
    _estilo()
    f, c = ca["filas"], ca["columnas"]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    tam = 20 + 900 * ca["masa_filas"] / ca["masa_filas"].max()
    ax.scatter(f["dim1"], f["dim2"], s=tam, color="#1f4e79", alpha=0.35, edgecolor="#1f4e79")
    sup = ca["suplementarias"]
    if sup is not None:
        ax.scatter(sup["dim1"], sup["dim2"], s=35, facecolor="white", edgecolor="#7f7f7f", ls="--", lw=1)
    ax.scatter(c["dim1"], c["dim2"], marker="^", s=60, color="#c00000")
    ax.axhline(0, color="grey", lw=0.6); ax.axvline(0, color="grey", lw=0.6)
    xs = np.r_[f["dim1"], c["dim1"], sup["dim1"] if sup is not None else []]
    ys = np.r_[f["dim2"], c["dim2"], sup["dim2"] if sup is not None else []]
    ax.set_xlim(xs.min() - 0.1, xs.max() + 0.45)
    ax.set_ylim(ys.min() - 0.15, ys.max() + 0.15)
    _separar_etiquetas(ax, c[["dim1", "dim2"]].values, [_corto(n) for n in c.index],
                       fontsize=7.5, color="#c00000", weight="bold")
    _separar_etiquetas(ax, f[["dim1", "dim2"]].values, [_corto(n, 44) for n in f.index],
                       fontsize=6.5, color="#1f4e79")
    if sup is not None:
        _separar_etiquetas(ax, sup[["dim1", "dim2"]].values,
                           [f"{_corto(n, 40)} ({int(k)})" for n, k in ca["contratos_suplementarias"].items()],
                           fontsize=6, color="#7f7f7f", style="italic")
    ax.set_xlabel(f"Dimensión 1 ({ca['pct'][0]:.1f} % de la inercia)")
    ax.set_ylabel(f"Dimensión 2 ({ca['pct'][1]:.1f} % de la inercia)")
    ax.set_title("Análisis de correspondencias: facultades (círculos, tamaño = contratos) y segmentos UNSPSC (triángulos)\n"
                 "Una facultad cerca de un segmento lo contrata más de lo que indicaría su tamaño. "
                 "Blancos = suplementarias (pocos contratos)", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Ejecución
# ----------------------------------------------------------------------------

def ejecutar(d: DatosIntegrados, carpeta: Path) -> Resultado:
    h, r = paso_bases(d)
    port = paso_portafolio(h)
    cli = paso_clientes(h)
    conc, ent, dire = paso_concentracion(h)
    top_ent, info_ent = paso_entidades(h)
    top_dir, info_dir = paso_directores(h)
    minimo = MIN_FILA_CA_SEDE if d.sede else MIN_FILA_CA
    t, prueba, espec, ca = paso_especializacion(r, minimo) if len(r) else (None, None, None, None)

    carpeta.mkdir(parents=True, exist_ok=True)
    figuras = []
    for fig, nombre in ((fig_portafolio(port), "1_portafolio.png"), (fig_lorenz(ent, dire, conc), "2_lorenz.png")):
        figuras.append(carpeta / nombre); fig.savefig(figuras[-1]); plt.close(fig)
    if ca is not None:
        fig = fig_correspondencias(ca)
        figuras.append(carpeta / "3_correspondencias.png"); fig.savefig(figuras[-1]); plt.close(fig)

    tablas = {"portafolio": port, "clientes": cli, "concentracion": conc, "entidades_principales": top_ent}
    if ca is not None:
        prueba_t = pd.DataFrame([{"prueba": "Chi-cuadrado de independencia facultad x segmento UNSPSC",
                                  "contratos": int(t.values.sum()),
                                  "chi2": round(prueba["chi2"], 1), "gl": prueba["gl"], "p_valor": prueba["p_valor"],
                                  "%_celdas_esperado<5": round(prueba["pct_celdas_esperado_menor_5"], 0),
                                  "p_valor_monte_carlo": prueba["p_valor_monte_carlo"],
                                  "umbral_residuo_bonferroni": round(espec.attrs["z_bonferroni"], 2),
                                  "V_de_Cramer": round(prueba["v_cramer"], 3),
                                  "facultades": t.shape[0], "segmentos": t.shape[1]}])
        tablas["especializacion"] = (prueba_t, espec)
        tablas["correspondencias"] = tabla_correspondencias(ca)
    tablas["directores_principales"] = top_dir
    lectura = _lectura(d, h, r, port, cli, conc, top_ent, info_ent, info_dir, t, prueba, espec, ca, minimo)
    return Resultado(tablas, figuras, lectura)


def _lectura(d, h, r, port, cli, conc, top_ent, info_ent, info_dir, t, prueba, espec, ca, minimo=MIN_FILA_CA) -> str:
    alcance = d.sede or "toda la universidad"
    p = port.set_index("servicio")
    total = h["valor_smmlv"].sum()
    c = conc.set_index("conjunto")
    ce, cd = c.loc["Valor entre entidades contratantes"], c.loc["Valor entre directores"]
    cli_i = cli.set_index("tipo_entidad")
    tipos = "; ".join(f"{k}: {v:.0f} %" for k, v in cli_i["%_valor"].head(5).items())
    txt = f"""M1 CAPACIDADES - LECTURA DE RESULTADOS
Alcance: {alcance}. Corte de datos: {d.fecha_corte.date()}.

1. PREGUNTA
¿Qué vende la universidad en extensión, a quién, por cuánto y quién lo hace?

2. DATOS
- Hermes: {len(h)} proyectos establecidos que iniciaron desde 2018. Valor: {total:,.0f} SMMLV
  (salarios mínimos del año de inicio, para comparar años sin el efecto de la inflación).
  Se usa el valor de Hermes porque Quipu lo sobreestima.
- RUP: {r['id_contrato'].nunique() if len(r) else 0} contratos certificables con su segmento UNSPSC, la clasificación
  estándar de bienes y servicios. Es la experiencia que la universidad puede acreditar.

3. PORTAFOLIO (figura 1, hoja portafolio)
"""
    for s, fila in p.head(6).iterrows():
        txt += (f"- {s}: {fila['%_proyectos']:.0f} % de los proyectos y {fila['%_valor']:.0f} % del valor "
                f"(mediana {fila['valor_mediano_smmlv']:.0f} SMMLV por proyecto).\n")
    txt += f"""
4. CLIENTES (hoja clientes)
- Valor por tipo de entidad: {tipos}.
- {info_ent['entidades']} entidades contrataron desde 2018. {info_ent['%_recurrentes']:.0f} % volvió a contratar (2 o más
  proyectos) y esas entidades suman el {info_ent['%_valor_recurrentes']:.0f} % del valor.
- Entidad de mayor valor: {top_ent.loc[0, 'entidad']} ({top_ent.loc[0, '%_valor']:.1f} % del valor, {top_ent.loc[0, 'proyectos']} proyectos).

5. CONCENTRACIÓN (figura 2, hoja concentracion)
- Gini mide la desigualdad (0 = todos aportan igual; 1 = uno solo aporta todo). Su IC se obtuvo
  por bootstrap de percentiles (1.000 remuestreos; Efron y Tibshirani, 1993). HHI va de 0 a 10.000;
  menos de 1.000 es no concentrado y más de 1.800, alto (umbrales de las Merger Guidelines 2023).
- Entidades: Gini = {ce['gini']:.2f} ({ce['gini_IC95']}); HHI = {ce['HHI']:.0f} ({ce['lectura_HHI']}).
  {ce['cuantos_suman_80%']} entidades ({ce['%_que_suman_80%']:.0f} %) suman el 80 % del valor; las 10 mayores, el {ce['participacion_top10_%']:.0f} %.
  {'Lectura: hay muchas entidades pero pocas concentran el valor; ninguna domina el mercado.' if ce['HHI'] < 1500 else 'Lectura: el valor depende de muy pocas entidades: riesgo de dependencia de clientes.'}
- Directores: Gini = {cd['gini']:.2f} ({cd['gini_IC95']}). {cd['cuantos_suman_80%']} directores ({cd['%_que_suman_80%']:.0f} %) dirigen el 80 % del valor.
  {info_dir['%_con_un_proyecto']:.0f} % de los {info_dir['directores']} directores tiene un solo proyecto; {info_dir['%_con_2_o_mas_servicios']:.0f} % ha dirigido
  dos o más tipos de servicio. La capacidad está concentrada en un grupo pequeño de directores.
"""
    if ca is not None:
        txt += f"""
6. ESPECIALIZACIÓN: QUÉ HACE CADA FACULTAD (figura 3, hojas especializacion y correspondencias)
- Tabla de {t.shape[0]} unidades (con {minimo} o más contratos RUP) por {t.shape[1]} segmentos UNSPSC.
""" + (f"""- {'Otra unidad' if len(ca['suplementarias']) == 1 else f"Otras {len(ca['suplementarias'])} unidades"} con menos contratos ({', '.join(f'{n} ({int(k)})' for n, k in ca['contratos_suplementarias'].items())})
  aparecen en el mapa como puntos suplementarios: se ubican según su perfil, pero no definen los ejes.
""" if ca['suplementarias'] is not None else "") + f"""- Cada contrato cuenta una vez, con su segmento principal ({int(t.values.sum())} contratos en la tabla).
- Chi-cuadrado de independencia: chi2 = {prueba['chi2']:.0f}, gl = {prueba['gl']}, p = {prueba['p_valor']:.4f}.
  {f"El {prueba['pct_celdas_esperado_menor_5']:.0f} % de las celdas tiene frecuencia esperada menor que 5 (regla de Cochran: máximo 20 %), así que{SALTO}  se calculó también el p-valor por Monte Carlo (2.000 permutaciones): p = {prueba['p_valor_monte_carlo']:.4f}." if prueba['pct_celdas_esperado_menor_5'] > 20 else ''}
  {'El tipo de servicio depende de la facultad: cada una tiene un perfil propio.' if prueba['p_valor'] < 0.05 else 'No hay evidencia de que el servicio dependa de la facultad.'}
  V de Cramér = {prueba['v_cramer']:.2f} (fuerza de la asociación: 0 = ninguna, 1 = total).
- Residuo ajustado > 1,96: la facultad contrata ese segmento más de lo que indicaría su tamaño
  (es su especialidad). Como se revisan {t.size} celdas a la vez, la conclusión firme exige superar el
  umbral de Bonferroni ({espec.attrs['z_bonferroni']:.2f}); {int((espec['supera_bonferroni'] == 'Sí').sum())} de las {len(espec)} combinaciones listadas lo superan
  (columna supera_bonferroni de la hoja especializacion).
- El análisis de correspondencias resume la tabla en un mapa: las dos primeras dimensiones
  explican el {ca['pct'][0]:.0f} % y el {ca['pct'][1]:.0f} % de la inercia (la variación de la tabla). Facultades
  cercanas tienen perfiles parecidos; una facultad cerca de un segmento lo contrata más que el promedio.
- Especialidades más marcadas:
"""
        fuertes = espec.sort_values("residuo_ajustado", ascending=False).head(8)
        for _, f in fuertes.iterrows():
            txt += f"  - {f['unidad']}: {f['segmento']} ({f['%_de_la_unidad']:.0f} % de sus contratos; residuo {f['residuo_ajustado']:.1f})\n"
    else:
        txt += f"""
6. ESPECIALIZACIÓN
- No se calcula: se necesitan al menos 3 unidades con {minimo} o más contratos RUP y aquí no las hay.
"""
    txt += """
7. CÓMO USARLO
- El RUP muestra qué experiencia puede acreditar cada facultad en una licitación; el mapa de
  correspondencias ayuda a ver qué facultades podrían presentarse juntas o competir entre sí.
- La concentración en pocos directores es un riesgo de capacidad: si ese grupo se retira, la
  experiencia se pierde. M2 (redes) muestra con quién trabaja cada uno.
"""
    return txt
