"""M1. Capacidades: qué se contrata, con quién, por cuánto y quién lo hace.

Fuentes
- Hermes: proyectos establecidos que iniciaron desde 2018 (portafolio, clientes y directores).
  El valor es el de Hermes (Quipu lo sobreestima) y se expresa en salarios mínimos (SMMLV) del
  año de inicio, para comparar años distintos sin el efecto de la inflación.
- RUP: contratos certificables con su clasificación UNSPSC (catálogo de bienes y servicios de
  Naciones Unidas que usa Colombia Compra Eficiente). Es la experiencia que la universidad puede
  acreditar en una licitación: la mejor medida disponible de sus capacidades.

Métodos
1. Portafolio: proyectos y valor por tipo de servicio (submodalidad agrupada). ANOVA de una vía
   del log del valor por tipo de servicio (Diseño de Experimentos; Montgomery, 2017), con validación
   de supuestos (normalidad de residuos, Levene/Brown-Forsythe), ANOVA de Welch si las varianzas
   difieren, Kruskal-Wallis como contraste no paramétrico y comparaciones de Games-Howell.
2. Clientes: tipo de entidad y concentración del valor entre entidades: curva de Lorenz,
   coeficiente de Gini (IC por bootstrap), índice de Herfindahl-Hirschman (HHI) y número de
   entidades que suman el 80 % del valor. Recurrencia: entidades que contratan más de una vez.
3. Especialización: tabla facultad x segmento UNSPSC (RUP), con UN segmento por contrato (el que
   más clases UNSPSC tiene en ese contrato) para que cada contrato cuente una sola vez, como exige la
   independencia de la prueba. Chi-cuadrado de independencia (p-valor por Monte Carlo cuando hay
   frecuencias esperadas bajas), V de Cramér, residuos ajustados de Haberman con umbral de
   Bonferroni (son muchas celdas a la vez) y análisis de correspondencias simple (Greenacre, 2017),
   que resume la tabla en un mapa de dos dimensiones. Grupos de facultades por k-medias sobre
   sus perfiles con la métrica chi-cuadrado y número de grupos por silueta (Aprendizaje Automático;
   James et al., 2021; Rousseeuw, 1987).
4. Directores: concentración de proyectos y valor, y diversidad (modalidades y tipos de entidad).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .estadistica import chi_cuadrado
from .m0_datos import DatosIntegrados
from .base import SMMLV  # noqa: F401  (se reexporta)
from .m4_indicadores import codificar_directores

INICIO = pd.Timestamp("2018-01-01")
# Salario mínimo mensual legal vigente por año (decretos del Ministerio del Trabajo; 2015: Decreto
# 2731 de 2014; 2026: Decreto 1469 de 2025 y Decreto 0159 de 2026, transitorio, mismo valor).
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
# ANOVA del valor por tipo de servicio (Diseño de Experimentos)
# ----------------------------------------------------------------------------

MIN_GRUPO_ANOVA = 30     # tipos de servicio con menos proyectos se excluyen del ANOVA (regla del analista)


def games_howell(y: pd.Series, g: pd.Series) -> pd.DataFrame:
    """Comparaciones múltiples de Games y Howell (1976): como Tukey, pero sin suponer varianzas
    iguales (error estándar y grados de libertad de Welch para cada par). p-valor con la
    distribución del rango estudentizado."""
    from scipy.stats import studentized_range
    grupos = {k: v.to_numpy(float) for k, v in y.groupby(g)}
    k = len(grupos)
    filas = []
    for a, b in itertools.combinations(grupos, 2):
        xa, xb = grupos[a], grupos[b]
        va, vb, na, nb = xa.var(ddof=1), xb.var(ddof=1), len(xa), len(xb)
        se = np.sqrt((va / na + vb / nb) / 2)
        gl = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        dif = xa.mean() - xb.mean()
        p = float(studentized_range.sf(abs(dif) / se, k, gl))
        filas.append({"grupo_1": a, "grupo_2": b, "diferencia_log": round(dif, 3),
                      "razon_de_medianas_geom": round(float(np.exp(dif)), 2), "p_ajustado": p,
                      "significativo_5pct": "Sí" if p < 0.05 else "No"})
    return pd.DataFrame(filas).sort_values("p_ajustado")


def paso_anova_valor(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """¿Difiere el valor de los proyectos entre tipos de servicio? Es un análisis observacional (los
    tipos de servicio no se asignan al azar), no un diseño de experimentos: describe diferencias, no
    efectos causales. ANOVA de una vía sobre el logaritmo
    del valor en SMMLV (el valor es muy asimétrico; en logaritmos la diferencia de medias es una razón
    de medias geométricas). Supuestos: normalidad de los residuos (D'Agostino y Pearson, 1973, porque con
    miles de datos Shapiro-Wilk no aplica) y varianzas iguales (Levene centrado en la mediana, de
    Brown y Forsythe). Si las varianzas difieren se usa el ANOVA de Welch y las comparaciones de
    Games-Howell; Kruskal-Wallis confirma sin suponer normalidad (Montgomery, 2017, caps. 3 y 4)."""
    x = h.dropna(subset=["valor_smmlv"]).copy()
    x = x[x["valor_smmlv"] > 0]
    n = x["servicio"].value_counts()
    x = x[x["servicio"].isin(n[n >= MIN_GRUPO_ANOVA].index)]
    x["log_valor"] = np.log(x["valor_smmlv"])
    grupos = [v.to_numpy(float) for _, v in x.groupby("servicio")["log_valor"]]
    k, N = len(grupos), len(x)
    F, pF = stats.f_oneway(*grupos)
    medias = x.groupby("servicio")["log_valor"].transform("mean")
    resid = x["log_valor"] - medias
    ss_t = ((x["log_valor"] - x["log_valor"].mean()) ** 2).sum()
    eta2 = 1 - (resid ** 2).sum() / ss_t
    norm = stats.normaltest(resid)
    lev = stats.levene(*grupos, center="median")
    # ANOVA de Welch (1951)
    nk = np.array([len(gk) for gk in grupos]); mk = np.array([gk.mean() for gk in grupos])
    wk = nk / np.array([gk.var(ddof=1) for gk in grupos]); mw = (wk * mk).sum() / wk.sum()
    tmp = ((1 - wk / wk.sum()) ** 2 / (nk - 1)).sum()
    Fw = ((wk * (mk - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * tmp)
    glw = (k ** 2 - 1) / (3 * tmp)
    pw = float(stats.f.sf(Fw, k - 1, glw))
    kw = stats.kruskal(*grupos)
    # Los proyectos de un mismo director no son independientes: prueba de Wald de igualdad de medias
    # con errores estándar robustos por conglomerado (director), sobre la misma regresión del ANOVA
    import statsmodels.formula.api as smf
    xd = x.dropna(subset=["director"])
    ols = smf.ols("log_valor ~ C(servicio)", data=xd).fit(cov_type="cluster", cov_kwds={"groups": xd["director"]})
    nombres = [c for c in ols.params.index if c.startswith("C(servicio)")]
    wald = ols.wald_test(" , ".join(f"{c} = 0" for c in nombres), use_f=True, scalar=True)
    pruebas = pd.DataFrame([
        {"prueba": f"Wald con errores robustos por director (F, {len(nombres)} gl; {xd['director'].nunique()} directores)",
         "estadistico": float(wald.statistic), "p_valor": float(wald.pvalue),
         "lectura": "medias distintas aun reconociendo la dependencia por director" if wald.pvalue < 0.05 else "sin diferencias al reconocer la dependencia"},
        {"prueba": f"ANOVA de una vía (F, gl = {k - 1} y {N - k})", "estadistico": F, "p_valor": pF,
         "lectura": f"eta cuadrado = {eta2:.3f}: el tipo de servicio explica el {eta2 * 100:.0f} % de la variación del log del valor"},
        {"prueba": "Normalidad de los residuos (D'Agostino-Pearson)", "estadistico": norm.statistic, "p_valor": norm.pvalue,
         "lectura": "se rechaza la normalidad" if norm.pvalue < 0.05 else "no se rechaza la normalidad"},
        {"prueba": "Varianzas iguales (Levene centrado en la mediana)", "estadistico": lev.statistic, "p_valor": lev.pvalue,
         "lectura": "las varianzas difieren: se usa Welch y Games-Howell" if lev.pvalue < 0.05 else "no se rechazan varianzas iguales"},
        {"prueba": f"ANOVA de Welch (gl = {k - 1} y {glw:.0f})", "estadistico": Fw, "p_valor": pw,
         "lectura": "medias distintas sin suponer varianzas iguales" if pw < 0.05 else "sin diferencias"},
        {"prueba": "Kruskal-Wallis (sin suponer normalidad)", "estadistico": kw.statistic, "p_valor": kw.pvalue,
         "lectura": "distribuciones distintas" if kw.pvalue < 0.05 else "sin diferencias"},
    ])
    pruebas = pd.concat([pruebas.iloc[1:], pruebas.iloc[:1]], ignore_index=True)
    pruebas.attrs.update(eta2=eta2, homocedastico=lev.pvalue >= 0.05, n=N, k=k)
    if lev.pvalue >= 0.05:
        from statsmodels.stats.multicomp import pairwise_tukeyhsd
        tk = pairwise_tukeyhsd(x["log_valor"], x["servicio"])
        comp = pd.DataFrame(tk.summary().data[1:], columns=tk.summary().data[0])
    else:
        comp = games_howell(x["log_valor"], x["servicio"])
    return pruebas, comp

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
            # Merger Guidelines 2023 (DOJ y FTC, guía 1): HHI > 1.800 es "altamente concentrado". Solo
            # se usa ese umbral (el único verificado en el texto final). Es una convención de mercados que
            # aquí sirve de referencia de escala para la dependencia de clientes, no de prueba estadística.
            "lectura_HHI": "altamente concentrado" if hhi > 1800 else "por debajo del umbral de concentración alta",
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


def grupos_facultades(t: pd.DataFrame, k_max: int = 6, semilla: int = 2026) -> pd.DataFrame:
    """Agrupa las facultades por su perfil de contratos (proporción en cada segmento UNSPSC) con
    k-medias (Aprendizaje Automático; James et al., 2021, sec. 12.4). Los perfiles se escalan con la
    métrica chi-cuadrado (cada segmento dividido por la raíz de su peso), la misma geometría del
    análisis de correspondencias, para que los segmentos grandes no dominen. El número de grupos se
    elige por el coeficiente de silueta promedio (Rousseeuw, 1987), entre 2 y k_max."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    perfiles = t.div(t.sum(axis=1), axis=0)
    masa = t.sum(axis=0) / t.values.sum()
    X = (perfiles / np.sqrt(masa)).to_numpy()
    mejor = None
    for k in range(2, min(k_max, len(t) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=semilla).fit(X)
        sil = silhouette_score(X, km.labels_)
        if mejor is None or sil > mejor[1]:
            mejor = (k, sil, km.labels_)
    if mejor is None:
        return None
    k, sil, etiquetas = mejor
    out = pd.DataFrame({"unidad": t.index, "grupo": etiquetas + 1})
    # Rasgo de cada grupo: los segmentos con mayor perfil medio frente al promedio general
    rasgos = {}
    for g_, filas in out.groupby("grupo"):
        conjunto = t.loc[filas["unidad"]].sum()
        indice = (conjunto / conjunto.sum()) / masa
        rasgos[g_] = ", ".join(s for s in indice.drop("Otros segmentos", errors="ignore").nlargest(2).index)
    out["segmentos_caracteristicos_del_grupo"] = out["grupo"].map(rasgos)
    out["contratos"] = out["unidad"].map(t.sum(axis=1)).astype(int)
    out = out.sort_values(["grupo", "contratos"], ascending=[True, False]).reset_index(drop=True)
    out.attrs.update(k=k, silueta=sil)
    return out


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
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})   # 300 ppp: calidad de impresión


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
    anova, comp = paso_anova_valor(h)
    grupos = grupos_facultades(t) if ca is not None and len(t) >= 5 else None

    carpeta.mkdir(parents=True, exist_ok=True)
    figuras = []
    for fig, nombre in ((fig_portafolio(port), "1_portafolio.png"), (fig_lorenz(ent, dire, conc), "2_lorenz.png")):
        figuras.append(carpeta / nombre); fig.savefig(figuras[-1]); plt.close(fig)
    if ca is not None:
        fig = fig_correspondencias(ca)
        figuras.append(carpeta / "3_correspondencias.png"); fig.savefig(figuras[-1]); plt.close(fig)

    tablas = {"portafolio": port, "anova_valor": (anova, comp, pd.DataFrame([anova.attrs])), "clientes": cli, "concentracion": conc,
              "entidades_principales": top_ent}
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
        if grupos is not None:
            tablas["grupos_facultades"] = (grupos, pd.DataFrame([grupos.attrs]))
    tablas["directores_principales"] = top_dir
    lectura = _lectura(d, h, r, port, cli, conc, top_ent, info_ent, info_dir, t, prueba, espec, ca, minimo)
    lectura = _insertar_antes(lectura, "4. CLIENTES", _lectura_anova(anova, comp))
    if grupos is not None:
        lectura = _insertar_antes(lectura, "7. CÓMO USARLO", _lectura_grupos(grupos))
    return Resultado(tablas, figuras, lectura)


def _insertar_antes(texto: str, marca: str, nuevo: str) -> str:
    i = texto.find(marca)
    return texto[:i] + nuevo + "\n" + texto[i:] if i >= 0 else texto + "\n" + nuevo


def _p(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"= {p:.4f}"


def _lectura_anova(anova: pd.DataFrame, comp: pd.DataFrame) -> str:
    a = anova.set_index("prueba")
    eta2 = anova.attrs["eta2"]
    homo = anova.attrs["homocedastico"]
    sig = comp[comp.iloc[:, -1].astype(str).isin(["Sí", "True"])] if len(comp) else comp
    metodo = "Tukey" if homo else "Games-Howell"
    filas = "\n".join(f"  - {r}" for r in anova.apply(lambda f: f"{f['prueba']}: estadístico = {f['estadistico']:.2f}, "
                                                        f"p {_p(f['p_valor'])} ({f['lectura']}).", axis=1))
    return f"""3b. ¿DIFIERE EL VALOR ENTRE TIPOS DE SERVICIO? (hoja anova_valor)
- Pregunta: ¿el valor típico de un proyecto (log del valor en SMMLV) cambia con el tipo de servicio?
  Método del curso de Diseño de Experimentos: ANOVA de una vía con validación de supuestos y
  comparaciones múltiples. Se usa el logaritmo porque el valor es muy asimétrico; así la diferencia de
  medias se lee como una razón de medianas geométricas. {anova.attrs['n']} proyectos en {anova.attrs['k']} tipos con al
  menos {MIN_GRUPO_ANOVA} proyectos.
{filas}
- Decisión: {'se cumplen los supuestos y vale el ANOVA clásico' if homo else 'las varianzas difieren entre tipos, así que se usa el ANOVA de Welch y Kruskal-Wallis lo confirma'};
  con miles de proyectos, el rechazo de la normalidad de los residuos afecta poco a la prueba F
  (teorema central del límite), pero por eso se reporta también Kruskal-Wallis.
- Comparaciones múltiples ({metodo}): {len(sig)} de {len(comp)} pares de tipos difieren al 5 %.
- Lectura: el tipo de servicio explica el {eta2 * 100:.0f} % de la variación del valor (eta cuadrado); el resto
  depende de cada proyecto.
"""


def _lectura_grupos(g: pd.DataFrame) -> str:
    solos = g.groupby("grupo")["unidad"].agg(list)
    solos = [v[0] for v in solos if len(v) == 1]
    nota = (f"- Un grupo de una sola unidad ({'; '.join(solos)}) señala un perfil atípico: la separación que\n"
            "  mide la silueta es sobre todo la de esa unidad frente a las demás; entre el resto no hay una\n"
            "  estructura de grupos clara.\n") if solos else ""
    lineas = "\n".join(f"  - Grupo {k}: {', '.join(v['unidad'].head(6))}{' y otras' if len(v) > 6 else ''}. "
                        f"Segmentos característicos: {v['segmentos_caracteristicos_del_grupo'].iloc[0]}."
                        for k, v in g.groupby("grupo"))
    return f"""6b. GRUPOS DE FACULTADES POR SU PERFIL DE CONTRATOS (hoja grupos_facultades)
- Método del curso de Aprendizaje Automático: k-medias sobre el perfil de cada facultad (proporción de
  sus contratos en cada segmento UNSPSC), con la métrica chi-cuadrado del análisis de correspondencias.
  El número de grupos se eligió por el coeficiente de silueta: k = {g.attrs['k']} (silueta = {g.attrs['silueta']:.2f}; más de 0,5 indica grupos bien separados,
  de 0,25 a 0,5 una estructura débil y menos de 0,25 ninguna estructura clara; Kaufman y Rousseeuw, 1990).
{lineas}
{nota}- Uso: facultades del mismo grupo venden servicios parecidos y pueden presentarse juntas a una licitación.
"""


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
  más de 1.800 es un mercado altamente concentrado (Merger Guidelines de 2023, guía 1). Las guías se
  usan como referencia de escala: no fueron hechas para este contexto.
- Entidades: Gini = {ce['gini']:.2f} ({ce['gini_IC95']}); HHI = {ce['HHI']:.0f} ({ce['lectura_HHI']}).
  {ce['cuantos_suman_80%']} entidades ({ce['%_que_suman_80%']:.0f} %) suman el 80 % del valor; las 10 mayores, el {ce['participacion_top10_%']:.0f} %.
  {'Lectura: hay muchas entidades pero pocas concentran el valor; ninguna domina el mercado.' if ce['HHI'] <= 1800 else 'Lectura: el valor depende de muy pocas entidades: riesgo de dependencia de clientes.'}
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
