"""M4. Portafolio, concentración y puente: qué se contrata, a qué valor y cuánto se concentra.

Fuentes: Hermes, proyectos establecidos que iniciaron desde 2018. El valor es el de Hermes (Quipu
lo sobreestima) y se expresa en salarios mínimos (SMMLV) del año de inicio, para comparar años
distintos sin el efecto de la inflación.

Métodos
1. Portafolio: proyectos y valor por tipo de servicio (submodalidad agrupada).
2. ANOVA de una vía del log del valor por tipo de servicio (Montgomery, 2017), con validación de
   supuestos (normalidad de residuos con D'Agostino-Pearson, Levene/Brown-Forsythe), ANOVA de
   Welch, comparaciones de Games-Howell, eta cuadrado, Kruskal-Wallis como contraste no
   paramétrico y prueba de Wald con errores robustos por director (independencia).
3. Concentración: curva de Lorenz y coeficiente de Gini (IC por bootstrap) del valor entre
   entidades y entre directores, y cuántos actores suman el 80 %.
4. Puente con la Parte I: con la población de M1, el valor en SMMLV de los proyectos con plazo
   vencido y sin liquidar, y qué parte está en el 10 % de entidades y de directores de mayor
   valor, comparada con su parte del valor total. Tabla descriptiva, sin modelos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .m0_datos import DatosIntegrados
from .base import SMMLV  # noqa: F401  (se reexporta)
from .m2_actores import codificar_directores

INICIO = pd.Timestamp("2018-01-01")
# Salario mínimo mensual legal vigente por año (decretos del Ministerio del Trabajo; 2015: Decreto
# 2731 de 2014; 2026: Decreto 1469 de 2025 y Decreto 0159 de 2026, transitorio, mismo valor).
SEMILLA = 2026

GRUPOS_SERVICIO = [  # (palabra clave en submodalidad, grupo)
    ("Consultor", "Consultorías y asesorías"), ("Concepto", "Consultorías y asesorías"),
    ("Interventor", "Interventorías"), ("Laboratorio", "Laboratorio y otros servicios"),
    ("Otros Servicios", "Laboratorio y otros servicios"), ("Diplomado", "Diplomados"),
    ("Curso", "Cursos"), ("Evento", "Eventos académicos"), ("Congreso", "Eventos académicos"),
    ("Conferencia", "Eventos académicos"), ("Seminario", "Eventos académicos"), ("Taller", "Eventos académicos"),
    ("Coloquio", "Eventos académicos"), ("Solidaria", "Extensión solidaria"),
]

DESCRIPCIONES = {
    "portafolio": "Proyectos establecidos desde 2018 por tipo de servicio: cantidad, valor total y mediano (SMMLV).",
    "anova_valor": "ANOVA del log del valor por tipo de servicio: pruebas, supuestos y comparaciones de Games-Howell.",
    "concentracion": "Concentración del valor entre entidades y directores: Gini (IC 95 %) y cuántos suman el 80 %.",
    "puente": ("Puente con la Parte I: valor pendiente de liquidar (plazo vencido, población de M1) en el 10 % de "
               "entidades y de directores de mayor valor, frente a su parte del valor total."),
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


def paso_bases(d: DatosIntegrados) -> pd.DataFrame:
    """Proyectos Hermes establecidos desde 2018 con valor en SMMLV, servicio, director y entidad."""
    h = d.proyectos[d.proyectos["establecido"].fillna(False) & (d.proyectos["fecha_inicio"] >= INICIO)].copy()
    anio = h["fecha_inicio"].dt.year
    v = h["valor_proyecto"].where(h["valor_proyecto"] > 1)
    h["valor_smmlv"] = v / anio.map(SMMLV)
    h["servicio"] = grupo_servicio(h["submodalidad"], h["modalidad"])
    h["tipo_entidad"] = tipo_entidad(h["orden_entidad"], h["tipologia_ecp"])
    llave = codificar_directores(d)
    h["director"] = h["documento_director"].map(llave.set_index("documento_director")["codigo"])
    h["entidad"] = h["entidad_documento"].map(d.entidades["nombre"])
    return h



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
    """Gini con IC 95 % por bootstrap (percentiles) y cuántos suman el 80 %."""
    x = valores[valores > 0].to_numpy(float)
    rng = np.random.default_rng(SEMILLA)
    boot = [gini(rng.choice(x, len(x), replace=True)) for _ in range(b)]
    cuota = np.sort(x)[::-1] / x.sum()
    n80 = int(np.searchsorted(np.cumsum(cuota), 0.8) + 1)
    return {"conjunto": nombre, "cantidad": len(x), "gini": round(gini(x), 3),
            "gini_IC95": f"{np.percentile(boot, 2.5):.3f} a {np.percentile(boot, 97.5):.3f}",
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


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def _estilo():
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})   # 300 ppp: calidad de impresión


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


def paso_puente(d: DatosIntegrados, h: pd.DataFrame) -> pd.DataFrame:
    """Puente con la Parte I: ¿el valor pendiente de liquidar se concentra en los mismos actores de
    los que depende la actividad? Con la población de M1, valor en SMMLV de los proyectos con plazo
    vencido y sin liquidar al corte; se compara la parte del 10 % de entidades (y de directores) de
    mayor valor total con su parte de ese valor pendiente. Tabla descriptiva, sin modelos."""
    from .m1_tiempo import construir_poblacion
    pob, _ = construir_poblacion(d)
    pob = pob.copy()
    llave = codificar_directores(d)
    pob["director"] = pob["documento_director"].map(llave.set_index("documento_director")["codigo"])
    pob["entidad"] = pob["entidad_documento"].map(d.entidades["nombre"])
    vencido = pob["plazo_dias"].notna() & (
        pob["fecha_fin_ejecucion"] + pd.to_timedelta(pob["plazo_dias"], "D") <= d.fecha_corte)
    pob["pendiente"] = vencido & (pob["evento"] == 0)
    filas = []
    for col, nombre in (("entidad", "Entidades contratantes"), ("director", "Directores")):
        b = pob.dropna(subset=[col, "valor_smmlv"])
        tot = b.groupby(col)["valor_smmlv"].sum().sort_values(ascending=False)
        k = max(int(np.ceil(len(tot) * 0.10)), 1)
        top = set(tot.index[:k])
        pen = b[b["pendiente"]]
        pen_total = pen["valor_smmlv"].sum()
        pen_top = pen.loc[pen[col].isin(top), "valor_smmlv"].sum()
        filas.append({
            "nivel": nombre, "actores": len(tot), "top_10%_actores": k,
            "valor_total_smmlv": round(tot.sum(), 0),
            "%_del_valor_total_en_top10": round(tot.iloc[:k].sum() / tot.sum() * 100, 1),
            "proyectos_pendientes": int(pen[col].notna().sum()),
            "valor_pendiente_smmlv": round(pen_total, 0),
            "%_del_valor_pendiente_en_top10": round(pen_top / pen_total * 100, 1) if pen_total > 0 else np.nan,
        })
    t = pd.DataFrame(filas)
    t.attrs["pendientes_total"] = int(pob["pendiente"].sum())
    t.attrs["valor_pendiente_total"] = float(pob.loc[pob["pendiente"], "valor_smmlv"].sum())
    return t


def ejecutar(d: DatosIntegrados, carpeta: Path) -> Resultado:
    h = paso_bases(d)
    port = paso_portafolio(h)
    conc, ent, dire = paso_concentracion(h)
    anova, comp = paso_anova_valor(h)
    puente = paso_puente(d, h)

    carpeta.mkdir(parents=True, exist_ok=True)
    fig = fig_lorenz(ent, dire, conc)
    figuras = [carpeta / "1_lorenz.png"]
    fig.savefig(figuras[-1]); plt.close(fig)

    tablas = {"portafolio": port, "anova_valor": (anova, comp, pd.DataFrame([anova.attrs])),
              "concentracion": conc, "puente": puente}
    lectura = _lectura(d, h, port, conc, anova, comp, puente)
    return Resultado(tablas, figuras, lectura)


def _p(p: float) -> str:
    return "< 0,001" if p < 0.001 else f"{p:.3f}"


def _lectura(d, h, port, conc, anova, comp, puente) -> str:
    pr = anova.set_index("prueba")
    welch = pr[pr.index.str.startswith("ANOVA de Welch")].iloc[0]
    kw = pr.loc["Kruskal-Wallis (sin suponer normalidad)"]
    sig = comp[comp["significativo_5pct"] == "Sí"] if "significativo_5pct" in comp else comp
    ce, cd = conc.iloc[0], conc.iloc[1]
    pe, pdir = puente.iloc[0], puente.iloc[1]
    return f"""M4 PORTAFOLIO, CONCENTRACIÓN Y PUENTE - LECTURA DE RESULTADOS
Corte de datos: {d.fecha_corte.date()}.

1. PORTAFOLIO (hoja portafolio)
- {len(h)} proyectos establecidos iniciados desde 2018. El tipo de servicio de mayor valor es
  {port.iloc[0]['servicio']} ({port.iloc[0]['%_valor']:.0f} % del valor con {port.iloc[0]['%_proyectos']:.0f} % de los proyectos).

2. ANOVA DEL VALOR (hoja anova_valor)
- Welch: F = {welch['estadistico']:.1f}, p = {_p(welch['p_valor'])}; eta cuadrado = {anova.attrs['eta2']:.3f}.
- Kruskal-Wallis confirma: p = {_p(kw['p_valor'])}. Games-Howell: {len(sig)} pares con diferencia significativa.

3. CONCENTRACIÓN (hoja concentracion; figura 1)
- Gini del valor entre entidades: {ce['gini']:.2f} (IC 95 %: {ce['gini_IC95']}); entre directores: {cd['gini']:.2f} ({cd['gini_IC95']}).
- El 80 % del valor lo suman {ce['cuantos_suman_80%']} entidades ({ce['%_que_suman_80%']:.0f} %) y {cd['cuantos_suman_80%']} directores ({cd['%_que_suman_80%']:.0f} %).

4. PUENTE CON LA PARTE I (hoja puente)
- Proyectos con plazo vencido y sin liquidar: {puente.attrs['pendientes_total']}, por {puente.attrs['valor_pendiente_total']:,.0f} SMMLV.
- El 10 % de entidades de mayor valor ({pe['top_10%_actores']}) tiene el {pe['%_del_valor_total_en_top10']:.0f} % del valor total y el
  {pe['%_del_valor_pendiente_en_top10']:.0f} % del pendiente; el 10 % de directores ({pdir['top_10%_actores']}), el {pdir['%_del_valor_total_en_top10']:.0f} % y el {pdir['%_del_valor_pendiente_en_top10']:.0f} %.
"""
