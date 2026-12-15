"""M1. Tiempo hasta la liquidación: análisis de supervivencia desde el fin de la ejecución.

Diseño
- Población: proyectos Hermes que terminaron ejecución entre 2018-01-01 y la fecha de corte
  (establecidos: ejecución, liquidación o liquidado; sin formulación ni no vigentes). Desde 2018 para evitar el truncamiento por la izquierda: los
  proyectos que terminaron antes solo están en Hermes si seguían abiertos cuando se implantó.
- Tiempo: días entre FECHA FIN EJECUCIÓN y FECHA FIN PROCESO LIQUIDACIÓN.
- Evento: proyecto liquidado. Censura: no liquidado al corte (se sabe que lleva al menos t días).
- Plazo registrado: FECHA LIQUIDACION QUIPU - FECHA FIN EJECUCION (columnas de Hermes): 60 días sin
  contrato (abiertos al público) o 6 meses con entidad contratante; 180 días si falta.

Métodos
- Kaplan-Meier: curva de liquidación acumulada (1 - S(t)), mediana con IC 95 %.
- Prueba log-rank: igualdad de curvas entre grupos.
- Cumplimiento del plazo: proporción liquidada a tiempo entre proyectos cuyo plazo ya venció
  (no hay censura en esa proporción), con IC de Wilson.
- Modelo multivariable: el modelo de Cox se ajusta solo para verificar el supuesto de riesgos
  proporcionales (residuos de Schoenfeld, prueba de Grambsch-Therneau). Como no se cumple, se usa
  un modelo de tiempo de falla acelerado (AFT), que no lo requiere; la distribución (Weibull,
  log-normal o log-logística) se elige por AIC. Sus coeficientes se leen como razones de tiempo:
  TR = 1,5 significa que el grupo tarda 1,5 veces lo que tarda la referencia. Los IC robustos por
  director salen de un bootstrap por conglomerados.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lifelines import (CoxPHFitter, KaplanMeierFitter, LogLogisticAFTFitter,  # noqa: E402
                       LogNormalAFTFitter, WeibullAFTFitter)
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test  # noqa: E402
from lifelines.utils import median_survival_times  # noqa: E402

from .estadistica import wilson
from .m0_datos import DatosIntegrados
from .base import DIAS_MES, plazo_dias
from .base import SMMLV

INICIO_COHORTE = pd.Timestamp("2018-01-01")
MIN_GRUPO = 100          # grupos más pequeños se agrupan en "Otras"
ANIO_REFERENCIA = 2022   # centro de la variable año de fin

DESCRIPCIONES = {
    "poblacion": "Cómo se construyó la población: incluidos, eventos, censurados y exclusiones.",
    "curvas": "Por grupo: proyectos, liquidados, mediana de días hasta la liquidación (IC 95 %) y proporción liquidada a 6, 12 y 24 meses.",
    "plazo": "Por grupo: proporción liquidada dentro del plazo registrado entre proyectos cuyo plazo ya venció (IC 95 %).",
    "logrank": "Pruebas log-rank: ¿las curvas de liquidación son iguales entre grupos?",
    "supuestos": ("Prueba de riesgos proporcionales del modelo de Cox (residuos de Schoenfeld), comparación de "
                  "distribuciones AFT por AIC y pendiente de los residuos de Cox-Snell (1 = buen ajuste)."),
    "modelo": "Modelo multivariable: razones de tiempo (TR > 1 = tarda más que la referencia), IC 95 % y p-valor.",
}


@dataclass
class Resultado:
    tablas: dict[str, pd.DataFrame]
    figuras: list[Path] = field(default_factory=list)
    lectura: str = ""


# ----------------------------------------------------------------------------
# Población y variables
# ----------------------------------------------------------------------------

def _agrupar(s: pd.Series, minimo: int, otros: str) -> pd.Series:
    cuenta = s.value_counts()
    return s.where(s.isin(cuenta[cuenta >= minimo].index), otros)


def construir_poblacion(d: DatosIntegrados) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = d.proyectos[d.proyectos["codigo_hermes"].notna()].copy()
    corte = d.fecha_corte
    pasos = [("Proyectos en Hermes", len(h))]
    h = h[h["establecido"]]  # ejecución, liquidación o liquidado (sin formulación ni no vigentes)
    pasos.append(("Establecidos (ejecución, liquidación o liquidado)", len(h)))
    h = h[h["fecha_fin_ejecucion"].notna() & (h["fecha_fin_ejecucion"] < corte)]
    pasos.append(("Con fin de ejecución anterior al corte", len(h)))
    h = h[h["fecha_fin_ejecucion"] >= INICIO_COHORTE]
    pasos.append((f"Fin de ejecución desde {INICIO_COHORTE.date()}", len(h)))
    fin = h["fecha_fin_ejecucion"]
    # Liquidado sin FECHA FIN PROCESO LIQUIDACION: se usa FECHA RESOLUCION LIQUIDACION; si tampoco
    # hay, se excluye (el evento ocurrió pero no se sabe cuándo; tratarlo como censurado lo sesgaría)
    liq = h["subestado"] == "Liquidado"
    h["fecha_liquidacion"] = h["fecha_liquidacion"].where(~liq | h["fecha_liquidacion"].notna(),
                                                          h["fecha_resolucion_liquidacion"])
    sin_fecha = liq & h["fecha_liquidacion"].isna()
    h = h[~sin_fecha]
    pasos.append(("Liquidados con fecha de liquidación conocida", len(h)))
    fin = h["fecha_fin_ejecucion"]
    h["evento"] = ((h["subestado"] == "Liquidado") & h["fecha_liquidacion"].notna()).astype(int)
    h["dias"] = np.where(h["evento"] == 1, (h["fecha_liquidacion"] - fin).dt.days, (corte - fin).dt.days)
    inconsistentes = (h["dias"] < 0).sum()
    excluidos = h[h["dias"] < 0][["sede", "modalidad", "fecha_fin_ejecucion", "fecha_liquidacion"]].copy()
    h = h[h["dias"] >= 0]
    pasos.append(("Sin fechas inconsistentes (liquidación antes del fin)", len(h)))
    h["plazo_dias"] = plazo_dias(h)

    # Covariables, todas categóricas para no perder casos por datos faltantes
    mod = h["modalidad"].fillna("Otra")
    h["modalidad_g"] = np.select([mod.str.startswith("Educación Continua"), mod.str.startswith("Servicios Académicos")],
                                 ["Educación continua", "Servicios académicos"], "Otras modalidades")
    h["unidad"] = _agrupar(h["sede"], MIN_GRUPO, "Otras sedes")
    # Valor en salarios mínimos del año de inicio, para comparar proyectos de años distintos
    h["valor_smmlv"] = h["valor_proyecto"].where(h["valor_proyecto"] > 1) / h["fecha_inicio"].dt.year.map(SMMLV)
    v = h["valor_smmlv"]
    cortes_v = v.quantile([0.25, 0.5, 0.75]).values
    h["valor_g"] = pd.cut(v, [-np.inf, *cortes_v, np.inf],
                          labels=["Q1 (menor valor)", "Q2", "Q3", "Q4 (mayor valor)"]).astype(object).fillna("Sin dato")
    meses = (fin - h["fecha_inicio"]).dt.days / DIAS_MES
    meses = meses.where(meses >= 0)          # fin anterior al inicio: error de registro -> "Sin dato"
    h["duracion_g"] = pd.cut(meses, [-np.inf, 3, 6, 12, np.inf],
                             labels=["Hasta 3 meses", "3 a 6 meses", "6 a 12 meses", "Más de 12 meses"]).astype(object).fillna("Sin dato")
    org = h["origen_propuesta"].fillna("Sin dato")
    h["origen_g"] = _agrupar(org, MIN_GRUPO, "Otros orígenes")
    h["anio_fin"] = fin.dt.year - ANIO_REFERENCIA
    h["anio_g"] = fin.dt.year.astype(int).astype(str)
    h["plazo_g"] = np.where(h["plazo_dias"] <= 90, "60 días (sin entidad contratante)", "6 meses (con entidad)")
    pob = pd.DataFrame(pasos, columns=["paso", "proyectos"])
    pob.loc[len(pob)] = ["Liquidados (evento)", int(h["evento"].sum())]
    pob.loc[len(pob)] = ["No liquidados al corte (censurados)", int((h["evento"] == 0).sum())]
    pob.loc[len(pob)] = ["Excluidos por fechas inconsistentes", int(inconsistentes)]
    pob.attrs["excluidos"] = excluidos
    pob.attrs["cortes_valor_smmlv"] = cortes_v
    return h, pob


# ----------------------------------------------------------------------------
# Kaplan-Meier, plazo y log-rank
# ----------------------------------------------------------------------------

def resumen_km(df: pd.DataFrame, grupo: str | None) -> pd.DataFrame:
    filas = []
    grupos = [("Total", df)] if grupo is None else sorted(df.groupby(grupo), key=lambda x: -len(x[1]))
    for nombre, g in grupos:
        km = KaplanMeierFitter().fit(g["dias"], g["evento"])
        med = km.median_survival_time_
        ic = median_survival_times(km.confidence_interval_)
        li, ls = ic.iloc[0, 0], ic.iloc[0, 1]
        fila = {"grupo": nombre, "proyectos": len(g), "liquidados": int(g["evento"].sum()),
                "mediana_dias": med, "mediana_ic95": f"{li:.0f} a {ls:.0f}" if np.isfinite(ls) else f"{li:.0f} a no alcanzado"}
        for m in (6, 12, 24):
            fila[f"liquidado_{m}m_%"] = round((1 - float(km.survival_function_at_times(m * DIAS_MES).iloc[0])) * 100, 1)
        filas.append(fila)
    return pd.DataFrame(filas)


def cumplimiento_plazo(df: pd.DataFrame, corte, grupo: str | None) -> pd.DataFrame:
    v = df[df["plazo_dias"].notna() & (df["fecha_fin_ejecucion"] + pd.to_timedelta(df["plazo_dias"], "D") <= corte)].copy()
    v["a_tiempo"] = (v["evento"] == 1) & (v["dias"] <= v["plazo_dias"])
    filas = []
    grupos = [("Total", v)] if grupo is None else sorted(v.groupby(grupo), key=lambda x: -len(x[1]))
    for nombre, g in grupos:
        p, li, ls = wilson(int(g["a_tiempo"].sum()), len(g))
        filas.append({"grupo": nombre, "proyectos_con_plazo_vencido": len(g),
                      "liquidados_a_tiempo": int(g["a_tiempo"].sum()),
                      "a_tiempo_IC95": f"{p * 100:.1f} % ({li * 100:.1f} a {ls * 100:.1f})"})
    return pd.DataFrame(filas)


def logrank(df: pd.DataFrame, variables: dict[str, str]) -> pd.DataFrame:
    filas = []
    for col, nombre in variables.items():
        if df[col].nunique() < 2:
            continue
        r = multivariate_logrank_test(df["dias"], df[col], df["evento"])
        filas.append({"variable": nombre, "grupos": df[col].nunique(), "chi2": r.test_statistic,
                      "gl": df[col].nunique() - 1, "p_valor": r.p_value,
                      "conclusion_5pct": "Las curvas difieren" if r.p_value < 0.05 else "No hay evidencia de diferencia"})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# Cox
# ----------------------------------------------------------------------------

REFERENCIAS = {"modalidad_g": "Educación continua", "unidad": None, "valor_g": "Q1 (menor valor)",
               "duracion_g": "Hasta 3 meses", "origen_g": None, "plazo_g": "6 meses (con entidad)",
               "anio_g": "2018"}
NOMBRES = {"modalidad_g": "Modalidad", "unidad": "Sede o facultad", "valor_g": "Valor del proyecto",
           "duracion_g": "Duración de la ejecución", "origen_g": "Origen de la propuesta",
           "anio_fin": "Año de fin (por cada año más reciente)",
           "plazo_g": "Plazo registrado", "anio_g": "Año de fin de la ejecución"}


def _diseno(df: pd.DataFrame, variables: list[str]) -> tuple[pd.DataFrame, dict]:
    X = df[["dias", "evento"]].copy()
    mapa = {}
    for v in variables:
        if v == "anio_fin":
            X[v] = df[v]
            mapa[v] = (NOMBRES[v], "")
            continue
        niveles = df[v].value_counts().index.tolist()
        ref = REFERENCIAS.get(v) if REFERENCIAS.get(v) in niveles else niveles[0]
        for n in niveles:
            if n == ref or n == "Sin dato" and (df[v] == "Sin dato").sum() < 30:
                continue
            col = f"{v}={n}"
            X[col] = (df[v] == n).astype(float)
            mapa[col] = (NOMBRES[v], f"{n} (vs {ref})")
    X = X.loc[:, X.std() > 0]
    return X, mapa


def ajustar_cox(df: pd.DataFrame, variables: list[str]):
    X, mapa = _diseno(df, variables)
    cph = CoxPHFitter(penalizer=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph.fit(X, duration_col="dias", event_col="evento")
        ph = proportional_hazard_test(cph, X, time_transform="rank")
    # Supuesto por variable original: mínimo p-valor entre sus columnas
    p_ph = ph.summary["p"]
    supuestos = []
    for v in variables:
        cols = [c for c in p_ph.index if c == v or c.startswith(v + "=")]
        if cols:
            supuestos.append({"variable": NOMBRES[v], "clave": v, "p_valor_min": float(p_ph[cols].min())})
    sup = pd.DataFrame(supuestos)
    sup["cumple_5pct"] = np.where(sup["p_valor_min"] > 0.05, "Sí", "No")
    return cph, X, mapa, sup


def cox_snell(modelo, datos: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Residuos de Cox-Snell r_i = H(t_i | x_i) = -log S(t_i | x_i) (Collett, 2015, sec. 7.2;
    Klein y Moeschberger, 2003, sec. 11.2). Si el modelo (distribución y efectos) es correcto, los r_i
    son una muestra censurada de una exponencial de media 1: su riesgo acumulado de Nelson-Aalen
    sigue la recta de pendiente 1. Devuelve (r, evento)."""
    t = datos["dias"].to_numpy(float)
    grilla = np.unique(np.quantile(t, np.linspace(0, 1, 400)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = np.asarray(modelo.predict_cumulative_hazard(datos.drop(columns=["dias", "evento"]), times=grilla)).T
    r = np.array([np.interp(t[i], grilla, H[i]) for i in range(len(t))])
    return r, datos["evento"].to_numpy(int)


def pendiente_cox_snell(r: np.ndarray, e: np.ndarray) -> float:
    """Pendiente (por el origen) del riesgo acumulado de Nelson-Aalen de los residuos frente a r,
    hasta el percentil 95 de r: 1 = ajuste perfecto; > 1 el modelo subestima el riesgo; < 1 lo sobreestima."""
    from lifelines import NelsonAalenFitter
    na = NelsonAalenFitter().fit(r, e)
    x = na.cumulative_hazard_.index.to_numpy()
    y = na.cumulative_hazard_.iloc[:, 0].to_numpy()
    m = (x > 0) & (x <= np.quantile(r, 0.95))
    return float((x[m] @ y[m]) / (x[m] @ x[m]))


def ajustar_aft(X: pd.DataFrame, mapa: dict):
    """Ajusta AFT Weibull, log-normal y log-logístico; elige el de menor AIC.
    Devuelve la tabla de razones de tiempo, el nombre, la comparación de AIC y la concordancia."""
    datos = X.copy()
    datos["dias"] = datos["dias"] + 1  # el AFT requiere tiempos positivos (liquidación el mismo día = 1)
    candidatos = {"Weibull": (WeibullAFTFitter, "lambda_"), "Log-normal": (LogNormalAFTFitter, "mu_"),
                  "Log-logística": (LogLogisticAFTFitter, "alpha_")}
    ajustes = {}
    for nombre, (clase, loc) in candidatos.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ajustes[nombre] = (clase().fit(datos, duration_col="dias", event_col="evento"), loc)
        except Exception:
            continue
    residuos = {n: cox_snell(m, datos) for n, (m, _) in ajustes.items()}
    aics = pd.DataFrame([{"variable": f"AFT {n}", "prueba": "AIC (menor es mejor)", "p_valor_min": np.nan,
                          "cumple_5pct": "", "AIC": m.AIC_,
                          "pendiente_cox_snell": round(pendiente_cox_snell(*residuos[n]), 3)}
                         for n, (m, _) in ajustes.items()]).sort_values("AIC")
    mejor = aics.iloc[0]["variable"].replace("AFT ", "")
    aics["cumple_5pct"] = np.where(aics["variable"] == f"AFT {mejor}", "Elegido", "")
    m, loc = ajustes[mejor]
    s = m.summary.loc[loc]
    s = s[s.index != "Intercept"]
    t = pd.DataFrame({"variable": [mapa[c][0] for c in s.index], "categoria": [mapa[c][1] for c in s.index],
                      "razon_de_tiempo": s["exp(coef)"].values, "ic95_inf": s["exp(coef) lower 95%"].values,
                      "ic95_sup": s["exp(coef) upper 95%"].values, "p_valor": s["p"].values})
    t["lectura"] = np.where(t["p_valor"] >= 0.05, "Sin diferencia significativa",
                            np.where(t["razon_de_tiempo"] > 1, "Tarda más", "Tarda menos"))
    orden = {n: i for i, n in enumerate(NOMBRES.values())}
    t = t.sort_values(["variable", "categoria"], key=lambda c: c.map(orden) if c.name == "variable" else c)
    t.attrs["cox_snell"] = residuos
    return t.reset_index(drop=True), f"AFT {mejor}", aics, m.concordance_index_


# ----------------------------------------------------------------------------
# Calidad del evento, exclusiones, RMST, robustez y sensibilidad
# ----------------------------------------------------------------------------

FECHA_QUIPU = pd.Timestamp("2026-11-03")   # exportación de Quipu: nombre 20260311 = año-día-mes;
                                           # coincide con la fecha máxima de creación en el archivo


def paso_evento(df: pd.DataFrame) -> pd.DataFrame:
    """Concordancia del evento con Quipu, por sede. El evento del análisis es el de Hermes (base
    principal); Quipu solo sirve para dimensionar la discrepancia. Quipu se exportó el 3-nov-2026,
    un día antes del corte, así que la discrepancia no se explica por desfase entre descargas."""
    filas = []
    for sede, g in [("Total", df), *sorted(df.groupby("sede"), key=lambda x: -len(x[1]))]:
        cen, liq = g[g["evento"] == 0], g[g["evento"] == 1]
        b = liq[liq["q_estado"] == "ACTIVO"]
        filas.append({"sede": sede, "censurados": len(cen),
                      "censurados_liquidados_en_quipu": int((cen["q_estado"] == "LIQUIDADO").sum()),
                      "liquidados": len(liq), "liquidados_activos_en_quipu": len(b),
                      "de_ellos_liquidados_despues_de_exportar_quipu": int((b["fecha_liquidacion"] > FECHA_QUIPU).sum()),
                      "sin_registro_en_quipu": int(g["q_estado"].isna().sum())})
    return pd.DataFrame(filas)


def paso_exclusiones(df: pd.DataFrame, pob: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Excluidos por liquidación anterior al fin (sede x modalidad) y proporción de liquidaciones
    entre 0 y 7 días después del fin por sede, con IC de Wilson. Una proporción alta de
    liquidaciones casi inmediatas sugiere que el registro se hace a posteriori."""
    ex = pob.attrs.get("excluidos", pd.DataFrame(columns=["sede", "modalidad"]))
    mod = ex["modalidad"].fillna("Otra").str.split(" - ").str[0]
    tab = pd.crosstab(ex["sede"], mod, margins=True, margins_name="Total")
    tab = tab.reset_index().rename(columns={"sede": "sede"})
    liq = df[df["evento"] == 1]
    filas = []
    for sede, g in [("Total", liq), *sorted(liq.groupby("sede"), key=lambda x: -len(x[1]))]:
        k = int((g["dias"] <= 7).sum())
        p, li, ls = wilson(k, len(g))
        filas.append({"sede": sede, "liquidados": len(g), "liquidados_0_a_7_dias": k,
                      "porcentaje_IC95": f"{p * 100:.1f} % ({li * 100:.1f} a {ls * 100:.1f})",
                      "excluidos_por_fechas": int((ex["sede"] == sede).sum()) if sede != "Total" else len(ex)})
    return tab, pd.DataFrame(filas)


def _logrank_componentes(t, e, g, niveles):
    """O - E y su matriz de varianza de la prueba log-rank (k - 1 grupos libres)."""
    tiempos = np.unique(t[e == 1])
    k = len(niveles)
    U = np.zeros(k); V = np.zeros((k, k))
    for u in tiempos:
        riesgo = t >= u
        n = riesgo.sum(); d = ((t == u) & (e == 1)).sum()
        if n < 2:
            continue
        nj = np.array([(riesgo & (g == lv)).sum() for lv in niveles], float)
        dj = np.array([((t == u) & (e == 1) & (g == lv)).sum() for lv in niveles], float)
        U += dj - d * nj / n
        f = d * (n - d) / (n - 1) / n
        V += f * (np.diag(nj) - np.outer(nj, nj) / n)
    return U[:-1], V[:-1, :-1]


def logrank_estratificado(df: pd.DataFrame, variable: str, estrato: str) -> dict:
    """Prueba log-rank estratificada (Klein y Moeschberger, 2003, sec. 7.5): compara los grupos de
    `variable` dentro de cada estrato y suma los O - E y sus varianzas. Ajusta por el estrato sin
    suponer riesgos proporcionales entre estratos."""
    from scipy.stats import chi2
    niveles = sorted(df[variable].dropna().unique())
    U = np.zeros(len(niveles) - 1); V = np.zeros((len(niveles) - 1,) * 2)
    for _, sub in df.groupby(estrato):
        u, v = _logrank_componentes(sub["dias"].to_numpy(float), sub["evento"].to_numpy(int),
                                    sub[variable].to_numpy(), niveles)
        U += u; V += v
    est = float(U @ np.linalg.pinv(V) @ U)
    gl = len(niveles) - 1
    return {"chi2": est, "gl": gl, "p_valor": float(chi2.sf(est, gl))}


def paso_logrank_estratificado(df: pd.DataFrame) -> pd.DataFrame:
    """Log-rank sin estratificar frente a estratificada por modalidad, para cada variable: muestra
    si una diferencia entre grupos se explica por la composición de modalidades."""
    filas = []
    for col, nombre in VARIABLES_LOGRANK.items():
        if col == "modalidad_g" or df[col].nunique() < 2:
            continue
        r = multivariate_logrank_test(df["dias"], df[col], df["evento"])
        e = logrank_estratificado(df, col, "modalidad_g")
        filas.append({"variable": nombre, "chi2_sin_estratificar": r.test_statistic, "p_sin_estratificar": r.p_value,
                      "chi2_estratificada_por_modalidad": e["chi2"], "gl": e["gl"], "p_estratificada": e["p_valor"]})
    return pd.DataFrame(filas)


ESTADOS = {"3. Liquidación - Liquidado": "Liquidado", "2. Ejecución -": "En ejecución", "3. Liquidación -": "En liquidación"}


def paso_censurados(df: pd.DataFrame) -> pd.DataFrame:
    """Censurados por año de fin de la ejecución y sede: dónde se concentra la información incompleta."""
    x = df.copy()
    cen = pd.crosstab(x["anio_g"], x["sede"], values=1 - x["evento"], aggfunc="sum", margins=True,
                      margins_name="Total").fillna(0).astype(int)
    return cen.reset_index().rename(columns={"anio_g": "año de fin"})


def cruce_modalidad_plazo(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla cruzada modalidad x plazo: muestra cuánto se superponen (colinealidad)."""
    t = pd.crosstab(df["modalidad_g"], df["plazo_g"], margins=True, margins_name="Total")
    return t.reset_index().rename(columns={"modalidad_g": "modalidad"})


def robustez_director(df: pd.DataFrame, X: pd.DataFrame, mapa: dict, tmod: pd.DataFrame, tipo: str,
                      B: int = 200, semilla: int = 2026) -> pd.DataFrame:
    """Errores estándar que reconocen que los proyectos de un mismo director no son independientes.
    AFT: bootstrap por conglomerados (se remuestrean directores completos; Cameron y Miller, 2015),
    IC de percentiles."""
    from joblib import Parallel, delayed
    cl = df.loc[X.index, "documento_director"].fillna("sin_director_" + X.index.astype(str).to_series(index=X.index))
    dist = {"AFT Log-logística": LogLogisticAFTFitter, "AFT Weibull": WeibullAFTFitter,
            "AFT Log-normal": LogNormalAFTFitter}
    filas = []
    if tipo in dist:
        clase = dist[tipo]
        datos = X.copy(); datos["dias"] = datos["dias"] + 1
        loc = {"AFT Log-logística": "alpha_", "AFT Weibull": "lambda_", "AFT Log-normal": "mu_"}[tipo]
        grupos = {k: v.to_numpy() for k, v in pd.Series(np.arange(len(datos)), index=cl.values).groupby(level=0)}
        llaves = np.array(list(grupos))
        rng = np.random.default_rng(semilla)
        muestras = [rng.choice(len(llaves), len(llaves), replace=True) for _ in range(B)]

        def una(idx):
            filas_b = np.concatenate([grupos[llaves[i]] for i in idx])
            sub = datos.iloc[filas_b]
            sub = sub.loc[:, (sub.std() > 0) | sub.columns.isin(["dias", "evento"])]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = clase().fit(sub.reset_index(drop=True), duration_col="dias", event_col="evento")
                return m.params_.loc[loc].drop("Intercept", errors="ignore")
            except Exception:
                return None
        res = Parallel(n_jobs=-1)(delayed(una)(i) for i in muestras)
        res = pd.DataFrame([r for r in res if r is not None])
        for _, f in tmod.iterrows():
            col = next((c for c, (a, b) in mapa.items() if a == f["variable"] and b == f["categoria"]), None)
            if col is None or col not in res:
                continue
            li, ls = np.exp(np.nanpercentile(res[col], [2.5, 97.5]))
            filas.append({"modelo": tipo, "variable": f["variable"], "categoria": f["categoria"],
                          "estimacion": f["razon_de_tiempo"],
                          "ic95_modelo": f"{f['ic95_inf']:.2f} a {f['ic95_sup']:.2f}",
                          "ic95_robusto_director": f"{li:.2f} a {ls:.2f}",
                          "p_robusto": np.nan, "replicas_validas": len(res)})
    return pd.DataFrame(filas)


def paso_sin_valor(df: pd.DataFrame, tmod: pd.DataFrame, tipo: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Proyectos sin valor registrado, por modalidad, y el modelo AFT reajustado sin ellos."""
    sd = df["valor_g"] == "Sin dato"
    por_mod = (df.assign(sin_valor=sd).groupby("modalidad")
               .agg(proyectos=("sin_valor", "size"), sin_valor=("sin_valor", "sum")).reset_index())
    por_mod["%_sin_valor"] = (por_mod["sin_valor"] / por_mod["proyectos"] * 100).round(1)
    por_mod = por_mod[por_mod["sin_valor"] > 0].sort_values("sin_valor", ascending=False)
    sub = df[~sd]
    variables = [v for v in ["modalidad_g", "unidad", "valor_g", "duracion_g", "origen_g", "anio_fin", "plazo_g"]
                 if sub[v].nunique() > 1]
    X, mapa = _diseno(sub, variables)
    t2, _, _, _ = ajustar_aft(X, mapa)
    comp = tmod[["variable", "categoria", "razon_de_tiempo", "ic95_inf", "ic95_sup"]].merge(
        t2[["variable", "categoria", "razon_de_tiempo", "ic95_inf", "ic95_sup"]], on=["variable", "categoria"],
        how="outer", suffixes=("_todos", "_sin_valor_faltante"))
    return por_mod, comp


def diag_loglogistica(df: pd.DataFrame) -> pd.DataFrame:
    """Diagnóstico del AFT log-logístico por grupo. Si T es log-logística, log[(1-S)/S] es lineal
    en log t y, con el modelo AFT, las rectas de los grupos son paralelas (Collett, 2015, sec. 6.4).
    Para cada grupo de plazo y de modalidad: pendiente y R2 de la recta ajustada a los puntos de
    Kaplan-Meier con 0,02 < S < 0,98. R2 alto = lineal; pendientes parecidas = paralelas."""
    filas = []
    for col, nombre in (("plazo_g", "Plazo registrado"), ("modalidad_g", "Modalidad")):
        for g, sub in sorted(df.groupby(col), key=lambda x: -len(x[1])):
            km = KaplanMeierFitter().fit(sub["dias"] + 1, sub["evento"])
            sf = km.survival_function_.iloc[:, 0]
            sf = sf[(sf > 0.02) & (sf < 0.98)]
            x, y = np.log(sf.index.to_numpy(float)), np.log((1 - sf) / sf)
            b, a = np.polyfit(x, y, 1)
            r2 = 1 - np.sum((y - (a + b * x)) ** 2) / np.sum((y - y.mean()) ** 2)
            filas.append({"variable": nombre, "grupo": g, "proyectos": len(sub),
                          "pendiente": round(float(b), 3), "R2": round(float(r2), 4)})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def _curvas(ax, df, grupo, titulo, plazos=True):
    grupos = [("Total", df)] if grupo is None else sorted(df.groupby(grupo), key=lambda x: -len(x[1]))
    for nombre, g in grupos:
        km = KaplanMeierFitter().fit(g["dias"], g["evento"], label=f"{nombre} (n={len(g)})")
        sf = km.survival_function_
        ci = km.confidence_interval_
        ax.step(sf.index / DIAS_MES, (1 - sf.iloc[:, 0]) * 100, where="post", lw=1.4, label=km._label)
        ax.fill_between(ci.index / DIAS_MES, (1 - ci.iloc[:, 0]) * 100, (1 - ci.iloc[:, 1]) * 100, step="post", alpha=0.12)
    if plazos:
        for p, txt in ((60, "plazo 60 días"), (180, "plazo 180 días")):
            ax.axvline(p / DIAS_MES, color="grey", ls=":", lw=1)
            ax.text(p / DIAS_MES + 0.3, 3, txt, fontsize=7, color="grey", rotation=90, va="bottom")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Meses desde el fin de la ejecución (días / 30)")
    ax.set_ylabel("% de proyectos liquidados")
    ax.set_title(titulo)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7, loc="lower right")


def fig_curvas(df: pd.DataFrame):
    """Curva de liquidación acumulada (1 - Kaplan-Meier): total y por modalidad, en una sola figura."""
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})   # 300 ppp: calidad de impresión
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    _curvas(axs[0], df, None, "Total")
    _curvas(axs[1], df, "modalidad_g", "Por modalidad")
    fig.tight_layout()
    return fig


SEDES_TITULO = {"BOGOTA": "Bogotá", "MEDELLIN": "Medellín", "MANIZALES": "Manizales", "PALMIRA": "Palmira",
                "AMAZONIA": "Amazonia", "ORINOQUIA": "Orinoquia", "CARIBE": "Caribe", "LA_PAZ": "La Paz",
                "LA PAZ": "La Paz", "TUMACO": "Tumaco"}


def _ic_a_tupla(txt) -> tuple[float, float] | None:
    try:
        a, b = str(txt).split(" a ")
        return float(a), float(b)
    except (ValueError, AttributeError):
        return None


def fig_modelo(tmod: pd.DataFrame, tipo: str, rob: pd.DataFrame | None = None):
    """Gráfico de bosque: razón de tiempo de cada factor con el IC 95 % del modelo (línea gruesa)
    y el IC 95 % robusto por director (línea fina con topes). El color sigue al IC robusto, que es
    el que usan las conclusiones: azul si excluye 1, gris si no."""
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})   # 300 ppp: calidad de impresión
    col = "HR" if tipo == "Cox" else "razon_de_tiempo"
    t = tmod.iloc[::-1].reset_index(drop=True)
    robusto = {}
    if rob is not None:
        for _, r in rob.iterrows():
            ic = _ic_a_tupla(r["ic95_robusto_director"])
            if ic:
                robusto[(r["variable"], "" if pd.isna(r["categoria"]) else r["categoria"])] = ic
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.4))
    for i, r in t.iterrows():
        ic_r = robusto.get((r["variable"], r["categoria"]))
        if ic_r:
            sig = ic_r[0] > 1 or ic_r[1] < 1
        else:
            sig = r["p_valor"] < 0.05
        color = "#1f4e79" if sig else "#9e9e9e"
        ax.plot(r[["ic95_inf", "ic95_sup"]].astype(float), [i, i], color=color, lw=2.6, solid_capstyle="butt")
        if ic_r:
            ax.errorbar([(ic_r[0] + ic_r[1]) / 2], [i], xerr=[[(ic_r[1] - ic_r[0]) / 2]], fmt="none",
                        ecolor=color, elinewidth=0.9, capsize=3)
        ax.scatter([r[col]], [i], color=color, zorder=3, s=20)
    ax.axvline(1, color="k", lw=0.8)
    ax.set_yticks(range(len(t)))

    def corto(a, b):
        b = "" if pd.isna(b) else b
        b = b.replace("Invitación directa entre dependencias de la Universidad Nacional", "Entre dependencias UNAL")
        b = b.replace(" (menor valor)", "").replace(" (mayor valor)", "")
        for k, v in SEDES_TITULO.items():
            b = b.replace(k, v)
        txt = f"{a.split(' (')[0]}: {b}" if b else a
        import textwrap
        return textwrap.fill(txt, 52)              # en dos líneas, sin cortar palabras
    ax.set_yticklabels([corto(a, b) for a, b in zip(t["variable"], t["categoria"])], fontsize=7.5)
    ax.set_xscale("log")
    marcas = [0.4, 0.5, 0.7, 1, 1.4, 2, 2.5]
    ax.set_xticks(marcas)
    ax.set_xticklabels([f"{m:g}" for m in marcas])
    ax.minorticks_off()
    ax.set_xlabel("Razón de tiempo (TR). > 1: tarda más que la referencia; < 1: tarda menos.\n"
                  "Línea gruesa: IC 95 % del modelo; línea fina con topes: IC 95 % robusto por director")
    ax.set_title("Factores asociados al tiempo de liquidación (gris = el IC robusto incluye 1)", fontsize=9)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def fig_cox_snell(residuos: dict, elegido: str):
    """Riesgo acumulado de Nelson-Aalen de los residuos de Cox-Snell de cada distribución AFT.
    Cuanto más cerca de la diagonal, mejor describe la distribución los tiempos observados."""
    from lifelines import NelsonAalenFitter
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})   # 300 ppp: calidad de impresión
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    tope = 0
    for nombre, (r, e) in residuos.items():
        na = NelsonAalenFitter().fit(r, e)
        x, y = na.cumulative_hazard_.index.to_numpy(), na.cumulative_hazard_.iloc[:, 0].to_numpy()
        lim = np.quantile(r, 0.99)
        k = x <= lim
        tope = max(tope, lim)
        ax.step(x[k], y[k], where="post", lw=2.0 if f"AFT {nombre}" == elegido else 1.1,
                label=nombre + (" (elegida)" if f"AFT {nombre}" == elegido else ""))
    ax.plot([0, tope], [0, tope], color="k", ls="--", lw=0.8, label="Ajuste perfecto (pendiente 1)")
    ax.set_xlabel("Residuo de Cox-Snell r")
    ax.set_ylabel("Riesgo acumulado de Nelson-Aalen de r")
    ax.set_title("Bondad de ajuste del modelo AFT (residuos de Cox-Snell)", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return fig


def _guardar(fig, ruta: Path) -> Path:
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def _figuras(carpeta: Path, df, tmod, tipo, rob=None) -> list[Path]:
    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = [_guardar(fig_curvas(df), carpeta / "1_liquidacion.png")]
    if "cox_snell" in tmod.attrs:
        rutas.append(_guardar(fig_cox_snell(tmod.attrs["cox_snell"], tipo), carpeta / "2_diagnostico_cox_snell.png"))
    rutas.append(_guardar(fig_modelo(tmod, tipo, rob), carpeta / "3_modelo_factores.png"))
    return rutas


# ----------------------------------------------------------------------------
# Ejecución por pasos (los mismos que usa el cuaderno notebooks/M1_tiempo.py)
# ----------------------------------------------------------------------------

VARIABLES_LOGRANK = {"modalidad_g": "Modalidad", "unidad": "Sede o facultad", "valor_g": "Valor del proyecto",
                     "duracion_g": "Duración de la ejecución", "origen_g": "Origen de la propuesta"}


def paso_curvas(df: pd.DataFrame) -> pd.DataFrame:
    """Mediana de Kaplan-Meier y porcentaje liquidado a 6, 12 y 24 meses: total y por modalidad."""
    c = pd.concat([resumen_km(df, None).assign(variable="Total"),
                   resumen_km(df, "modalidad_g").assign(variable="Modalidad")], ignore_index=True)
    return c[["variable"] + [x for x in c.columns if x != "variable"]]


def paso_plazo(df: pd.DataFrame, corte) -> pd.DataFrame:
    """Proporción liquidada dentro del plazo registrado (Wilson): total y por modalidad."""
    p = pd.concat([cumplimiento_plazo(df, corte, None).assign(variable="Total"),
                   cumplimiento_plazo(df, corte, "modalidad_g").assign(variable="Modalidad")], ignore_index=True)
    return p[["variable"] + [x for x in p.columns if x != "variable"]]


@dataclass
class Modelo:
    tabla: pd.DataFrame      # razones de tiempo con IC 95 %
    tipo: str                # 'AFT <distribución>'
    supuestos: pd.DataFrame  # prueba de Schoenfeld y AIC de las distribuciones AFT
    cumple_ph: bool
    concordancia: float
    X: pd.DataFrame | None = None
    mapa: dict | None = None


def paso_modelo(df: pd.DataFrame) -> Modelo:
    """Paso 1: Cox solo para la prueba de riesgos proporcionales (Grambsch-Therneau sobre los
    residuos de Schoenfeld). Paso 2: modelo AFT con la distribución de menor AIC."""
    variables = [v for v in ["modalidad_g", "unidad", "valor_g", "duracion_g", "origen_g", "anio_fin", "plazo_g"]
                 if df[v].nunique() > 1]
    cph, X, mapa, sup = ajustar_cox(df, variables)
    cumple_ph = bool((sup["cumple_5pct"] == "Sí").all())
    sup = sup.drop(columns="clave").assign(prueba="Riesgos proporcionales (Schoenfeld)")
    tmod, tipo, aics, conc = ajustar_aft(X, mapa)
    return Modelo(tmod, tipo, pd.concat([sup, aics], ignore_index=True), cumple_ph, conc, X, mapa)


def ejecutar(d: DatosIntegrados, carpeta: Path) -> Resultado:
    df, pob = construir_poblacion(d)
    curvas = paso_curvas(df)
    plazo = paso_plazo(df, d.fecha_corte)
    lr = logrank(df, VARIABLES_LOGRANK)
    m = paso_modelo(df)
    rob = robustez_director(df, m.X, m.mapa, m.tabla, m.tipo)
    figuras = _figuras(carpeta, df, m.tabla, m.tipo, rob)
    excl_mod, rapidas = paso_exclusiones(df, pob)
    sin_valor, sens_valor = paso_sin_valor(df, m.tabla, m.tipo)
    mediana_liq = float(df.loc[df["evento"] == 1, "dias"].median())
    pob.loc[len(pob)] = ["Mediana de días entre los liquidados (sin censura)", mediana_liq]
    tablas = {"poblacion": pob, "curvas": curvas, "plazo": plazo, "logrank": lr,
              "supuestos": m.supuestos, "modelo": m.tabla,
              "modalidad_x_plazo": cruce_modalidad_plazo(df),
              "logrank_estratificado": paso_logrank_estratificado(df),
              "diagnostico_loglog": diag_loglogistica(df),
              "censurados": paso_censurados(df),
              "ajuste": pd.DataFrame([{"modelo": m.tipo, "indice_C": m.concordancia,
                                       "riesgos_proporcionales": "Sí" if m.cumple_ph else "No"}]),
              "robustez_director": rob,
              "valor_faltante": sin_valor, "sensibilidad_valor": sens_valor,
              "evento_quipu": paso_evento(df), "excluidos": excl_mod, "liquidacion_inmediata": rapidas}
    lectura = _lectura(d, pob, curvas, plazo, lr, m.tabla, m.supuestos, m.tipo, m.cumple_ph, m.concordancia)
    return Resultado(tablas, figuras, lectura)


def _lectura(d, pob, curvas, plazo, lr, tmod, sup, tipo, cumple_ph, conc) -> str:
    v = dict(pob.values)
    tot = curvas[curvas["variable"] == "Total"].iloc[0]
    pt = plazo[plazo["variable"] == "Total"].iloc[0]
    mod = curvas[curvas["variable"] == "Modalidad"]
    lineas_mod = "\n".join(f"  - {r['grupo']}: mediana {r['mediana_dias']:.0f} días (IC 95 %: {r['mediana_ic95']}); "
                           f"liquidado a los 12 meses: {r['liquidado_12m_%']:.0f} %" for _, r in mod.iterrows())
    col = "razon_de_tiempo"
    sig = tmod[(tmod["p_valor"] < 0.05) & ~tmod["categoria"].str.startswith("Sin dato")]
    mas_lento = sig[sig[col] > 1].sort_values(col, ascending=False)
    mas_rapido = sig[sig[col] <= 1].sort_values(col)

    def fmt(t):
        if t.empty:
            return "  - Ninguno"
        return "\n".join(f"  - {r['variable']}{', ' + r['categoria'] if r['categoria'] else ''}: TR = {r[col]:.2f} "
                         f"(IC 95 %: {r['ic95_inf']:.2f} a {r['ic95_sup']:.2f})" for _, r in t.iterrows())
    lr_txt = "\n".join(f"  - {r['variable']}: chi2 = {r['chi2']:.1f}, gl = {r['gl']}, p = {r['p_valor']:.4f}. "
                       f"{r['conclusion_5pct']}." for _, r in lr.iterrows())
    ph = sup[sup["prueba"].str.startswith("Riesgos")]
    no_cumple = ", ".join(ph.loc[ph["cumple_5pct"] == "No", "variable"].str.lower())
    aic = sup[sup["prueba"].str.startswith("AIC")]
    el = aic[aic["cumple_5pct"] == "Elegido"].iloc[0]
    return f"""M1 TIEMPO HASTA LA LIQUIDACIÓN - LECTURA DE RESULTADOS
Corte de datos: {d.fecha_corte.date()}.

1. PREGUNTA
¿Cuánto tarda un proyecto en liquidarse después de terminar su ejecución, y qué lo hace más lento?

2. POBLACIÓN (hoja poblacion)
- Se analizan {v['Sin fechas inconsistentes (liquidación antes del fin)']} proyectos establecidos que terminaron ejecución desde {INICIO_COHORTE.date()}:
  {v['Liquidados (evento)']} liquidados y {v['No liquidados al corte (censurados)']} censurados. Se excluyeron {v['Excluidos por fechas inconsistentes']} con fechas inconsistentes.
- Un promedio solo con los liquidados subestimaría el tiempo real; Kaplan-Meier usa también a los censurados.

3. CUÁNTO TARDA (figura 1; hojas curvas y plazo)
- Mediana: {tot['mediana_dias']:.0f} días (IC 95 %: {tot['mediana_ic95']}). Liquidados a 6, 12 y 24 meses: {tot['liquidado_6m_%']:.0f} %, {tot['liquidado_12m_%']:.0f} % y {tot['liquidado_24m_%']:.0f} %.
- Dentro del plazo registrado: {pt['a_tiempo_IC95']}, entre {pt['proyectos_con_plazo_vencido']} proyectos cuyo plazo ya venció.
Por modalidad:
{lineas_mod}

4. PRUEBAS LOG-RANK (hojas logrank y logrank_estratificado)
{lr_txt}
La versión estratificada por modalidad ajusta la comparación por la composición de modalidades.

5. MODELO AFT (figuras 2 y 3; hojas supuestos, modelo y robustez_director)
- Cox solo se usó para la prueba de riesgos proporcionales: no se cumple para {no_cumple}.
- Distribución elegida por AIC: {tipo}. Pendiente de Cox-Snell: {el['pendiente_cox_snell']:.2f} (1 = ajuste perfecto).
- Índice C: {conc:.2f}.
Factores asociados a tardar MÁS (p < 0,05):
{fmt(mas_lento)}
Factores asociados a tardar MENOS (p < 0,05):
{fmt(mas_rapido)}
- Las conclusiones se apoyan en los IC robustos por director (bootstrap por conglomerados, hoja robustez_director).
- La categoría "Sin dato" se incluye para no perder proyectos, pero no se interpreta.
"""
