"""M6. Series de tiempo: valor ejecutado mensual de los proyectos de extensión, en pesos constantes.

Serie: el valor de cada proyecto establecido se reparte en partes iguales por día entre FECHA INICIO
y FECHA FIN EJECUCION; a cada mes le corresponde el valor diario por los días que el proyecto estuvo
en ejecución en ese mes, y se suma sobre todos los proyectos activos (nacional o de la sede). La suma
de todos los meses devuelve el valor total de los proyectos. Luego se deflacta con el IPC del DANE
(base diciembre 2018 = 100) para expresarla en pesos constantes del último mes de la serie: así la
tendencia mide crecimiento real y no inflación (Hyndman y Athanasopoulos, 2021, sec. 3.1).

Metodología Box-Jenkins con análisis de intervención, con las pruebas del curso de Series de
Tiempo (Dávila, 2026: "6 ST - Estimación e inferencia" y "7 ST - Validación"):
  1. Construcción de la serie (prorrateo y deflactación) y periodo de análisis.
  2. Descripción: proporcionalidad media-varianza, subseries por mes, tendencia y estacionalidad (STL).
  3. Transformación para estabilizar la varianza (Box-Cox).
  4. Estacionariedad: fuerza estacional (diferencia estacional D) y raíz unitaria con Dickey-Fuller
     aumentada y Phillips-Perron al 1 % (KPSS como complemento) para la diferencia regular d.
  5. Identificación y estimación por máxima verosimilitud: rejilla de órdenes y ARMA por
     subconjuntos (Hannan-Rissanen, como armasubsets); se exige residuos sin autocorrelación,
     coeficientes significativos y raíces lejos del círculo unitario; selección por AICc.
  6. Validación de supuestos de los residuos: no autocorrelación (Ljung-Box, rachas), estacionariedad
     (ADF y Phillips-Perron), normalidad (Jarque-Bera, Shapiro-Wilk) y homocedasticidad (F de
     Harvey, CUSUMSQ, ARCH); y pronóstico fuera de muestra frente a dos referencias (ingenuo
     estacional y Holt-Winters).
  7. Pronóstico a 12 periodos con intervalos de predicción.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf  # noqa: E402
from statsmodels.sandbox.stats.runs import runstest_1samp  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch  # noqa: E402
from statsmodels.tsa.adfvalues import mackinnonp  # noqa: E402
from statsmodels.tsa.holtwinters import ExponentialSmoothing  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402
from statsmodels.tsa.stattools import adfuller, kpss  # noqa: E402

from .m0_datos import DatosIntegrados

# Aislamiento preventivo obligatorio nacional: 25 de marzo a 31 de agosto de 2020.
INTERVENCION = ("2020-04", "2020-08")
# Inicio: el registro en Hermes es obligatorio desde el 1-ene-2015 (Resolución 09 de 2014 de la
# Vicerrectoría de Investigación, arts. 4 y 7), pero registrar los proyectos anteriores era opcional
# (art. 6). Como el valor de un mes incluye proyectos iniciados meses antes, en 2015 y 2016 falta el
# valor de los proyectos anteriores a 2015 no registrados (hasta ~19 % en enero de 2016 y ~8 % en
# enero de 2017, estimado con la estructura de edades de 2019-2023). Se empieza en enero de 2017.
INICIO_SERIE = "2017-01"
MESES_INCOMPLETOS = 2      # últimos meses: proyectos que aún no pasan de formulación a ejecución
MAX_PERIODOS_EN_CERO = 0.10  # si más del 10 % de los meses no tiene valor, se trabaja por trimestre
UNIDAD = 1e6               # la serie se expresa en millones de pesos
# Órdenes p y q de la rejilla. El valor ejecutado de un mes es una suma móvil: cada proyecto aporta
# durante todos sus meses de ejecución (la mitad dura más de 5 meses), así que los choques se
# arrastran varios meses y la dependencia de tipo MA puede llegar a ese orden. Con órdenes hasta 2
# ningún modelo dejaba residuos sin autocorrelación.
ORDEN_MAX = 5
# Las pruebas de raíz unitaria se hacen al 1 %: concluir por error que la serie es estacionaria
# lleva a una mala especificación (Dávila, 2026, "7 ST - Validación").
ALFA_RAIZ = 0.01
# Módulo mínimo de las raíces AR y MA del modelo elegido. Con raíces sobre el círculo unitario el
# modelo no es estacionario o invertible y los estimadores pierden la normalidad asintótica
# (condiciones de regularidad de la máxima verosimilitud). La estimación restringida deja en
# ~1,000-1,005 los modelos que quieren salirse de la región: esos se descartan. No se pide un margen
# mayor porque un coeficiente de rezago alto tiene raíces de módulo cercano a 1 aunque sea moderado
# (un MA de rezago 11 con coeficiente 0,5 tiene raíces de módulo 0,5^(-1/11) = 1,065).
RAIZ_MINIMA = 1.01
# ARMA por subconjuntos: rezagos candidatos de AR y MA, términos como máximo y mejores
# combinaciones (por BIC) que se vuelven a estimar por máxima verosimilitud.
SUBCONJ_MAX_TERMINOS = 6
SUBCONJ_MEJORES = 25
# CUSUMSQ: simulaciones Monte Carlo para el valor crítico (como en el código del curso)
CUSUM_SIMULACIONES = 1000
# Rendimiento: los modelos candidatos se estiman en paralelo (uno por núcleo, dejando uno libre).
# Se puede fijar con la variable de entorno M6_NUCLEOS (1 = sin paralelo). El resultado es el
# mismo en paralelo o no: solo cambia el tiempo.
NUCLEOS = int(os.environ.get("M6_NUCLEOS", max(1, (os.cpu_count() or 2) - 1)))


DESCRIPCIONES = {
    "serie": ("Serie analizada: valor ejecutado en cada periodo (millones de pesos corrientes), IPC del mes, valor en "
              "pesos constantes del último mes y variable de intervención."),
    "sedes": "Valor ejecutado mensual por sede, en millones de pesos constantes (solo con alcance nacional).",
    "preparacion": "Periodo, transformación, fuerza de tendencia y estacionalidad, prueba de estacionalidad y modelo final.",
    "raiz_unitaria": "Pruebas de raíz unitaria (ADF y Phillips-Perron al 1 %) y de estacionariedad (KPSS) usadas para decidir las diferencias.",
    "identificacion": "Ruta de identificación Box-Jenkins: cada especificación probada, el criterio y el resultado.",
    "candidatos": "Mejores modelos del último paso: AICc, Ljung-Box, mayor p-valor de los coeficientes ARMA y menor módulo de las raíces.",
    "coeficientes": "Coeficientes del modelo final con errores estándar robustos, p-valores e IC 95 % (escala transformada).",
    "diagnostico": "Validación de supuestos de los residuos: no autocorrelación, estacionariedad, normalidad y homocedasticidad.",
    "validacion": "Error del pronóstico del último año (no usado para estimar) frente a dos modelos de referencia.",
    "perfil_anual": "Valor esperado en cada periodo de un año típico sin pandemia, según el modelo, y promedio observado.",
    "sensibilidad": "Modelo final con y sin tendencia lineal determinística: AICc, error de validación y pronóstico de 12 periodos.",
    "pronostico": "Pronóstico de los próximos 12 periodos con intervalos de predicción de 80 % y 95 %.",
}


@dataclass
class Resultado:
    tablas: dict[str, pd.DataFrame]
    figuras: list[Path] = field(default_factory=list)
    lectura: str = ""


# ----------------------------------------------------------------------------
# 1. Serie
# ----------------------------------------------------------------------------

def valor_ejecutado_mensual(h: pd.DataFrame) -> pd.DataFrame:
    """Valor de cada proyecto repartido por días en sus meses de ejecución, sumado por mes y sede.
    h: proyectos con valor_proyecto, fecha_inicio, fecha_fin_ejecucion y sede.
    Devuelve una tabla mes x sede en pesos corrientes."""
    filas = []
    for r in h[["sede", "valor_proyecto", "fecha_inicio", "fecha_fin_ejecucion"]].itertuples(index=False):
        ini, fin = r.fecha_inicio.normalize(), r.fecha_fin_ejecucion.normalize()
        valor_dia = r.valor_proyecto / ((fin - ini).days + 1)          # valor por día de ejecución
        for mes in pd.period_range(ini, fin, freq="M"):
            desde = max(ini, mes.start_time)
            hasta = min(fin, mes.end_time.normalize())
            filas.append((r.sede, mes, valor_dia * ((hasta - desde).days + 1)))   # días del proyecto en el mes
    v = pd.DataFrame(filas, columns=["sede", "mes", "valor"])
    return v.pivot_table(index="mes", columns="sede", values="valor", aggfunc="sum").fillna(0.0)


def proyectos_para_valor(d: DatosIntegrados) -> tuple[pd.DataFrame, int]:
    """Proyectos establecidos con valor (más de 1 peso) y fechas de ejecución válidas.
    Devuelve los proyectos y cuántos establecidos se excluyeron por no cumplirlo."""
    ej = d.hermes[d.hermes["establecido"]]
    ok = ((ej["valor_proyecto"] > 1) & ej["fecha_inicio"].notna() & ej["fecha_fin_ejecucion"].notna()
          & (ej["fecha_fin_ejecucion"] >= ej["fecha_inicio"]))
    return ej[ok], int((~ok).sum())


def deflactar(nominal: pd.Series, ipc: pd.Series | None) -> tuple[pd.Series, pd.Series | None, str]:
    """Valor en pesos constantes del último mes: nominal x IPC(último mes) / IPC(mes).
    Sin IPC, devuelve la serie nominal."""
    if ipc is None:
        return nominal, None, "pesos corrientes (sin archivo del IPC)"
    ref = nominal.index[-1]
    ipc_m = ipc.reindex(nominal.index)
    if ipc_m.isna().any():                    # meses sin IPC publicado: se usa el último disponible
        ipc_m = ipc_m.ffill()
    real = nominal * float(ipc.get(ref, ipc_m.iloc[-1])) / ipc_m
    return real, ipc_m, f"pesos constantes de {NOMBRES_MES[ref.month - 1]} de {ref.year}"


def _miles(x: float, signo: bool = False) -> str:
    """Número con punto de miles, como se escribe en Colombia (24.394; +3.049)."""
    return (format(x, "+,.0f") if signo else format(x, ",.0f")).replace(",", ".")


NOMBRES_MES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
               "octubre", "noviembre", "diciembre"]


def construir_serie(d: DatosIntegrados) -> tuple[pd.Series, int, str, dict]:
    """Valor ejecutado mensual (millones de pesos constantes) de los proyectos establecidos
    (ejecución, liquidación o liquidado; sin formulación ni no vigentes)."""
    h, excluidos = proyectos_para_valor(d)
    fin = d.fecha_corte.to_period("M") - 1 - MESES_INCOMPLETOS
    meses = pd.period_range(INICIO_SERIE, fin, freq="M")
    tabla = valor_ejecutado_mensual(h).reindex(meses, fill_value=0.0)
    nominal = tabla.sum(axis=1) / UNIDAD
    real, ipc_m, unidad_valor = deflactar(nominal, d.ipc)
    factor = (real / nominal.where(nominal > 0)).fillna(1.0)
    por_sede = tabla.div(UNIDAD).mul(factor, axis=0) if d.sede is None or d.sede == "" else None
    info = {"nominal": nominal, "ipc": ipc_m, "unidad_valor": unidad_valor, "por_sede": por_sede,
            "proyectos": len(h), "excluidos": excluidos}
    if (real <= 0).mean() <= MAX_PERIODOS_EN_CERO:
        return real.rename("valor"), 12, "mensual", info
    trimestral = real.groupby(real.index.asfreq("Q")).sum()
    trimestral = trimestral[trimestral.index <= fin.asfreq("Q") - (0 if fin.month % 3 == 0 else 1)]
    return trimestral.rename("valor"), 4, "trimestral", info


def variable_intervencion(indice: pd.PeriodIndex) -> pd.Series:
    ini, fin = pd.Period(INTERVENCION[0], "M"), pd.Period(INTERVENCION[1], "M")
    meses = indice.asfreq("M", how="end") if indice.freqstr.startswith("Q") else indice
    inicio_p = indice.asfreq("M", how="start") if indice.freqstr.startswith("Q") else indice
    return pd.Series(((meses >= ini) & (inicio_p <= fin)).astype(float), index=indice, name="pandemia")


# ----------------------------------------------------------------------------
# 2-4. Descripción, transformación y estacionariedad
# ----------------------------------------------------------------------------

def elegir_transformacion(y: pd.Series) -> tuple[float, float]:
    """Lambda de Box-Cox por máxima verosimilitud, redondeado a 0 (log), 0.5 (raíz) o 1 (ninguna)."""
    lam = stats.boxcox(y.clip(lower=1).values)[1]
    opciones = np.array([0.0, 0.5, 1.0])
    return float(lam), float(opciones[np.argmin(np.abs(opciones - lam))])


def transformar(y, lam):
    y = np.asarray(y, dtype=float)
    if lam == 0:
        return np.log(np.clip(y, 1, None))
    if lam == 0.5:
        return np.sqrt(np.clip(y, 0, None))
    return y


def media_original(m, v, lam):
    """Pronóstico puntual en la escala original corregido por sesgo: al deshacer una transformación,
    la media pronosticada transformada da la mediana, no la media (Hyndman y Athanasopoulos, 2021,
    sec. 5.6). Raíz: E[y] = m^2 + v; logaritmo: E[y] = exp(m + v / 2)."""
    m, v = np.asarray(m, float), np.asarray(v, float)
    if lam == 0:
        return np.exp(m + v / 2)
    if lam == 0.5:
        return np.clip(m, 0, None) ** 2 + v
    return m


def invertir(z, lam):
    z = np.asarray(z, dtype=float)
    if lam == 0:
        return np.exp(z)
    if lam == 0.5:
        return np.clip(z, 0, None) ** 2
    return z


def fuerzas_stl(z: pd.Series, s: int):
    stl = STL(z.values, period=s, robust=True).fit()
    var_r = np.var(stl.resid)
    f_tend = max(0.0, 1 - var_r / np.var(stl.trend + stl.resid))
    f_est = max(0.0, 1 - var_r / np.var(stl.seasonal + stl.resid))
    return stl, f_tend, f_est


def phillips_perron(x, regresion: str = "c", rezagos: int | None = None) -> tuple[float, float, int]:
    """Prueba de Phillips y Perron (1988), estadístico Z-tau. Parte de la regresión de Dickey-Fuller
    sin rezagos y corrige el estadístico t de forma no paramétrica (varianza de largo plazo de
    Newey-West con kernel de Bartlett) por autocorrelación y heterocedasticidad del error.
    regresion: "n" sin constante, "c" con constante, "ct" con constante y tendencia (como type =
    "none", "drift", "trend" de urca). Rezagos por defecto: lags = "short" de ur.pp,
    trunc(4 (T/100)^(1/4)). Z-tau tiene la misma distribución asintótica que el tau de Dickey-
    Fuller, así que el p-valor es el de MacKinnon (1994). Devuelve (Z-tau, p-valor, rezagos)."""
    v = np.asarray(x, float)
    T = len(v) - 1
    l = int(4 * (T / 100) ** 0.25) if rezagos is None else rezagos
    yt, y1 = v[1:], v[:-1]
    cols = [y1] + ([np.ones(T)] if regresion in ("c", "ct") else []) + ([np.arange(1.0, T + 1)] if regresion == "ct" else [])
    M = np.column_stack(cols)
    b = np.linalg.lstsq(M, yt, rcond=None)[0]
    u = yt - M @ b
    s2 = u @ u / (T - M.shape[1])
    ee = np.sqrt(s2 * np.linalg.inv(M.T @ M)[0, 0])
    t = (b[0] - 1) / ee
    g0 = u @ u / T
    lam2 = g0 + 2 * sum((1 - j / (l + 1)) * (u[j:] @ u[:-j]) / T for j in range(1, l + 1))
    z_tau = np.sqrt(g0 / lam2) * t - 0.5 * (lam2 - g0) / np.sqrt(lam2) * T * ee / np.sqrt(s2)
    return float(z_tau), float(mackinnonp(z_tau, regression=regresion, N=1)), l


def prueba_adf(x, regresion: str = "c", max_rezago: int = 12) -> tuple[float, float, int]:
    """Dickey-Fuller aumentada: hasta max_rezago rezagos de la diferencia (12 en una serie mensual)
    y el número elegido por BIC, como ur.df(..., lags = 12, selectlags = "BIC") del curso.
    Devuelve (tau, p-valor de MacKinnon, rezagos usados)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = adfuller(np.asarray(x, float), maxlag=max_rezago, regression=regresion, autolag="BIC")
    return float(r[0]), float(r[1]), int(r[2])


def pruebas_estacionariedad(x: np.ndarray, s: int = 12) -> dict:
    """Raíz unitaria con constante: ADF y Phillips-Perron (H0: raíz unitaria) al 1 %, y KPSS
    (H0: estacionaria) como complemento. Se considera estacionaria si ADF y PP rechazan la raíz
    unitaria al 1 % (Dávila, 2026, "7 ST - Validación"; Enders, 2015, cap. 4)."""
    adf = prueba_adf(x, "c", s)
    pp = phillips_perron(x, "c")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kp = kpss(x, regression="c", nlags="auto")
    return {"adf_estadistico": adf[0], "adf_p": adf[1], "adf_rezagos": adf[2],
            "pp_estadistico": pp[0], "pp_p": pp[1], "pp_rezagos": pp[2],
            "kpss_estadistico": kp[0], "kpss_p": kp[1],
            "estacionaria": bool(adf[1] < ALFA_RAIZ and pp[1] < ALFA_RAIZ)}


def tabla_raiz(serie: str, p: dict) -> list[dict]:
    """Filas de la hoja raiz_unitaria para una serie probada."""
    def concl(pv, h0_raiz):
        if h0_raiz:
            return "Se rechaza la raíz unitaria (estacionaria)" if pv < ALFA_RAIZ else "No se rechaza la raíz unitaria"
        return "No se rechaza la estacionariedad" if pv > 0.05 else "Se rechaza la estacionariedad"
    return [
        {"serie": serie, "prueba": f"Dickey-Fuller aumentada (constante, {p['adf_rezagos']} rezagos por BIC)",
         "hipotesis_nula": "Raíz unitaria", "estadistico": p["adf_estadistico"], "p_valor": p["adf_p"],
         "nivel": ALFA_RAIZ, "conclusion": concl(p["adf_p"], True)},
        {"serie": serie, "prueba": f"Phillips-Perron Z-tau (constante, {p['pp_rezagos']} rezagos)",
         "hipotesis_nula": "Raíz unitaria", "estadistico": p["pp_estadistico"], "p_valor": p["pp_p"],
         "nivel": ALFA_RAIZ, "conclusion": concl(p["pp_p"], True)},
        {"serie": serie, "prueba": "KPSS (constante)", "hipotesis_nula": "Estacionaria",
         "estadistico": p["kpss_estadistico"], "p_valor": p["kpss_p"], "nivel": 0.05,
         "conclusion": concl(p["kpss_p"], False)},
    ]


# ----------------------------------------------------------------------------
# 5-6. Modelos
# ----------------------------------------------------------------------------

def _con_constante(exog, orden, estacional):
    """Sin diferencias, la constante entra como una columna más de la regresión: así estima la
    media del proceso (regresión con errores ARMA). Con trend = "c" de SARIMAX la constante es
    c = media x (1 - suma de los AR) y, con la serie en logaritmos (nivel ~10), la optimización
    no convergía y descartaba los modelos sin diferencia."""
    if orden[1] + estacional[1] == 0:
        return np.column_stack([np.ones(len(exog)), exog])
    return exog


def _ajustar(z, exog, orden, estacional, robusto=False, inicio=None, maxiter=200):
    d, D = orden[1], estacional[1]
    tendencia = "c" if d + D == 1 else "n"     # con una diferencia: deriva; sin diferencias: en exog
    m = SARIMAX(z, exog=_con_constante(exog, orden, estacional), order=orden, seasonal_order=estacional,
                trend=tendencia, enforce_stationarity=True, enforce_invertibility=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.fit(start_params=inicio, disp=False, maxiter=maxiter, cov_type="robust" if robusto else "opg")


def _pronostico(res, h, exog):
    """Pronóstico de h periodos; agrega la columna de la constante si el modelo la usa."""
    if res.model.k_exog == exog.shape[1] + 1:
        exog = np.column_stack([np.ones(len(exog)), exog])
    return res.get_forecast(h, exog=exog)


def _paralelo(funcion, lista_args: list) -> list:
    """Aplica funcion a cada tupla de argumentos, en paralelo si hay varios núcleos (joblib, que
    viene con scikit-learn). Si el paralelo falla por cualquier motivo, se hace en serie."""
    if NUCLEOS > 1 and len(lista_args) >= 4:
        try:
            from joblib import Parallel, delayed
            return Parallel(n_jobs=NUCLEOS)(delayed(funcion)(*a) for a in lista_args)
        except Exception:
            pass
    return [funcion(*a) for a in lista_args]


def _candidato(z, X, orden, estacional, s, nombre):
    """Estima un candidato y devuelve su fila de evaluación (None si no converge)."""
    try:
        res = _ajustar(z, X, orden, estacional)
        return {"modelo": nombre, "orden": orden, "estacional": estacional, **_evaluar(res, s)}
    except Exception:
        return None


def _aicc(res) -> float:
    k = len(res.params)
    n = res.nobs - res.loglikelihood_burn
    return res.aic + 2 * k * (k + 1) / max(n - k - 1, 1)


def _gl_arma(res) -> int:
    """Parámetros ARMA estimados (p + q + P + Q): los grados de libertad que la prueba de Ljung-Box
    debe restar en los residuos de un modelo ajustado (Ljung y Box, 1978)."""
    return sum(1 for n in res.model.param_names if n.startswith(("ar.", "ma.")))


def _ljung(res, s) -> float:
    r = res.resid[res.loglikelihood_burn:]
    return float(acorr_ljungbox(r, lags=[2 * s], model_df=_gl_arma(res), return_df=True)["lb_pvalue"].iloc[0])


def errores(real, pron) -> dict:
    real, pron = np.asarray(real), np.asarray(pron)
    e = real - pron
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e**2)),
            "MAPE_%": np.mean(np.abs(e) / np.clip(real, 1, None)) * 100}


MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def matriz_exog(indice: pd.PeriodIndex, x: pd.Series, s: int, deterministica: bool):
    """Variables explicativas: intervención y, si la estacionalidad es determinística,
    un indicador por periodo del año (el primero es la referencia)."""
    cols, nombres = [x.reindex(indice).fillna(0).values], ["pandemia (intervención)"]
    if deterministica:
        per = indice.month if s == 12 else indice.quarter
        for k in range(2, s + 1):
            cols.append((per == k).astype(float))
            nombres.append(f"{MESES[k - 1]} frente a ene" if s == 12 else f"T{k} frente a T1")
    return np.column_stack(cols), nombres


def _evaluar(res, s) -> dict:
    """Lo que se exige a un candidato: AICc, Ljung-Box, significancia de cada coeficiente AR y MA
    (Dávila, 2026, "6 ST - Estimación e inferencia": H0 phi_i = 0 y theta_j = 0) y módulo de las
    raíces de los polinomios AR y MA (estacionariedad e invertibilidad)."""
    nombres = res.model.param_names
    idx = [i for i, k in enumerate(nombres) if k.startswith(("ar.", "ma."))]
    pv = np.asarray(res.pvalues)[idx]
    raices = np.concatenate([np.abs(np.atleast_1d(res.arroots)), np.abs(np.atleast_1d(res.maroots))])
    return {"AICc": _aicc(res), "ljung_box_p": _ljung(res, s), "n_parametros": len(res.params),
            "max_p_arma": float(np.nanmax(pv)) if len(pv) else 0.0,
            "min_raiz": float(raices.min()) if len(raices) else np.inf,
            "convergio": bool(res.mle_retvals.get("converged", True))}


def _rezagos(v) -> str:
    return ",".join(str(i) for i in v) if isinstance(v, (list, tuple)) else str(v)


def buscar_modelos(z_ent, X_ent, s, d, D, estacional=True):
    """Ajusta la rejilla de órdenes y devuelve los candidatos ordenados por AICc."""
    est = list(itertools.product(range(2), range(2))) if estacional else [(0, 0)]
    tareas = [(z_ent, X_ent, (p, d, q), (P, D, Q, s) if estacional else (0, 0, 0, 0), s,
               f"SARIMA({p},{d},{q})({P},{D},{Q}){s}" if estacional else f"ARIMA({p},{d},{q}) + efectos fijos por periodo")
              for p, q, (P, Q) in itertools.product(range(ORDEN_MAX + 1), range(ORDEN_MAX + 1), est)]
    filas = [f for f in _paralelo(_candidato, tareas) if f is not None]   # sin convergencia: se descartan
    return pd.DataFrame(filas).sort_values("AICc").reset_index(drop=True)


def subconjuntos_arma(z_ent, X_ent, s, d, max_terminos=SUBCONJ_MAX_TERMINOS, mejores=SUBCONJ_MEJORES):
    """ARMA por subconjuntos (Hannan y Rissanen, 1982), como armasubsets del paquete TSA que usa
    el curso (Cryer y Chan, 2008, sec. 6.5):
      1. Se ajusta un AR largo (orden r = 12 en series mensuales, 8 trimestrales) a la serie sin su
         parte determinística (constante, efectos fijos e intervención) para estimar las innovaciones.
      2. Se regresa la serie en sus rezagos 1..r y en los rezagos 1..r de las innovaciones
         estimadas, siempre con la parte determinística, y se evalúan por BIC todas las
         combinaciones de hasta max_terminos rezagos.
      3. Las mejores combinaciones se vuelven a estimar por máxima verosimilitud (fuera de esta
         función), con los demás coeficientes fijos en cero.
    Devuelve una lista de (rezagos AR, rezagos MA, BIC)."""
    r = 12 if s == 12 else 8
    w = np.diff(z_ent, d) if d else np.asarray(z_ent, float)
    F = np.column_stack([np.ones(len(w)), np.diff(X_ent, d, axis=0) if d else X_ent])
    e0 = w - F @ np.linalg.lstsq(F, w, rcond=None)[0]
    A = np.column_stack([e0[r - j:len(e0) - j] for j in range(1, r + 1)])
    eps = np.full(len(w), np.nan)
    eps[r:] = e0[r:] - A @ np.linalg.lstsq(A, e0[r:], rcond=None)[0]
    ini = 2 * r
    yy = w[ini:]
    Z = np.column_stack([w[ini - j:len(w) - j] for j in range(1, r + 1)]
                        + [eps[ini - j:len(w) - j] for j in range(1, r + 1)])
    Ff = F[ini:]
    # Frisch-Waugh: se quita la parte determinística una vez y cada subconjunto usa pocas columnas
    yr = yy - Ff @ np.linalg.lstsq(Ff, yy, rcond=None)[0]
    Zr = Z - Ff @ np.linalg.lstsq(Ff, Z, rcond=None)[0]
    m, kf = len(yy), np.linalg.matrix_rank(Ff)
    filas = [(m * np.log(yr @ yr / m) + kf * np.log(m), ())]
    for k in range(1, max_terminos + 1):
        for comb in itertools.combinations(range(2 * r), k):
            M = Zr[:, comb]
            e = yr - M @ np.linalg.lstsq(M, yr, rcond=None)[0]
            filas.append((m * np.log(e @ e / m) + (kf + k) * np.log(m), comb))
    filas.sort(key=lambda t: t[0])
    return [([j + 1 for j in c if j < r], [j - r + 1 for j in c if j >= r], b) for b, c in filas[:mejores]]


def buscar_subconjuntos(z_ent, X_ent, s, d) -> pd.DataFrame:
    """Vuelve a estimar por máxima verosimilitud las mejores combinaciones de subconjuntos."""
    tareas = [(z_ent, X_ent, (p if p else 0, d, q if q else 0), (0, 0, 0, 0), s,
               f"ARIMA(AR {_rezagos(p) or '-'}; d = {d}; MA {_rezagos(q) or '-'}) + efectos fijos por periodo")
              for p, q, _ in subconjuntos_arma(z_ent, X_ent, s, d)]
    return pd.DataFrame([f for f in _paralelo(_candidato, tareas) if f is not None])


def elegir(cand: pd.DataFrame) -> pd.Series:
    """Modelo elegido.
    1. Candidatos válidos: residuos sin autocorrelación (Ljung-Box p > 0,05), todos los
       coeficientes AR y MA significativos al 5 % (Dávila, 2026, "6 ST") y raíces con módulo
       mayor que RAIZ_MINIMA. Si ninguno cumple todo, se relaja en ese orden y queda anotado.
    2. Entre los válidos, los que están a 2 unidades o menos del menor AICc tienen un respaldo
       empírico equivalente (Burnham y Anderson, 2002, sec. 2.6); de ellos se toma el de menos
       parámetros (parsimonia de Box-Jenkins) y, si empatan, el de menor AICc."""
    lb = cand["ljung_box_p"] > 0.05
    raiz = (cand["min_raiz"] > RAIZ_MINIMA) & cand["convergio"]
    signif = cand["max_p_arma"] <= 0.05
    niveles = [("residuos sin autocorrelación, coeficientes significativos y raíces fuera del círculo unitario",
                lb & raiz & signif),
               ("residuos sin autocorrelación y raíces fuera del círculo unitario (algún coeficiente no significativo)",
                lb & raiz),
               ("residuos sin autocorrelación (raíces cerca del círculo unitario)", lb),
               ("ningún candidato deja residuos sin autocorrelación: menor AICc", lb | ~lb)]
    criterio, mascara = next((c, m) for c, m in niveles if m.any())
    base = cand[mascara]
    cerca = base[base["AICc"] <= base["AICc"].min() + 2]
    eleg = cerca.sort_values(["n_parametros", "AICc"]).iloc[0].copy()
    eleg["criterio_eleccion"] = criterio
    return eleg


def _theta_1(res) -> float:
    """1 + suma de los MA regulares: si es ~0, el polinomio MA tiene una raíz en 1 que cancela la
    diferencia regular (sobrediferenciación; Cryer y Chan, 2008, sec. 6.3)."""
    return 1 + sum(v for k, v in zip(res.model.param_names, res.params) if k.startswith("ma.L"))


def _coef(res, nombre):
    nombres = list(res.model.param_names)
    if nombre not in nombres:
        return np.nan, np.nan, np.nan
    i = nombres.index(nombre)
    ic = np.asarray(res.conf_int())[i]
    return float(res.params[i]), float(ic[0]), float(ic[1])


# ----------------------------------------------------------------------------
# Revisión: intervención, candidatos, comparación con origen móvil, atípicos y bootstrap
# ----------------------------------------------------------------------------

def _efecto_millones(beta, lam, nivel):
    return float(invertir(nivel + beta, lam) - invertir(nivel, lam))


def _valido(cand: pd.DataFrame) -> pd.Series:
    return (cand["ljung_box_p"] > 0.05) & (cand["min_raiz"] > RAIZ_MINIMA) & cand["convergio"] & (cand["max_p_arma"] <= 0.05)


def _efecto_candidato(z, X, orden, estacional, nombre, lam, nivel, aicc):
    try:
        res = _ajustar(z, X, orden, estacional, robusto=True, maxiter=500)
    except Exception:
        return None
    nombres = list(res.model.param_names)
    if "x1" not in nombres:          # la intervención es la primera columna de X (statsmodels: x1)
        return None
    i = nombres.index("x1")
    b = float(res.params[i]); li, ls = np.asarray(res.conf_int())[i]
    return {"modelo": nombre, "AICc_entrenamiento": aicc, "beta_intervencion": b,
            "efecto_millones_mes": _efecto_millones(b, lam, nivel),
            "efecto_ic95": f"{_efecto_millones(li, lam, nivel):,.0f} a {_efecto_millones(ls, lam, nivel):,.0f}",
            "efecto_%": (np.exp(b) - 1) * 100 if lam == 0 else np.nan,
            "p_valor": float(res.pvalues[i])}


def paso_candidatos_intervencion(sr: "Serie", desc: "Descripcion", ident: "Identificacion") -> pd.DataFrame:
    """Efecto de la intervención en todos los candidatos válidos (residuos blancos, coeficientes
    significativos, raíces fuera del círculo unitario), estimado con toda la serie y errores
    robustos. Muestra si la conclusión sobre la pandemia depende del modelo elegido."""
    cand = ident.cand[_valido(ident.cand)].copy()
    if cand.empty:
        cand = ident.cand.head(10).copy()
    cand = cand.sort_values("AICc").head(30)
    z, X, lam = desc.z.values, ident.X, desc.lam
    nivel = float(np.mean(z))
    tareas = [(z, X, f["orden"], f["estacional"], f["modelo"], lam, nivel, f["AICc"]) for _, f in cand.iterrows()]
    filas = [f for f in _paralelo(_efecto_candidato, tareas) if f is not None]
    t = pd.DataFrame(filas)
    if t.empty:
        return t
    t = t.merge(cand[["modelo", "ljung_box_p", "n_parametros"]], on="modelo")
    t["dentro_de_2_AICc"] = np.where(t["AICc_entrenamiento"] <= t["AICc_entrenamiento"].min() + 2, "Sí", "")
    t["elegido"] = np.where(t["modelo"] == ident.eleg["modelo"], "Sí", "")
    return t.sort_values("AICc_entrenamiento").reset_index(drop=True)


def entrada_transferencia(x: np.ndarray, delta: float) -> np.ndarray:
    """Entrada filtrada por omega / (1 - delta B) (Box y Tiao, 1975): x*_t = x_t + delta x*_{t-1}.
    delta = 0 es el escalón; delta cerca de 1, un efecto que se acumula y se disipa despacio."""
    out = np.zeros(len(x))
    for t in range(len(x)):
        out[t] = x[t] + (delta * out[t - 1] if t else 0)
    return out


def paso_transferencia(sr: "Serie", desc: "Descripcion", ident: "Identificacion",
                       deltas=np.round(np.arange(0, 0.95, 0.1), 1)) -> tuple[pd.DataFrame, dict]:
    """Función de transferencia de primer orden para la intervención: omega / (1 - delta B) aplicado
    al indicador abril-agosto de 2020. delta se elige por máxima verosimilitud de perfil. El efecto
    total (suma en el tiempo, en log) es omega * suma(x*). Se compara con el escalón (delta = 0)."""
    z, X, lam, eleg = desc.z.values, ident.X, desc.lam, ident.eleg
    x = sr.x.values
    filas, ajustes = [], {}
    for dl in deltas:
        XX = X.copy()
        XX[:, 0] = entrada_transferencia(x, dl)
        try:
            res = _ajustar(z, XX, eleg["orden"], eleg["estacional"], robusto=True, maxiter=500)
        except Exception:
            continue
        nombres = list(res.model.param_names)
        i = nombres.index("x1")
        w = float(res.params[i])
        filas.append({"delta": dl, "log_verosimilitud": res.llf, "AICc": _aicc(res) + 2 * (dl > 0),
                      "omega": w, "p_valor_omega": float(res.pvalues[i]),
                      "efecto_inicial_%": (np.exp(w) - 1) * 100 if lam == 0 else np.nan,
                      "meses_hasta_disipar_90%": (np.log(0.1) / np.log(dl)) if dl > 0 else 0.0})
        ajustes[dl] = (res, XX[:, 0])
    t = pd.DataFrame(filas)
    mejor = float(t.loc[t["log_verosimilitud"].idxmax(), "delta"])
    t["elegido_por_verosimilitud"] = np.where(t["delta"] == mejor, "Sí", "")
    # razón de verosimilitudes del delta elegido frente al escalón (1 gl)
    lr = 2 * (t["log_verosimilitud"].max() - t.loc[t["delta"] == 0, "log_verosimilitud"].iloc[0])
    info = {"delta": mejor, "lr": lr, "p_lr": float(stats.chi2.sf(lr, 1)),
            "escalon_aicc": float(t.loc[t["delta"] == 0, "AICc"].iloc[0]),
            "mejor_aicc": float(t.loc[t["delta"] == mejor, "AICc"].iloc[0])}
    return t, info


def _hw_pronostico(z_ent, s, h, lam):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hw = ExponentialSmoothing(z_ent, trend="add", damped_trend=True, seasonal="add", seasonal_periods=s).fit()
    return invertir(hw.forecast(h), lam)


def _origen(z, X, y, orden, estacional, t, h, s, lam):
    try:
        r = _ajustar(z[:t], X[:t], orden, estacional, maxiter=300)
        f = _pronostico(r, h, X[t:t + h])
        m = media_original(f.predicted_mean, f.var_pred_mean, lam)
        hw = _hw_pronostico(z[:t], s, h, lam)
        return t, np.asarray(y[t:t + h]), np.asarray(m), np.asarray(hw)
    except Exception:
        return None


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float]:
    """Prueba de Diebold y Mariano (1995) con la corrección de muestra pequeña de Harvey, Leybourne y
    Newbold (1997), sobre la pérdida cuadrática. H0: igual precisión. d = e1^2 - e2^2; varianza de
    largo plazo con h - 1 autocovarianzas; estadístico con t de n - 1 gl."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    dm = d.mean()
    gam = [np.mean((d[k:] - dm) * (d[:n - k] - dm)) for k in range(h)]
    v = (gam[0] + 2 * sum(gam[1:])) / n
    if v <= 0:
        return np.nan, np.nan
    est = dm / np.sqrt(v) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(est), float(2 * stats.t.sf(abs(est), n - 1))


def paso_origen_movil(sr: "Serie", desc: "Descripcion", ident: "Identificacion", origenes: int = 24) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validación con origen móvil (ventana creciente; Hyndman y Athanasopoulos, 2021, sec. 5.10):
    para cada uno de los últimos `origenes` puntos de partida se reestima el modelo y Holt-Winters
    con los datos hasta ese mes y se pronostican 12 meses. Errores por horizonte y prueba de
    Diebold-Mariano a 1, 6 y 12 meses."""
    y, z, X, s, lam, eleg = sr.y.values, desc.z.values, ident.X, sr.s, desc.lam, ident.eleg
    n, h = len(z), s
    ts = list(range(n - h - origenes + 1, n - h + 1))
    res = [r for r in _paralelo(_origen, [(z, X, y, eleg["orden"], eleg["estacional"], t, h, s, lam) for t in ts]) if r]
    E1 = np.array([r[1] - r[2] for r in res]); E2 = np.array([r[1] - r[3] for r in res])
    OBS = np.array([r[1] for r in res])
    filas = []
    for k in range(h):
        filas.append({"horizonte_meses": k + 1, "origenes": len(res),
                      "MAPE_modelo_%": float(np.mean(np.abs(E1[:, k]) / np.clip(OBS[:, k], 1, None)) * 100),
                      "MAPE_holt_winters_%": float(np.mean(np.abs(E2[:, k]) / np.clip(OBS[:, k], 1, None)) * 100)})
    porh = pd.DataFrame(filas)
    dm = []
    for k in (1, 6, 12):
        est, p = diebold_mariano(E1[:, k - 1], E2[:, k - 1], k)
        dm.append({"horizonte_meses": k, "estadistico_DM_HLN": est, "p_valor": p,
                   "RMSE_modelo": float(np.sqrt(np.mean(E1[:, k - 1] ** 2))),
                   "RMSE_holt_winters": float(np.sqrt(np.mean(E2[:, k - 1] ** 2)))})
    dm = pd.DataFrame(dm)
    dm["conclusion_5pct"] = np.where(dm["p_valor"] < 0.05, "Precisión distinta", "Sin diferencia significativa")
    porh.attrs["origenes"] = (str(sr.y.index[ts[0] - 1]), str(sr.y.index[ts[-1] - 1]))
    return porh, dm


def paso_atipicos(sr: "Serie", desc: "Descripcion", ident: "Identificacion", final: "ModeloFinal",
                  umbral: float = 3.0) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Atípicos aditivos (AO; Chen y Liu, 1993): meses con residuo estandarizado mayor que `umbral`
    en valor absoluto. Se agrega una variable indicadora por cada uno, se reestima y se repite la
    validación de supuestos. Es un análisis de sensibilidad: muestra si la falta de normalidad u
    homocedasticidad se debe a unos pocos meses y si cambia el efecto de la intervención."""
    s, z, lam, eleg, X = sr.s, desc.z.values, desc.lam, ident.eleg, ident.X
    r = pd.Series(final.res.resid, index=sr.y.index).iloc[final.res.loglikelihood_burn:]
    zr = (r - r.mean()) / r.std()
    meses = zr[zr.abs() > umbral].index
    filas = [{"periodo": str(p), "residuo_estandarizado": float(zr[p]), "valor_observado_millones": float(sr.y[p])}
             for p in meses]
    if not len(meses):
        return pd.DataFrame(filas), pd.DataFrame(), {}
    XX = np.column_stack([X] + [(sr.y.index == p).astype(float) for p in meses])
    res = _ajustar(z, XX, eleg["orden"], eleg["estacional"], robusto=True, maxiter=500)
    rr = res.resid[res.loglikelihood_burn:]
    fin_interv = int(np.flatnonzero(sr.x.values)[-1]) + 1 if sr.x.values.any() else 0
    inicio = max(3 * s, len(res.params) + s, fin_interv + 1)
    cus = cusumsq(z, XX, eleg["orden"], eleg["estacional"], res.params, inicio)
    diag = diagnostico_residuos(rr, s, _gl_arma(res), cus)
    nombres = list(res.model.param_names)
    i = nombres.index("x1")
    b, (li, ls) = float(res.params[i]), np.asarray(res.conf_int())[i]
    nivel = float(np.mean(z))
    info = {"efecto": _efecto_millones(b, lam, nivel), "efecto_inf": _efecto_millones(li, lam, nivel),
            "efecto_sup": _efecto_millones(ls, lam, nivel), "p": float(res.pvalues[i]),
            "efecto_%": (np.exp(b) - 1) * 100 if lam == 0 else np.nan, "n_atipicos": len(meses)}
    return pd.DataFrame(filas), diag, info


def pronostico_bootstrap(sr: "Serie", desc: "Descripcion", ident: "Identificacion", final: "ModeloFinal",
                         B: int = 1000, semilla: int = 2026) -> pd.DataFrame:
    """Intervalos de pronóstico por bootstrap de residuos (Hyndman y Athanasopoulos, 2021, sec. 5.5):
    se simulan B trayectorias futuras del modelo final con innovaciones remuestreadas de sus
    residuos; los cuantiles 2,5 % y 97,5 % (y 10 % y 90 %) de las trayectorias, en la escala
    original, dan intervalos que no suponen normalidad."""
    y, s, lam, res = sr.y, sr.s, desc.lam, final.res
    futuro = pd.period_range(y.index[-1] + 1, periods=s, freq=y.index.freq)
    Xf, _ = matriz_exog(futuro, pd.Series(0.0, index=futuro), s, ident.deterministica)
    if res.model.k_exog == Xf.shape[1] + 1:
        Xf = np.column_stack([np.ones(len(Xf)), Xf])
    r = np.asarray(res.resid[res.loglikelihood_burn:])
    r = r - r.mean()
    rng = np.random.default_rng(semilla)
    tray = np.empty((B, s))
    for b in range(B):
        innov = rng.choice(r, size=s, replace=True)
        sim = res.simulate(s, anchor="end", exog=Xf, measurement_shocks=np.zeros(s), state_shocks=innov[:, None])
        tray[b] = invertir(np.asarray(sim).ravel(), lam)
    q = np.quantile(tray, [0.025, 0.10, 0.5, 0.90, 0.975], axis=0)
    return pd.DataFrame({"media_bootstrap": tray.mean(axis=0), "li_95_bootstrap": q[0], "li_80_bootstrap": q[1],
                         "ls_80_bootstrap": q[3], "ls_95_bootstrap": q[4]}, index=futuro).clip(lower=0)


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def _fechas(indice):
    return indice.to_timestamp()


def _estilo():
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})   # 300 ppp: calidad de impresión


def fig_serie(y: pd.Series, x: pd.Series, unidad_valor: str = ""):
    """Serie observada con el periodo de la intervención sombreado."""
    _estilo()
    t = _fechas(y.index)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(t, y.values, color="#1f4e79", lw=1.3)
    sombra = x[x == 1].index
    if len(sombra):
        ax.axvspan(_fechas(sombra).min(), _fechas(sombra).max() + pd.offsets.MonthEnd(1),
                   color="#c00000", alpha=0.12, label="Aislamiento obligatorio 2020")
        ax.legend(loc="upper left", frameon=False)
    ax.set_title("Valor ejecutado de los proyectos de extensión" + (f" ({unidad_valor})" if unidad_valor else ""))
    ax.set_ylabel("Millones de pesos")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_stl(desc: "Descripcion", y: pd.Series):
    """Descomposición STL de la serie transformada: tendencia, estacionalidad y residuo."""
    _estilo()
    t = _fechas(y.index)
    stl = desc.stl
    fig, axs = plt.subplots(4, 1, figsize=(9, 6.5), sharex=True)
    for a, v, n in zip(axs, [stl.observed, stl.trend, stl.seasonal, stl.resid],
                       ["Serie transformada", "Tendencia", "Estacionalidad", "Residuo"]):
        a.plot(t, v, color="#1f4e79", lw=1)
        a.set_ylabel(n, fontsize=8)
        a.grid(alpha=0.3)
    axs[0].set_title(f"Descomposición STL (transformación lambda = {desc.lam:g})")
    fig.tight_layout()
    return fig


def fig_fac(ident: "Identificacion", s: int):
    """FAC y FACP de la serie con las diferencias elegidas en la identificación."""
    _estilo()
    z = ident.z_dif
    fig, axs = plt.subplots(2, 1, figsize=(9, 5.4))
    rez = min(4 * s, len(z) // 2 - 1)          # hasta el rezago 48 en series mensuales, como el curso
    plot_acf(z, lags=rez, ax=axs[0], title=f"FAC - {ident.nombre_dif}")
    plot_pacf(z, lags=rez, ax=axs[1], method="ywm", title=f"FACP - {ident.nombre_dif}")
    fig.tight_layout()
    return fig


def fig_residuos(final: "ModeloFinal", s: int):
    """Residuos del modelo final: serie, FAC y gráfico QQ normal."""
    _estilo()
    r = final.res.resid[final.res.loglikelihood_burn:]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1))
    axs[0].plot(r, color="#1f4e79", lw=0.9); axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_title("Residuos")
    plot_acf(r, lags=min(4 * s, len(r) // 2 - 1), ax=axs[1], title="FAC de residuos")
    stats.probplot(r, dist="norm", plot=axs[2]); axs[2].set_title("QQ normal")
    axs[2].set_xlabel("Cuantiles teóricos"); axs[2].set_ylabel("Residuos ordenados")
    fig.tight_layout()
    return fig


def fig_media_varianza(y: pd.Series, lam: float, grupos: int = 12):
    """Proporcionalidad media-varianza, como en el código del curso: media y desviación estándar
    acumuladas en ventanas crecientes (1/12, 2/12, ... de la serie). Si la desviación crece con la
    media en la serie original y deja de hacerlo en la transformada, la transformación estabiliza
    la varianza."""
    _estilo()
    v = y.values
    cortes = np.linspace(len(v) / grupos, len(v), grupos).round().astype(int)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, serie, tit in [(axs[0], v, "Serie original"), (axs[1], transformar(v, lam), "Serie transformada")]:
        mu = [serie[:k].mean() for k in cortes]
        de = [serie[:k].std(ddof=1) for k in cortes]
        ax.plot(mu, de, "o-", color="#1f4e79", ms=4, lw=1)
        ax.set_xlabel("Media acumulada"); ax.set_ylabel("Desviación estándar acumulada")
        ax.set_title(tit); ax.grid(alpha=0.3)
    fig.suptitle("Proporcionalidad entre media y dispersión (ventanas crecientes)", fontsize=9)
    fig.tight_layout()
    return fig


def fig_subseries(z: pd.Series, s: int):
    """Subseries por periodo del año (como monthplot): los valores de cada mes a lo largo de los
    años y su media. Medias distintas y estables entre meses indican estacionalidad determinística."""
    _estilo()
    etiquetas = MESES if s == 12 else ["T1", "T2", "T3", "T4"]
    per = z.index.month if s == 12 else z.index.quarter
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for k in range(1, s + 1):
        v = z[per == k].values
        xs = k - 0.35 + 0.7 * np.arange(len(v)) / max(len(v) - 1, 1)
        ax.plot(xs, v, color="#1f4e79", lw=0.9)
        ax.hlines(v.mean(), k - 0.4, k + 0.4, color="#c00000", lw=1.6)
    ax.set_xticks(range(1, s + 1), etiquetas)
    ax.set_ylabel("Serie transformada")
    ax.set_title("Subseries por periodo del año (línea roja: media del periodo)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_supuestos(sr: "Serie", desc: "Descripcion", final: "ModeloFinal"):
    """Validación gráfica de supuestos: histograma con curva normal, residuo contra residuo
    rezagado, carta CUSUMSQ con límites Monte Carlo y serie observada contra ajustada."""
    _estilo()
    res = final.res
    r = res.resid[res.loglikelihood_burn:]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.4))
    ax = axs[0, 0]
    ax.hist(r, bins=15, density=True, color="#9dc3e6", edgecolor="white")
    g = np.linspace(r.min(), r.max(), 200)
    ax.plot(g, stats.norm.pdf(g, r.mean(), r.std(ddof=1)), color="#c00000", lw=1.3)
    ax.set_title("Normalidad: histograma y curva normal"); ax.set_xlabel("Residuo")
    ax = axs[0, 1]
    ax.scatter(r[:-1], r[1:], s=10, color="#1f4e79")
    ax.set_title(f"No autocorrelación: residuo t frente a t-1 (r = {np.corrcoef(r[:-1], r[1:])[0, 1]:.2f})")
    ax.set_xlabel("Residuo t-1"); ax.set_ylabel("Residuo t"); ax.grid(alpha=0.3)
    ax = axs[1, 0]
    c = final.cusum
    t = np.arange(1, len(c["valores"]) + 1)
    ax.plot(t, c["valores"], color="#1f4e79", lw=1.2, label="CUSUMSQ")
    ax.plot(t, c["esperado"], color="k", lw=0.8, ls=":", label="Esperado")
    ax.plot(t, np.clip(c["esperado"] + c["critico"], 0, 1), color="#c00000", lw=0.9, ls="--", label="Límites 5 %")
    ax.plot(t, np.clip(c["esperado"] - c["critico"], 0, 1), color="#c00000", lw=0.9, ls="--")
    ax.set_ylim(0, 1); ax.set_title("Homocedasticidad: carta CUSUMSQ"); ax.set_xlabel("Residuo recursivo")
    ax.legend(frameon=False, fontsize=7); ax.grid(alpha=0.3)
    ax = axs[1, 1]
    b = res.loglikelihood_burn
    tt = _fechas(sr.y.index)[b:]
    ax.plot(tt, sr.y.values[b:], color="#1f4e79", lw=1.1, label="Observado")
    ax.plot(tt, invertir(res.fittedvalues[b:], desc.lam), color="#ed7d31", lw=1.1, ls="--", label="Ajustado")
    ax.set_title("Observado y ajustado (un paso adelante)"); ax.set_ylabel("Millones de pesos")
    ax.legend(frameon=False, fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_sedes(por_sede: pd.DataFrame, unidad_valor: str):
    """Valor ejecutado mensual de cada sede (un panel por sede, escala propia). Solo se grafica:
    el modelo Box-Jenkins se ajusta a la serie nacional o a la de la sede elegida con --sede."""
    _estilo()
    orden = por_sede.sum().sort_values(ascending=False).index
    n = len(orden)
    cols = 3
    filas = int(np.ceil(n / cols))
    fig, axs = plt.subplots(filas, cols, figsize=(10, 2.1 * filas), sharex=True)
    axs = np.atleast_1d(axs).ravel()
    t = _fechas(por_sede.index)
    for ax, sede in zip(axs, orden):
        ax.plot(t, por_sede[sede].values, color="#1f4e79", lw=0.9)
        ax.set_title(f"{sede} ({_miles(por_sede[sede].mean())} millones/mes en promedio)", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    for ax in axs[n:]:
        ax.axis("off")
    fig.suptitle(f"Valor ejecutado mensual por sede (millones de {unidad_valor})", fontsize=9)
    fig.tight_layout()
    return fig


def fig_pronostico(y: pd.Series, val: "Validacion", pron: pd.DataFrame):
    """Serie observada, pronóstico de validación (último año) y pronóstico con intervalos."""
    _estilo()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(_fechas(y.index), y.values, color="#1f4e79", lw=1.2, label="Observado")
    ax.plot(_fechas(val.tabla.index), val.tabla["pronostico_validacion"], color="#ed7d31", lw=1.2, ls="--",
            label="Pronóstico de validación")
    tp = _fechas(pron.index)
    ax.plot(tp, pron["pronostico"], color="#c00000", lw=1.4, label="Pronóstico")
    ax.fill_between(tp, pron["li_95"], pron["ls_95"], color="#c00000", alpha=0.12, label="IC 95 %")
    ax.fill_between(tp, pron["li_80"], pron["ls_80"], color="#c00000", alpha=0.2, label="IC 80 %")
    ax.set_title("Validación y pronóstico")
    ax.set_ylabel("Millones de pesos constantes"); ax.grid(alpha=0.3); ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def _guardar(fig, ruta: Path) -> Path:
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


# ----------------------------------------------------------------------------
# Ejecución por pasos (los mismos que usa el cuaderno notebooks/M6_series.py)
# ----------------------------------------------------------------------------

@dataclass
class Serie:
    y: pd.Series       # valor ejecutado por periodo (millones de pesos constantes)
    x: pd.Series       # intervención (1 en el aislamiento de 2020)
    s: int             # periodos por año (12 o 4)
    frecuencia: str
    info: dict = field(default_factory=dict)   # nominal, IPC, unidad, valor por sede, conteos


@dataclass
class Descripcion:
    lam_mv: float      # lambda de Box-Cox por máxima verosimilitud
    lam: float         # lambda usado (redondeado a 0, 0,5 o 1)
    z: pd.Series       # serie transformada
    stl: object
    f_tend: float
    f_est: float
    kw_p: float        # Kruskal-Wallis entre periodos del año


@dataclass
class Identificacion:
    ruta: pd.DataFrame
    eleg: pd.Series
    cand: pd.DataFrame
    X: np.ndarray
    nombres_x: list
    D: int
    d: int
    deterministica: bool
    z_dif: pd.Series
    nombre_dif: str
    ent: np.ndarray    # máscara de entrenamiento (todo menos el último año)
    raiz: pd.DataFrame = field(default_factory=pd.DataFrame)   # pruebas de raíz unitaria


@dataclass
class Validacion:
    tabla: pd.DataFrame        # observado y pronóstico del último año
    comparacion: pd.DataFrame  # errores frente a modelos de referencia


@dataclass
class ModeloFinal:
    res: object
    coef: pd.DataFrame
    diagnostico: pd.DataFrame
    efecto: dict               # efecto de la intervención en millones de pesos por periodo
    cusum: dict = field(default_factory=dict)   # carta CUSUMSQ


def paso_serie(d: DatosIntegrados) -> Serie:
    """1. Construcción de la serie y de la variable de intervención."""
    y, s, frecuencia, info = construir_serie(d)
    return Serie(y, variable_intervencion(y.index), s, frecuencia, info)


def paso_descripcion(sr: Serie) -> Descripcion:
    """2-3. Transformación de Box-Cox, descomposición STL y prueba de estacionalidad."""
    y, s = sr.y, sr.s
    lam_mv, lam = elegir_transformacion(y)
    z = pd.Series(transformar(y, lam), index=y.index)
    stl, f_tend, f_est = fuerzas_stl(z, s)
    sin_tend = pd.Series(stl.observed - stl.trend, index=y.index)
    grupos = [g.values for _, g in sin_tend.groupby(y.index.month if s == 12 else y.index.quarter)]
    return Descripcion(lam_mv, lam, z, stl, f_tend, f_est, stats.kruskal(*grupos).pvalue)


def paso_identificacion(sr: Serie, desc: Descripcion, cache: Path | None = None) -> Identificacion:
    """Identificación con caché en disco: si la serie y el código de este módulo no cambiaron, se
    reutiliza el resultado anterior (la búsqueda de modelos es la parte lenta). La llave incluye
    los datos y el texto de este archivo, así que cualquier cambio vuelve a calcular."""
    if cache is None:
        return _identificar(sr, desc)
    h = hashlib.sha256()
    for v in (desc.z.values, sr.x.values, np.array([sr.s, desc.f_est])):
        h.update(np.ascontiguousarray(v, dtype=float).tobytes())
    h.update(Path(__file__).read_bytes())
    ruta = Path(cache) / f"m6_identificacion_{h.hexdigest()[:16]}.pkl"
    if ruta.exists():
        try:
            with open(ruta, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    ident = _identificar(sr, desc)
    try:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta, "wb") as f:
            pickle.dump(ident, f)
    except Exception:
        pass
    return ident


def _identificar(sr: Serie, desc: Descripcion) -> Identificacion:
    """4-5. Ciclo de Box-Jenkins: diferenciación, identificación, estimación y diagnóstico.
      - D inicial por fuerza estacional STL (> 0,64, como nsdiffs); d por ADF y Phillips-Perron al 1 %.
      - Elección entre modelos con residuos blancos: el más simple a 2 unidades o menos del menor
        AICc (función elegir).
      - Si sin D el AR estacional tiene IC que incluye 1: raíz unitaria estacional -> D = 1.
      - Si con D el MA estacional tiene IC que incluye -1: sobrediferenciación; la diferencia
        estacional y el MA se cancelan, lo que indica estacionalidad determinística -> se modela
        con un efecto fijo por periodo del año y errores ARMA."""
    y, x, s, z, f_est = sr.y, sr.x, sr.s, desc.z, desc.f_est
    ent = y.index < y.index[-s]
    ruta, raiz = [], []

    def diferencias(serie, D, etiqueta):
        """d por raíz unitaria (ADF y PP al 1 %) sobre la serie con la diferencia estacional D."""
        zd = serie.diff(s).dropna() if D else serie
        p_niv = pruebas_estacionariedad(zd.values, s)
        raiz.extend(tabla_raiz(etiqueta, p_niv))
        d_ = 0 if p_niv["estacionaria"] else 1
        if d_:
            raiz.extend(tabla_raiz(etiqueta + " con diferencia regular", pruebas_estacionariedad(zd.diff().dropna().values, s)))
        return d_, (zd.diff().dropna() if d_ else zd), p_niv

    def texto_raiz(p):
        return (f"ADF p = {p['adf_p']:.3f}, Phillips-Perron p = {p['pp_p']:.3f} (raíz unitaria al 1 %), "
                f"KPSS p = {p['kpss_p']:.3f}")

    def ajustar_ent(eleg, X):
        return _ajustar(z[ent].values, X[ent], eleg["orden"], eleg["estacional"])

    deterministica = False
    # Umbral de nsdiffs (paquete forecast de R, prueba "seas"): diferencia estacional si la fuerza
    # estacional de Wang, Smith y Hyndman (2006) supera 0,64, valor que minimizó el MASE de
    # auto.arima en las competencias M3 y M4 (documentación de forecast::nsdiffs).
    D = 1 if f_est > 0.64 else 0
    X, nombres_x = matriz_exog(y.index, x, s, False)
    d_, z_dif, p_niv = diferencias(z, D, "serie transformada" + (" con diferencia estacional" if D else ""))
    cand = buscar_modelos(z[ent].values, X[ent], s, d_, D)
    eleg = elegir(cand)
    ruta.append({"paso": 1, "especificacion": f"D = {D}, d = {d_}", "modelo_elegido": eleg["modelo"],
                 "criterio": f"Fuerza estacional STL = {f_est:.2f} (umbral 0,64 de nsdiffs; Wang, Smith y Hyndman, 2006); {texto_raiz(p_niv)}"})
    if D == 0 and eleg["estacional"][0] > 0:
        sar, li, ls = _coef(ajustar_ent(eleg, X), "ar.S.L%d" % s)
        ruta[-1]["resultado"] = f"AR estacional = {sar:.2f} (IC 95 %: {li:.2f} a {ls:.2f})"
        if ls >= 1:
            ruta[-1]["resultado"] += ": el IC incluye 1, raíz unitaria estacional"
            D = 1
            d_, z_dif, p_niv = diferencias(z, D, "serie transformada con diferencia estacional")
            cand = buscar_modelos(z[ent].values, X[ent], s, d_, D)
            eleg = elegir(cand)
            ruta.append({"paso": 2, "especificacion": f"D = {D}, d = {d_}", "modelo_elegido": eleg["modelo"],
                         "criterio": f"Se aplica la diferencia estacional y se repite la identificación; {texto_raiz(p_niv)}"})
    if D == 1 and eleg["estacional"][2] > 0:
        sma, li, ls = _coef(ajustar_ent(eleg, X), "ma.S.L%d" % s)
        ruta[-1]["resultado"] = f"MA estacional = {sma:.2f} (IC 95 %: {li:.2f} a {ls:.2f})"
        if li <= -1 or sma < -0.9:
            ruta[-1]["resultado"] += ": se cancela con la diferencia estacional (sobrediferenciación)"
            deterministica, D = True, 0
            X, nombres_x = matriz_exog(y.index, x, s, True)
            # La raíz unitaria se prueba sobre la serie sin su parte determinística (un nivel por
            # periodo del año e intervención): un patrón estacional fijo sin quitar distorsiona ADF y PP.
            F = np.column_stack([np.ones(len(z)), X])
            sin_det = pd.Series(z.values - F @ np.linalg.lstsq(F, z.values, rcond=None)[0] + z.mean(), index=z.index)
            d_, z_dif, p_niv = diferencias(sin_det, 0, "serie transformada sin efectos fijos por periodo ni intervención")
            cand = pd.concat([buscar_modelos(z[ent].values, X[ent], s, d_, D, estacional=False),
                              buscar_subconjuntos(z[ent].values, X[ent], s, d_)], ignore_index=True)
            cand = cand.drop_duplicates("modelo").sort_values("AICc").reset_index(drop=True)
            eleg = elegir(cand)
            ruta.append({"paso": len(ruta) + 1, "especificacion": f"efectos fijos por periodo, d = {d_}",
                         "modelo_elegido": eleg["modelo"],
                         "criterio": "Estacionalidad determinística: un nivel propio para cada periodo del año; "
                                     f"{texto_raiz(p_niv)}; candidatos de la rejilla y ARMA por subconjuntos"})
    # Sobrediferenciación regular: si el candidato de menor AICc con d = 1 tiene 1 + suma MA ~ 0,
    # el MA cancela la diferencia (Cryer y Chan, 2008, sec. 6.3): se vuelve a d = 0.
    if d_ == 1:
        mejor = cand[cand["ljung_box_p"] > 0.05].head(1)
        mejor = mejor if len(mejor) else cand.head(1)
        t1 = _theta_1(ajustar_ent(mejor.iloc[0], X))
        if abs(t1) < 0.1:
            previo = ruta[-1].get("resultado")
            ruta[-1]["resultado"] = ((previo + ". " if previo else "") + f"1 + suma de los MA = {t1:.3f} en "
                                     f"{mejor.iloc[0]['modelo']}: el MA cancela la diferencia regular (sobrediferenciación)")
            d_ = 0
            z_dif = z_dif.cumsum() + z.iloc[0]
            cand = buscar_modelos(z[ent].values, X[ent], s, 0, D, estacional=not deterministica)
            if deterministica:
                cand = pd.concat([cand, buscar_subconjuntos(z[ent].values, X[ent], s, 0)], ignore_index=True)
                cand = cand.drop_duplicates("modelo").sort_values("AICc").reset_index(drop=True)
            eleg = elegir(cand)
            ruta.append({"paso": len(ruta) + 1, "especificacion": "d = 0", "modelo_elegido": eleg["modelo"],
                         "criterio": "Sin diferencia regular por sobrediferenciación"})
    ruta[-1].setdefault("resultado", f"Modelo final, elegido entre los candidatos con {eleg['criterio_eleccion']}")
    ruta = pd.DataFrame(ruta)[["paso", "especificacion", "criterio", "modelo_elegido", "resultado"]]
    nombre_dif = "serie" + (" con diferencia estacional" if D else "") + (" y regular" if d_ else "")
    if deterministica:
        nombre_dif = "serie sin efectos fijos ni intervención" + (", con diferencia regular" if d_ else "")
    return Identificacion(ruta, eleg, cand, X, nombres_x, D, d_, deterministica, z_dif, nombre_dif, ent,
                          pd.DataFrame(raiz))


def paso_validacion(sr: Serie, desc: Descripcion, ident: Identificacion) -> Validacion:
    """6. Validación fuera de muestra: el último año no se usa para estimar. Se compara con el
    ingenuo estacional y con Holt-Winters."""
    y, s, z, lam, ent, eleg, X = sr.y, sr.s, desc.z, desc.lam, ident.ent, ident.eleg, ident.X
    h = s
    res_ent = _ajustar(z[ent].values, X[ent], eleg["orden"], eleg["estacional"])
    fv = _pronostico(res_ent, h, X[~ent])
    val = pd.DataFrame({"observado": y[~ent].values,
                        "pronostico_validacion": media_original(fv.predicted_mean, fv.var_pred_mean, lam)},
                       index=y.index[~ent])
    ingenuo = y.iloc[-2 * h:-h].values
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hw = ExponentialSmoothing(z[ent].values, trend="add", damped_trend=True, seasonal="add",
                                      seasonal_periods=s).fit()
        hw_pron = invertir(hw.forecast(h), lam)
    except Exception:
        hw_pron = np.full(h, np.nan)
    comparacion = pd.DataFrame([
        {"modelo": f"{eleg['modelo']} + intervención", **errores(val["observado"], val["pronostico_validacion"])},
        {"modelo": "Ingenuo estacional (mismo periodo del año anterior)", **errores(val["observado"], ingenuo)},
        {"modelo": "Holt-Winters aditivo amortiguado", **errores(val["observado"], hw_pron)},
    ])
    return Validacion(val, comparacion)


def _error_recursivo(z, X, orden, estacional, params, t):
    """Error de pronóstico a un paso de t, estandarizado, estimando con los datos hasta t - 1."""
    try:
        r = _ajustar(z[:t], X[:t], orden, estacional, inicio=params)
        f = _pronostico(r, 1, X[t:t + 1])
        return float((z[t] - f.predicted_mean[0]) / np.sqrt(f.var_pred_mean[0]))
    except Exception:
        return None


def cusumsq(z, X, orden, estacional, params, inicio, simulaciones=CUSUM_SIMULACIONES, alfa=0.05, semilla=123):
    """Carta CUSUMSQ (Brown, Durbin y Evans, 1975) con residuos recursivos, como en el curso:
    se estima el modelo con los primeros t datos, se pronostica t + 1, el error se estandariza con
    su error estándar de predicción y se repite hasta el final. Bajo varianza constante la suma
    acumulada de los cuadrados (dividida por el total) crece como (t - k) / (n - k); el valor
    crítico de la desviación máxima se obtiene por Monte Carlo con normales independientes.
    Devuelve los valores de la carta, la recta esperada, el valor crítico y el p-valor simulado."""
    w = _paralelo(_error_recursivo, [(z, X, orden, estacional, params, t) for t in range(inicio, len(z))])
    w = np.asarray([v for v in w if v is not None])
    m = len(w)
    c = np.cumsum(w ** 2) / np.sum(w ** 2)
    esperado = np.arange(1, m + 1) / m
    rng = np.random.default_rng(semilla)
    z2 = rng.standard_normal((simulaciones, m)) ** 2
    sim = np.abs(np.cumsum(z2, axis=1) / z2.sum(axis=1, keepdims=True) - esperado).max(axis=1)
    desv = float(np.abs(c - esperado).max())
    return {"valores": c, "esperado": esperado, "critico": float(np.quantile(sim, 1 - alfa)),
            "desviacion_max": desv, "p_valor": float((sim >= desv).mean()), "inicio": inicio}


def f_harvey(r) -> tuple[float, float, int]:
    """F de Harvey (1989): suma de cuadrados del último tercio de los residuos entre la del primer
    tercio; bajo varianza constante ~ F(I, I) con I = (n + 1) // 3. p-valor bilateral."""
    r = np.asarray(r, float)
    I = (len(r) + 1) // 3
    h = float(np.sum(r[-I:] ** 2) / np.sum(r[:I] ** 2))
    return h, float(2 * min(stats.f.cdf(h, I, I), stats.f.sf(h, I, I))), I


def diagnostico_residuos(r, s, gl_arma, cus) -> pd.DataFrame:
    """Validación de supuestos de las innovaciones (Dávila, 2026, "7 ST - Validación")."""
    lb = acorr_ljungbox(r, lags=[s, 2 * s], model_df=gl_arma, return_df=True)
    rachas = runstest_1samp(r, cutoff="median", correction=False)
    adf = prueba_adf(r, "n", s)
    pp = phillips_perron(r, "n")
    jb = stats.jarque_bera(r)
    sw = stats.shapiro(r)
    h, h_p, I = f_harvey(r)
    arch = het_arch(r, nlags=min(s, len(r) // 4))
    filas = [
        ("No autocorrelación", f"Ljung-Box, rezago {s}", "Residuos no autocorrelacionados", lb["lb_stat"].iloc[0], lb["lb_pvalue"].iloc[0], 0.05, False),
        ("No autocorrelación", f"Ljung-Box, rezago {2 * s}", "Residuos no autocorrelacionados", lb["lb_stat"].iloc[1], lb["lb_pvalue"].iloc[1], 0.05, False),
        ("No autocorrelación", "Rachas alrededor de la mediana", "Residuos aleatorios (independientes)", rachas[0], rachas[1], 0.05, False),
        ("Estacionariedad", f"Dickey-Fuller aumentada sin constante ({adf[2]} rezagos por BIC)", "Raíz unitaria", adf[0], adf[1], ALFA_RAIZ, True),
        ("Estacionariedad", f"Phillips-Perron Z-tau sin constante ({pp[2]} rezagos)", "Raíz unitaria", pp[0], pp[1], ALFA_RAIZ, True),
        ("Normalidad", "Jarque-Bera", "Residuos normales", jb.statistic, jb.pvalue, 0.05, False),
        ("Normalidad", "Shapiro-Wilk", "Residuos normales", sw.statistic, sw.pvalue, 0.05, False),
        ("Homocedasticidad", f"F de Harvey (último tercio / primer tercio, I = {I})", "Varianza constante", h, h_p, 0.05, False),
        ("Homocedasticidad", f"CUSUMSQ, residuos recursivos desde el dato {cus['inicio'] + 1} (desviación máxima; "
                             f"valor crítico 5 % = {cus['critico']:.3f})", "Varianza constante", cus["desviacion_max"], cus["p_valor"], 0.05, False),
        ("Homocedasticidad", "ARCH (multiplicadores de Lagrange)", "Sin heterocedasticidad condicional", arch[0], arch[1], 0.05, False),
    ]
    t = pd.DataFrame(filas, columns=["supuesto", "prueba", "hipotesis_nula", "estadistico", "p_valor", "nivel", "h0_contraria"])
    rechaza = t["p_valor"] < t["nivel"]
    t["conclusion"] = np.where(rechaza, "Se rechaza H0", "No se rechaza H0")
    t["cumple_supuesto"] = np.where(rechaza == t["h0_contraria"], "Sí", "No")
    return t.drop(columns="h0_contraria")


def paso_modelo_final(sr: Serie, desc: Descripcion, ident: Identificacion) -> ModeloFinal:
    """Modelo final con toda la serie y validación de supuestos. Errores estándar robustos (cuasi
    máxima verosimilitud): válidos aunque los residuos no sean normales ni de varianza constante."""
    s, z, lam, eleg, X = sr.s, desc.z, desc.lam, ident.eleg, ident.X
    res = _ajustar(z.values, X, eleg["orden"], eleg["estacional"], robusto=True, maxiter=500)
    r = res.resid[res.loglikelihood_burn:]
    # CUSUMSQ: la primera estimación incluye toda la intervención y al menos 3 años
    fin_interv = int(np.flatnonzero(sr.x.values)[-1]) + 1 if sr.x.values.any() else 0
    inicio = max(3 * s, len(res.params) + s, fin_interv + 1)
    cus = cusumsq(z.values, X, eleg["orden"], eleg["estacional"], res.params, inicio)
    diagnostico = diagnostico_residuos(r, s, _gl_arma(res), cus)

    # statsmodels llama "const" a la columna de unos y x1, x2, ... a las demás
    renombre = {f"x{i + 1}": nm for i, nm in enumerate(ident.nombres_x)}
    renombre["intercept"] = renombre["const"] = "constante"
    ic = np.asarray(res.conf_int())
    coef = pd.DataFrame({"parametro": [renombre.get(p, p) for p in res.model.param_names],
                         "estimacion": res.params, "error_estandar": res.bse, "z": res.params / res.bse,
                         "p_valor": res.pvalues, "ic95_inf": ic[:, 0], "ic95_sup": ic[:, 1]})
    coef["significativo_5pct"] = np.where(coef["p_valor"] < 0.05, "Sí", "No")
    coef.loc[coef["parametro"] == "sigma2", "significativo_5pct"] = ""
    # Efecto de la intervención en millones de pesos por periodo, evaluado en el nivel medio de la serie
    beta = coef.loc[coef["parametro"] == "pandemia (intervención)", ["estimacion", "ic95_inf", "ic95_sup"]].iloc[0]
    nivel = float(np.mean(z))
    efecto = {k: float(invertir(nivel + beta[k], lam) - invertir(nivel, lam)) for k in beta.index}
    return ModeloFinal(res, coef, diagnostico, efecto, cus)


def paso_pronostico(sr: Serie, desc: Descripcion, ident: Identificacion, final: ModeloFinal) -> pd.DataFrame:
    """7. Pronóstico de un año con intervalos de predicción de 80 % y 95 % (sin pandemia)."""
    y, s, lam = sr.y, sr.s, desc.lam
    futuro = pd.period_range(y.index[-1] + 1, periods=s, freq=y.index.freq)
    Xf, _ = matriz_exog(futuro, pd.Series(0.0, index=futuro), s, ident.deterministica)
    fc = _pronostico(final.res, s, Xf)
    m = fc.predicted_mean
    i95, i80 = np.asarray(fc.conf_int(alpha=0.05)), np.asarray(fc.conf_int(alpha=0.20))
    # Punto: media corregida por sesgo; intervalos: cuantiles transformados de vuelta (siguen valiendo)
    return pd.DataFrame({"pronostico": media_original(m, fc.var_pred_mean, lam), "li_80": invertir(i80[:, 0], lam),
                         "ls_80": invertir(i80[:, 1], lam), "li_95": invertir(i95[:, 0], lam),
                         "ls_95": invertir(i95[:, 1], lam)}, index=futuro).clip(lower=0)


def sensibilidad_tendencia(sr: Serie, desc: Descripcion, ident: Identificacion) -> pd.DataFrame | None:
    """Análisis de sensibilidad: el modelo final sin diferencias revierte a un nivel medio
    constante. Se vuelve a estimar con una tendencia lineal determinística para ver cuánto cambian
    el ajuste, el error de validación y el pronóstico (solo si d = D = 0)."""
    if ident.d or ident.D:
        return None
    y, z, X, ent, s, lam, eleg = sr.y, desc.z.values, ident.X, ident.ent, sr.s, desc.lam, ident.eleg
    n = len(z)
    futuro = pd.period_range(y.index[-1] + 1, periods=s, freq=y.index.freq)
    Xf, _ = matriz_exog(futuro, pd.Series(0.0, index=futuro), s, ident.deterministica)
    filas = []
    for nombre, tend in [("Modelo final", False), ("Modelo final + tendencia lineal", True)]:
        XX = np.column_stack([X, np.arange(n) / s]) if tend else X
        XXf = np.column_stack([Xf, np.arange(n, n + s) / s]) if tend else Xf
        res = _ajustar(z, XX, eleg["orden"], eleg["estacional"], robusto=True, maxiter=500)
        r_ent = _ajustar(z[ent], XX[ent], eleg["orden"], eleg["estacional"], maxiter=500)
        fv = _pronostico(r_ent, s, XX[~ent])
        fc = _pronostico(res, s, XXf)
        fila = {"modelo": nombre, "AICc": _aicc(res),
                "MAPE_validacion_%": errores(y[~ent].values, media_original(fv.predicted_mean, fv.var_pred_mean, lam))["MAPE_%"],
                "pronostico_12_millones": float(media_original(fc.predicted_mean, fc.var_pred_mean, lam).sum())}
        if tend:
            b, pv = float(res.params[XX.shape[1]]), float(res.pvalues[XX.shape[1]])   # índice 0 = constante
            fila |= {"tendencia_anual_%": (np.exp(b) - 1) * 100 if lam == 0 else np.nan, "p_valor_tendencia": pv}
        filas.append(fila)
    return pd.DataFrame(filas)


def paso_perfil_anual(sr: Serie, desc: Descripcion, ident: Identificacion, final: ModeloFinal):
    """Valor esperado en cada periodo de un año típico sin pandemia (solo con estacionalidad
    determinística y sin diferencia regular)."""
    if not (ident.deterministica and ident.d == 0):
        return None
    y, x, s, lam, coef = sr.y, sr.x, sr.s, desc.lam, final.coef
    # Regresión con errores ARMA: la constante es la media del proceso en el periodo de referencia
    mu = coef.loc[coef["parametro"] == "constante", "estimacion"].iloc[0]
    ef = [0.0] + coef[coef["parametro"].str.contains("frente a")]["estimacion"].tolist()
    etiquetas = MESES if s == 12 else ["T1", "T2", "T3", "T4"]
    obs = y[x == 0]
    return pd.DataFrame({"periodo_del_anio": etiquetas,
                         "valor_esperado_millones": invertir(mu + np.array(ef), lam).round(1),
                         "promedio_observado": obs.groupby(obs.index.month if s == 12
                                                           else obs.index.quarter).mean().round(1).values})


def tabla_preparacion(sr: Serie, desc: Descripcion, ident: Identificacion) -> pd.DataFrame:
    y = sr.y
    return pd.DataFrame([
        ("Frecuencia", sr.frecuencia), ("Periodo", f"{y.index[0]} a {y.index[-1]} ({len(y)} observaciones)"),
        ("Lambda de Box-Cox (máxima verosimilitud)", round(desc.lam_mv, 3)),
        ("Transformación usada", {0.0: "logaritmo", 0.5: "raíz cuadrada", 1.0: "ninguna"}[desc.lam]),
        ("Fuerza de la tendencia (STL, 0 a 1)", round(desc.f_tend, 3)),
        ("Fuerza de la estacionalidad (STL, 0 a 1)", round(desc.f_est, 3)),
        ("Kruskal-Wallis entre periodos del año: p-valor", round(desc.kw_p, 4)),
        ("Tipo de estacionalidad", "determinística (efectos fijos)" if ident.deterministica else
         ("estocástica con diferencia estacional" if ident.D else "estocástica (SARIMA)")),
        ("Modelo final", ident.eleg["modelo"] + " + intervención"),
    ], columns=["elemento", "valor"])


def ejecutar(d: DatosIntegrados, carpeta: Path, sr: Serie | None = None, desc: Descripcion | None = None,
             ident: Identificacion | None = None, val: Validacion | None = None,
             final: ModeloFinal | None = None) -> Resultado:
    """Corre todos los pasos y guarda las figuras. El cuaderno puede pasar los pasos ya calculados
    para no repetir la identificación (la parte lenta)."""
    sr = sr or paso_serie(d)
    desc = desc or paso_descripcion(sr)
    ident = ident or paso_identificacion(sr, desc, cache=Path(carpeta).parent.parent / ".cache")
    val = val or paso_validacion(sr, desc, ident)
    final = final or paso_modelo_final(sr, desc, ident)
    pron = paso_pronostico(sr, desc, ident, final)
    perfil = paso_perfil_anual(sr, desc, ident, final)
    sens = sensibilidad_tendencia(sr, desc, ident)

    carpeta.mkdir(parents=True, exist_ok=True)
    figuras = [_guardar(fig_serie(sr.y, sr.x, sr.info.get("unidad_valor", "")), carpeta / "1_serie.png"),
               _guardar(fig_stl(desc, sr.y), carpeta / "2_descomposicion.png"),
               _guardar(fig_fac(ident, sr.s), carpeta / "3_fac_facp.png"),
               _guardar(fig_residuos(final, sr.s), carpeta / "4_diagnostico_residuos.png"),
               _guardar(fig_pronostico(sr.y, val, pron), carpeta / "5_pronostico.png")]
    por_sede = sr.info.get("por_sede")
    if por_sede is not None and sr.frecuencia == "mensual":
        figuras.append(_guardar(fig_sedes(por_sede, sr.info["unidad_valor"]), carpeta / "6_valor_por_sede.png"))
    figuras += [_guardar(fig_media_varianza(sr.y, desc.lam), carpeta / "7_media_varianza.png"),
                _guardar(fig_subseries(desc.z, sr.s), carpeta / "8_subseries_por_periodo.png"),
                _guardar(fig_supuestos(sr, desc, final), carpeta / "9_validacion_supuestos.png")]

    serie = pd.DataFrame({"periodo": sr.y.index.astype(str)})
    if sr.frecuencia == "mensual":
        serie["valor_corriente_millones"] = sr.info["nominal"].values.round(1)
        serie["ipc_dane"] = sr.info["ipc"].values if sr.info["ipc"] is not None else np.nan
    serie["valor_constante_millones"] = sr.y.values.round(1)
    serie["pandemia"] = sr.x.values.astype(int)
    pron_tabla = pron.round(1).reset_index(names="periodo")
    pron_tabla["periodo"] = pron_tabla["periodo"].astype(str)
    tablas = {"serie": serie}
    if por_sede is not None:
        tablas["sedes"] = por_sede.round(1).reset_index(names="periodo").assign(periodo=lambda t: t["periodo"].astype(str))
    cols_cand = ["modelo", "AICc", "ljung_box_p", "max_p_arma", "min_raiz", "n_parametros", "convergio"]
    tablas |= {"preparacion": tabla_preparacion(sr, desc, ident), "raiz_unitaria": ident.raiz,
               "identificacion": ident.ruta, "candidatos": ident.cand[cols_cand].head(20),
               "coeficientes": final.coef, "diagnostico": final.diagnostico, "validacion": val.comparacion}
    if perfil is not None:
        tablas["perfil_anual"] = perfil
    if sens is not None:
        tablas["sensibilidad"] = sens
    tablas["pronostico"] = pron_tabla
    ult = sr.y.iloc[-sr.s:]
    tablas["resumen_efecto"] = pd.DataFrame([{
        "efecto_millones_mes": final.efecto["estimacion"], "efecto_ic95_inf": final.efecto["ic95_inf"],
        "efecto_ic95_sup": final.efecto["ic95_sup"], "nivel_medio_millones": float(invertir(np.mean(desc.z), desc.lam)),
        "media_ultimos_12": float(ult.mean()), "suma_ultimos_12": float(ult.sum()),
        "suma_pronostico_12": float(pron["pronostico"].sum()),
        "media_sin_pandemia": float(sr.y[sr.x == 0].mean()), "lambda": desc.lam}])
    # Revisión: intervención en todos los candidatos, función de transferencia, origen móvil,
    # atípicos aditivos e intervalos por bootstrap
    tablas["candidatos_intervencion"] = paso_candidatos_intervencion(sr, desc, ident)
    tf, tf_info = paso_transferencia(sr, desc, ident)
    tablas["transferencia"] = (tf, pd.DataFrame([tf_info]))
    porh, dm = paso_origen_movil(sr, desc, ident)
    dm["primer_origen"], dm["ultimo_origen"] = porh.attrs["origenes"]
    tablas["origen_movil"] = (porh, dm)
    ao, ao_diag, ao_info = paso_atipicos(sr, desc, ident, final)
    if len(ao):
        tablas["atipicos"] = (ao, ao_diag, pd.DataFrame([ao_info]))
    boot = pronostico_bootstrap(sr, desc, ident, final)
    tablas["pronostico_bootstrap"] = boot.round(1).reset_index(names="periodo").assign(periodo=lambda t: t["periodo"].astype(str))
    lectura = _lectura(d, sr.y, sr.s, desc.lam, desc.f_tend, desc.f_est, desc.kw_p, ident.deterministica,
                       ident.ruta, ident.eleg, ident.cand, val.comparacion, final.coef, final.diagnostico,
                       pron, final.efecto, perfil, sr.info, ident.raiz, sens)
    return Resultado(tablas, figuras, lectura)


def _resumen_supuestos(diagnostico: pd.DataFrame) -> str:
    """Una línea por supuesto: si se cumple y con qué pruebas."""
    lineas = []
    for sup, g in diagnostico.groupby("supuesto", sort=False):
        corto = [("CUSUMSQ" if r.prueba.startswith("CUSUMSQ") else r.prueba.split(" (")[0]) for r in g.itertuples()]
        pruebas = "; ".join(f"{c} p = {r.p_valor:.3f}" for c, r in zip(corto, g.itertuples()))
        n_ok = (g["cumple_supuesto"] == "Sí").sum()
        estado = "se cumple" if n_ok == len(g) else ("no se cumple" if n_ok == 0 else f"se cumple en {n_ok} de {len(g)} pruebas")
        lineas.append(f"  - {sup}: {estado} ({pruebas}).")
    return "\n".join(lineas)


def _lectura(d, y, s, lam, f_tend, f_est, kw_p, deterministica, ruta, eleg, cand, comparacion,
             coef, diagnostico, pron, ef_proy, perfil=None, info=None, raiz=None, sens=None) -> str:
    info = info or {}
    sens_txt = ""
    if sens is not None and len(sens) == 2:
        t = sens.iloc[1]
        sens_txt = (f"\n- Sensibilidad (hoja sensibilidad): el modelo no tiene tendencia y revierte a su nivel medio. Con una\n"
                    f"  tendencia lineal ({t['tendencia_anual_%']:+.1f} % al año, p = {t['p_valor_tendencia']:.3f}"
                    f"{', no significativa al 5 %' if t['p_valor_tendencia'] >= 0.05 else ''}) el pronóstico sería\n"
                    f"  {_miles(t['pronostico_12_millones'])} millones (MAPE de validación {t['MAPE_validacion_%']:.1f} %). "
                    "La diferencia entre ambos es la incertidumbre de si el\n  crecimiento reciente continúa.")
    cumple = diagnostico.groupby("supuesto", sort=False)["cumple_supuesto"].apply(lambda v: (v == "Sí").all())
    arma = coef[coef["parametro"].str.startswith(("ar.", "ma."))]
    raiz_txt = ""
    if raiz is not None and len(raiz):
        ult = raiz[raiz["serie"] == raiz["serie"].iloc[-1]] if "con diferencia regular" not in raiz["serie"].iloc[-1] else \
            raiz[raiz["serie"] == raiz["serie"].iloc[-1].replace(" con diferencia regular", "")]
        raiz_txt = (f"- Raíz unitaria (hoja raiz_unitaria), sobre la {ult['serie'].iloc[0]}: "
                    + "; ".join(f"{r.prueba.split(' (')[0]} p = {r.p_valor:.4f}" for r in ult.itertuples()) + ".\n"
                    "  ADF y Phillips-Perron se evalúan al 1 % (H0: raíz unitaria); KPSS al 5 % (H0: estacionaria).\n")
    uv = info.get("unidad_valor", "pesos")
    unidad = "mes" if s == 12 else "trimestre"
    unidades = "meses" if s == 12 else "trimestres"
    ef = coef[coef["parametro"] == "pandemia (intervención)"].iloc[0]
    mejor = comparacion.sort_values("MAPE_%").iloc[0]["modelo"]
    modelo = comparacion.iloc[0]
    sede = d.sede or "toda la universidad"
    trans = {0.0: "Para estabilizar la varianza se usó el logaritmo",
             0.5: "Para estabilizar la varianza se usó la raíz cuadrada",
             1.0: "No hizo falta transformar la serie para estabilizar la varianza"}[lam]
    pasos = "\n".join(f"  Paso {r.paso}. {r.especificacion}. {r.criterio}.\n"
                       f"          Modelo: {r.modelo_elegido}. {r.resultado}." for r in ruta.itertuples())
    efectos_mes = ""
    if perfil is not None:
        bajo = perfil.sort_values("valor_esperado_millones").iloc[0]
        alto = perfil.sort_values("valor_esperado_millones").iloc[-1]
        efectos_mes = (f"\n- Año típico (hoja perfil_anual): el {unidad} más bajo es {bajo['periodo_del_anio']} "
                       f"(~{_miles(bajo['valor_esperado_millones'])} millones) y el más alto {alto['periodo_del_anio']} "
                       f"(~{_miles(alto['valor_esperado_millones'])} millones).")
    return f"""M6 SERIES DE TIEMPO - LECTURA DE RESULTADOS
Alcance: {sede}. Corte de datos: {d.fecha_corte.date()}.

1. QUÉ SE MIDE
Valor ejecutado de los proyectos de extensión en cada {unidad}, en millones de {uv}.
- Cálculo: el VALOR PROYECTO de Hermes se reparte en partes iguales por día entre FECHA INICIO y
  FECHA FIN EJECUCION; cada mes recibe el valor diario por los días que el proyecto estuvo en
  ejecución en ese mes, y se suman todos los proyectos activos. La suma de todos los meses es el
  valor total de los proyectos.
- Proyectos: {info.get('proyectos', 0)} establecidos (en ejecución, en liquidación o liquidados) con valor y fechas
  válidas; {info.get('excluidos', 0)} establecidos quedan fuera por valor de 0 o 1 peso o fechas faltantes o invertidas.
  No entran los que están en formulación ni los que salieron del ciclo de vida.
- Pesos constantes: el valor de cada mes se multiplica por IPC(último mes) / IPC(mes) con el IPC
  total nacional del DANE (base diciembre 2018 = 100). Así la tendencia mide crecimiento real y no
  inflación, que fue muy distinta entre años (13 % en 2022 y menos de 4 % en 2019). El logaritmo
  no reemplaza este paso: estabiliza la varianza, pero no quita una inflación que cambia de año a año.
Periodo: {y.index[0]} a {y.index[-1]}, {len(y)} observaciones. Promedio: {_miles(y.mean())} millones por {unidad}.
- Empieza en enero de 2017. El registro en Hermes es obligatorio desde el 1 de enero de 2015
  (Resolución 09 de 2014 de la Vicerrectoría de Investigación, arts. 4 y 7), pero registrar los
  proyectos anteriores era opcional (art. 6). Como el valor de un mes incluye proyectos que
  iniciaron antes, en 2015 y 2016 falta el valor de los anteriores a 2015 no registrados (hasta
  ~19 % en enero de 2016 y ~8 % en enero de 2017). Desde 2017 el faltante es pequeño y decreciente.
- Termina {MESES_INCOMPLETOS} meses antes del último mes completo: los proyectos más recientes
  todavía están en formulación y esos meses aparecerían artificialmente bajos.

2. CÓMO SE COMPORTA (figuras 1, 2, 7 y 8)
- Fuerza de la estacionalidad: {f_est:.2f} y de la tendencia: {f_tend:.2f} (0 = ninguna, 1 = total).
- Kruskal-Wallis entre {unidades} del año (H0: todos tienen la misma distribución): p = {kw_p:.4f}.
  {"Hay estacionalidad estadísticamente significativa." if kw_p < 0.05 else "No hay evidencia de estacionalidad."}
  Las subseries por {unidad} (figura 8) muestran el nivel propio de cada {unidad} del año.
- {trans} (lambda de Box-Cox redondeado). La figura 7 compara la media y la dispersión
  acumuladas en ventanas crecientes, en la serie original y en la transformada.
- La caída de 2020 coincide con el aislamiento obligatorio y se modela como intervención.

3. IDENTIFICACIÓN DEL MODELO (hojas "raiz_unitaria", "identificacion" y "candidatos")
Se siguió el ciclo de Box-Jenkins: proponer, estimar, diagnosticar y corregir.
{pasos}
{"Conclusión: el patrón estacional es fijo, el mismo cada año. Se modela con un nivel propio para cada " + unidad + " del año, la intervención y errores ARMA." if deterministica else ""}
{raiz_txt}- Candidatos: rejilla de órdenes p, q de 0 a {ORDEN_MAX}{" y ARMA por subconjuntos (rezagos sueltos, como armasubsets)" if deterministica else ""},
  estimados por máxima verosimilitud sin el último año. Se exige: residuos sin autocorrelación
  (Ljung-Box p > 0,05), cada coeficiente AR y MA significativo al 5 % y raíces AR y MA con módulo
  mayor que {RAIZ_MINIMA:g} (estacionario e invertible con margen). Entre los que cumplen, el más
  simple a 2 unidades o menos del menor AICc. Elegido entre los candidatos con {eleg['criterio_eleccion']}.

4. MODELO FINAL: {eleg['modelo']} + intervención
- Coeficientes AR y MA: {(arma['p_valor'] < 0.05).sum()} de {len(arma)} significativos al 5 % (hoja coeficientes).
- Efecto del aislamiento de 2020: {_miles(ef_proy['estimacion'], True)} millones por {unidad} frente a un {unidad} típico
  (IC 95 %: {_miles(ef_proy['ic95_inf'], True)} a {_miles(ef_proy['ic95_sup'], True)}); p-valor = {ef['p_valor']:.4f}.
  {f"Es significativo al 5 %: durante el aislamiento el valor ejecutado fue {abs(np.exp(ef['estimacion']) - 1) * 100:.0f} % {'menor' if ef['estimacion'] < 0 else 'mayor'} que en un {unidad} comparable." if ef['p_valor'] < 0.05 and lam == 0 else ("Es significativo al 5 %." if ef['p_valor'] < 0.05 else ("No es significativo al 5 %: con esta serie no se distingue de la variación normal. En valor ejecutado, "
                                   "los proyectos que ya estaban en curso siguieron ejecutándose durante el aislamiento; la caída de los "
                                   "inicios se refleja en el valor de forma gradual y repartida en los meses siguientes."))}{efectos_mes}

5. VALIDACIÓN (figuras 4 y 9; hojas "diagnostico" y "validacion")
- Supuestos de los residuos (ADF y PP al 1 %, las demás al 5 %):
{_resumen_supuestos(diagnostico)}
  {"El modelo capturó la dependencia temporal de la serie." if cumple.get("No autocorrelación", True) else "Persiste autocorrelación: leer con cautela."}
  {"" if cumple.get("Normalidad", True) else "Sin normalidad, los intervalos de pronóstico son aproximados. "}Los errores estándar de los coeficientes son robustos
  (cuasi máxima verosimilitud): siguen siendo válidos sin normalidad ni varianza constante.
- Pronóstico del último año sin usarlo para estimar: MAPE {modelo['MAPE_%']:.1f} %, frente a
  {comparacion.iloc[1]['MAPE_%']:.1f} % del ingenuo estacional y {comparacion.iloc[2]['MAPE_%']:.1f} % de Holt-Winters.
  {"El modelo final es el de menor error." if mejor == modelo["modelo"] else "Menor error: " + mejor + ". El modelo final se prefiere porque permite inferencia (efecto de la pandemia y de cada " + unidad + ", con IC); si solo interesara pronosticar, el de menor error sería una alternativa razonable."}

6. PRONÓSTICO (figura 5 y hoja "pronostico")
- Próximos {s} {unidades}: {_miles(pron['pronostico'].sum())} millones de {uv}, frente a {_miles(y.iloc[-s:].sum())}
  en los últimos {s} observados.
- Los intervalos de 80 % y 95 % expresan la incertidumbre; son asimétricos por la transformación.
  El pronóstico puntual se corrigió por el sesgo de deshacer la transformación (media, no mediana).
- La prueba de Ljung-Box descuenta los parámetros ARMA estimados de sus grados de libertad.{sens_txt}
"""
