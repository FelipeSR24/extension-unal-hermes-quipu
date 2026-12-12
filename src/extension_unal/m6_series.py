"""M6. Series de tiempo: valor ejecutado mensual de los proyectos de extensión, en pesos constantes.

Serie: el valor de cada proyecto establecido se reparte en partes iguales por día entre FECHA INICIO
y FECHA FIN EJECUCION; a cada mes le corresponde el valor diario por los días que el proyecto estuvo
en ejecución en ese mes, y se suma sobre todos los proyectos activos (nacional o de la sede). La suma
de todos los meses devuelve el valor total de los proyectos. Luego se deflacta con el IPC del DANE
(base diciembre 2018 = 100) para expresarla en pesos constantes del último mes de la serie: así la
tendencia mide crecimiento real y no inflación (Hyndman y Athanasopoulos, 2021, sec. 3.1).

Metodología Box-Jenkins con análisis de intervención:
  1. Construcción de la serie (prorrateo y deflactación) y periodo de análisis.
  2. Descripción: tendencia y estacionalidad (descomposición STL).
  3. Transformación para estabilizar la varianza (Box-Cox).
  4. Estacionariedad: fuerza estacional (diferencia estacional D) y pruebas ADF y KPSS (diferencia d).
  5. Identificación y estimación: SARIMA con variable de intervención; selección por AICc.
  6. Validación: residuos (Ljung-Box, Jarque-Bera, ARCH) y pronóstico fuera de muestra
     frente a dos modelos de referencia (ingenuo estacional y Holt-Winters).
  7. Pronóstico a 12 periodos con intervalos de predicción.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch  # noqa: E402
from statsmodels.tsa.holtwinters import ExponentialSmoothing  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402
from statsmodels.tsa.stattools import adfuller, kpss  # noqa: E402

from .integracion import DatosIntegrados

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


DESCRIPCIONES = {
    "serie": ("Serie analizada: valor ejecutado en cada periodo (millones de pesos corrientes), IPC del mes, valor en "
              "pesos constantes del último mes y variable de intervención."),
    "sedes": "Valor ejecutado mensual por sede, en millones de pesos constantes (solo con alcance nacional).",
    "preparacion": "Periodo, transformación, fuerza de tendencia y estacionalidad, prueba de estacionalidad y modelo final.",
    "identificacion": "Ruta de identificación Box-Jenkins: cada especificación probada, el criterio y el resultado.",
    "coeficientes": "Coeficientes del modelo final con errores estándar robustos, p-valores e IC 95 % (escala transformada).",
    "diagnostico": "Pruebas sobre los residuos del modelo final: autocorrelación, normalidad y varianza constante.",
    "validacion": "Error del pronóstico del último año (no usado para estimar) frente a dos modelos de referencia.",
    "perfil_anual": "Valor esperado en cada periodo de un año típico sin pandemia, según el modelo, y promedio observado.",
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


def pruebas_estacionariedad(x: np.ndarray) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(x, autolag="AIC")
        kp = kpss(x, regression="c", nlags="auto")
    return {"adf_estadistico": adf[0], "adf_p": adf[1], "kpss_estadistico": kp[0], "kpss_p": kp[1],
            "estacionaria": bool(adf[1] < 0.05 and kp[1] > 0.05)}


# ----------------------------------------------------------------------------
# 5-6. Modelos
# ----------------------------------------------------------------------------

def _ajustar(z, exog, orden, estacional, robusto=False):
    d, D = orden[1], estacional[1]
    tendencia = "c" if d + D <= 1 else "n"
    m = SARIMAX(z, exog=exog, order=orden, seasonal_order=estacional, trend=tendencia,
                enforce_stationarity=True, enforce_invertibility=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.fit(disp=False, maxiter=200, cov_type="robust" if robusto else "opg")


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


def buscar_modelos(z_ent, X_ent, s, d, D, estacional=True):
    """Ajusta la rejilla de órdenes y devuelve los candidatos ordenados por AICc."""
    filas = []
    est = list(itertools.product(range(2), range(2))) if estacional else [(0, 0)]
    for p, q, (P, Q) in itertools.product(range(ORDEN_MAX + 1), range(ORDEN_MAX + 1), est):
        try:
            res = _ajustar(z_ent, X_ent, (p, d, q), (P, D, Q, s) if estacional else (0, 0, 0, 0))
            nombre = (f"SARIMA({p},{d},{q})({P},{D},{Q}){s}" if estacional
                      else f"ARMA({p},{q}) + efectos fijos por periodo")
            filas.append({"modelo": nombre, "orden": (p, d, q),
                          "estacional": (P, D, Q, s) if estacional else (0, 0, 0, 0),
                          "AICc": _aicc(res), "ljung_box_p": _ljung(res, s), "n_parametros": len(res.params)})
        except Exception:  # combinaciones que no convergen se descartan
            continue
    return pd.DataFrame(filas).sort_values("AICc").reset_index(drop=True)


def elegir(cand: pd.DataFrame) -> pd.Series:
    """Entre los modelos cuyos residuos no muestran autocorrelación (Ljung-Box p > 0.05), los que
    están a 2 unidades o menos del menor AICc tienen un respaldo empírico equivalente (Burnham y
    Anderson, 2002, sec. 2.6); de ellos se toma el de menos parámetros (parsimonia de Box-Jenkins)
    y, si empatan, el de menor AICc."""
    validos = cand[cand["ljung_box_p"] > 0.05]
    base = validos if len(validos) else cand
    cerca = base[base["AICc"] <= base["AICc"].min() + 2]
    return cerca.sort_values(["n_parametros", "AICc"]).iloc[0]


def _coef(res, nombre):
    nombres = list(res.model.param_names)
    if nombre not in nombres:
        return np.nan, np.nan, np.nan
    i = nombres.index(nombre)
    ic = np.asarray(res.conf_int())[i]
    return float(res.params[i]), float(ic[0]), float(ic[1])


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def _fechas(indice):
    return indice.to_timestamp()


def _estilo():
    plt.rcParams.update({"figure.dpi": 120, "font.size": 9})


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
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    plot_acf(z, lags=min(3 * s, len(z) // 2 - 1), ax=axs[0], title=f"FAC - {ident.nombre_dif}")
    plot_pacf(z, lags=min(3 * s, len(z) // 2 - 1), ax=axs[1], method="ywm", title=f"FACP - {ident.nombre_dif}")
    fig.tight_layout()
    return fig


def fig_residuos(final: "ModeloFinal", s: int):
    """Residuos del modelo final: serie, FAC y gráfico QQ normal."""
    _estilo()
    r = final.res.resid[final.res.loglikelihood_burn:]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1))
    axs[0].plot(r, color="#1f4e79", lw=0.9); axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_title("Residuos")
    plot_acf(r, lags=min(2 * s, len(r) // 2 - 1), ax=axs[1], title="FAC de residuos")
    stats.probplot(r, dist="norm", plot=axs[2]); axs[2].set_title("QQ normal")
    axs[2].set_xlabel("Cuantiles teóricos"); axs[2].set_ylabel("Residuos ordenados")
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
    ax.set_ylabel("Millones de pesos"); ax.grid(alpha=0.3); ax.legend(frameon=False, ncol=3, fontsize=8)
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


def paso_identificacion(sr: Serie, desc: Descripcion) -> Identificacion:
    """4-5. Ciclo de Box-Jenkins: diferenciación, identificación, estimación y diagnóstico.
      - D inicial por fuerza estacional STL (> 0.64); d por ADF y KPSS.
      - Elección entre modelos con residuos blancos: el más simple a 2 unidades o menos del menor
        AICc (función elegir).
      - Si sin D el AR estacional tiene IC que incluye 1: raíz unitaria estacional -> D = 1.
      - Si con D el MA estacional tiene IC que incluye -1: sobrediferenciación; la diferencia
        estacional y el MA se cancelan, lo que indica estacionalidad determinística -> se modela
        con un efecto fijo por periodo del año y errores ARMA."""
    y, x, s, z, f_est = sr.y, sr.x, sr.s, desc.z, desc.f_est
    ent = y.index < y.index[-s]
    ruta = []

    def diferencias(serie, D):
        zd = serie.diff(s).dropna() if D else serie
        p_niv = pruebas_estacionariedad(zd.values)
        d_ = 0 if p_niv["estacionaria"] else 1
        return d_, (zd.diff().dropna() if d_ else zd), p_niv

    def ajustar_ent(eleg, X):
        return _ajustar(z[ent].values, X[ent], eleg["orden"], eleg["estacional"])

    deterministica = False
    D = 1 if f_est > 0.64 else 0
    X, nombres_x = matriz_exog(y.index, x, s, False)
    d_, z_dif, p_niv = diferencias(z, D)
    cand = buscar_modelos(z[ent].values, X[ent], s, d_, D)
    eleg = elegir(cand)
    ruta.append({"paso": 1, "especificacion": f"D = {D}, d = {d_}", "modelo_elegido": eleg["modelo"],
                 "criterio": f"Fuerza estacional STL = {f_est:.2f} (umbral 0,64); ADF p = {p_niv['adf_p']:.3f}, "
                             f"KPSS p = {p_niv['kpss_p']:.3f}"})
    if D == 0 and eleg["estacional"][0] > 0:
        sar, li, ls = _coef(ajustar_ent(eleg, X), "ar.S.L%d" % s)
        ruta[-1]["resultado"] = f"AR estacional = {sar:.2f} (IC 95 %: {li:.2f} a {ls:.2f})"
        if ls >= 1:
            ruta[-1]["resultado"] += ": el IC incluye 1, raíz unitaria estacional"
            D = 1
            d_, z_dif, p_niv = diferencias(z, D)
            cand = buscar_modelos(z[ent].values, X[ent], s, d_, D)
            eleg = elegir(cand)
            ruta.append({"paso": 2, "especificacion": f"D = {D}, d = {d_}", "modelo_elegido": eleg["modelo"],
                         "criterio": "Se aplica la diferencia estacional y se repite la identificación"})
    if D == 1 and eleg["estacional"][2] > 0:
        sma, li, ls = _coef(ajustar_ent(eleg, X), "ma.S.L%d" % s)
        ruta[-1]["resultado"] = f"MA estacional = {sma:.2f} (IC 95 %: {li:.2f} a {ls:.2f})"
        if li <= -1 or sma < -0.9:
            ruta[-1]["resultado"] += ": se cancela con la diferencia estacional (sobrediferenciación)"
            deterministica, D = True, 0
            X, nombres_x = matriz_exog(y.index, x, s, True)
            d_, z_dif, p_niv = diferencias(z, D)
            cand = buscar_modelos(z[ent].values, X[ent], s, d_, D, estacional=False)
            eleg = elegir(cand)
            ruta.append({"paso": len(ruta) + 1, "especificacion": f"efectos fijos por periodo, d = {d_}",
                         "modelo_elegido": eleg["modelo"],
                         "criterio": "Estacionalidad determinística: un nivel propio para cada periodo del año"})
    ruta[-1].setdefault("resultado", "Modelo final")
    ruta = pd.DataFrame(ruta)[["paso", "especificacion", "criterio", "modelo_elegido", "resultado"]]
    nombre_dif = "serie" + (" con diferencia estacional" if D else "") + (" y regular" if d_ else "")
    if deterministica:
        nombre_dif = "serie" + (" con diferencia regular" if d_ else "")
    return Identificacion(ruta, eleg, cand, X, nombres_x, D, d_, deterministica, z_dif, nombre_dif, ent)


def paso_validacion(sr: Serie, desc: Descripcion, ident: Identificacion) -> Validacion:
    """6. Validación fuera de muestra: el último año no se usa para estimar. Se compara con el
    ingenuo estacional y con Holt-Winters."""
    y, s, z, lam, ent, eleg, X = sr.y, sr.s, desc.z, desc.lam, ident.ent, ident.eleg, ident.X
    h = s
    res_ent = _ajustar(z[ent].values, X[ent], eleg["orden"], eleg["estacional"])
    fv = res_ent.get_forecast(h, exog=X[~ent])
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


def paso_modelo_final(sr: Serie, desc: Descripcion, ident: Identificacion) -> ModeloFinal:
    """Modelo final con toda la serie y diagnóstico de residuos. Errores estándar robustos (cuasi
    máxima verosimilitud): válidos aunque los residuos no sean normales ni de varianza constante."""
    s, z, lam, eleg, X = sr.s, desc.z, desc.lam, ident.eleg, ident.X
    res = _ajustar(z.values, X, eleg["orden"], eleg["estacional"], robusto=True)
    r = res.resid[res.loglikelihood_burn:]
    lb = acorr_ljungbox(r, lags=[s, 2 * s], model_df=_gl_arma(res), return_df=True)
    jb = stats.jarque_bera(r)
    arch = het_arch(r, nlags=min(s, len(r) // 4))
    diagnostico = pd.DataFrame([
        {"prueba": f"Ljung-Box, rezago {s}", "hipotesis_nula": "Residuos no autocorrelacionados",
         "estadistico": lb["lb_stat"].iloc[0], "p_valor": lb["lb_pvalue"].iloc[0]},
        {"prueba": f"Ljung-Box, rezago {2 * s}", "hipotesis_nula": "Residuos no autocorrelacionados",
         "estadistico": lb["lb_stat"].iloc[1], "p_valor": lb["lb_pvalue"].iloc[1]},
        {"prueba": "Jarque-Bera", "hipotesis_nula": "Residuos normales",
         "estadistico": jb.statistic, "p_valor": jb.pvalue},
        {"prueba": "ARCH (multiplicadores de Lagrange)", "hipotesis_nula": "Varianza constante",
         "estadistico": arch[0], "p_valor": arch[1]},
    ])
    diagnostico["conclusion_5pct"] = np.where(diagnostico["p_valor"] > 0.05, "No se rechaza H0", "Se rechaza H0")

    renombre = {f"x{i + 1}": nm for i, nm in enumerate(ident.nombres_x)}
    renombre["intercept"] = "constante"
    ic = np.asarray(res.conf_int())
    coef = pd.DataFrame({"parametro": [renombre.get(p, p) for p in res.model.param_names],
                         "estimacion": res.params, "error_estandar": res.bse, "z": res.params / res.bse,
                         "p_valor": res.pvalues, "ic95_inf": ic[:, 0], "ic95_sup": ic[:, 1]})
    # Efecto de la intervención en millones de pesos por periodo, evaluado en el nivel medio de la serie
    beta = coef.loc[coef["parametro"] == "pandemia (intervención)", ["estimacion", "ic95_inf", "ic95_sup"]].iloc[0]
    nivel = float(np.mean(z))
    efecto = {k: float(invertir(nivel + beta[k], lam) - invertir(nivel, lam)) for k in beta.index}
    return ModeloFinal(res, coef, diagnostico, efecto)


def paso_pronostico(sr: Serie, desc: Descripcion, ident: Identificacion, final: ModeloFinal) -> pd.DataFrame:
    """7. Pronóstico de un año con intervalos de predicción de 80 % y 95 % (sin pandemia)."""
    y, s, lam = sr.y, sr.s, desc.lam
    futuro = pd.period_range(y.index[-1] + 1, periods=s, freq=y.index.freq)
    Xf, _ = matriz_exog(futuro, pd.Series(0.0, index=futuro), s, ident.deterministica)
    fc = final.res.get_forecast(s, exog=Xf)
    m = fc.predicted_mean
    i95, i80 = np.asarray(fc.conf_int(alpha=0.05)), np.asarray(fc.conf_int(alpha=0.20))
    # Punto: media corregida por sesgo; intervalos: cuantiles transformados de vuelta (siguen valiendo)
    return pd.DataFrame({"pronostico": media_original(m, fc.var_pred_mean, lam), "li_80": invertir(i80[:, 0], lam),
                         "ls_80": invertir(i80[:, 1], lam), "li_95": invertir(i95[:, 0], lam),
                         "ls_95": invertir(i95[:, 1], lam)}, index=futuro).clip(lower=0)


def paso_perfil_anual(sr: Serie, desc: Descripcion, ident: Identificacion, final: ModeloFinal):
    """Valor esperado en cada periodo de un año típico sin pandemia (solo con estacionalidad
    determinística y sin diferencia regular)."""
    if not (ident.deterministica and ident.d == 0):
        return None
    y, x, s, lam, res, coef = sr.y, sr.x, sr.s, desc.lam, final.res, final.coef
    ar = sum(v for k, v in zip(res.model.param_names, res.params) if k.startswith("ar.L"))
    c = coef.loc[coef["parametro"] == "constante", "estimacion"].iloc[0]
    mu = c / (1 - ar)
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


def ejecutar(d: DatosIntegrados, carpeta: Path) -> Resultado:
    sr = paso_serie(d)
    desc = paso_descripcion(sr)
    ident = paso_identificacion(sr, desc)
    val = paso_validacion(sr, desc, ident)
    final = paso_modelo_final(sr, desc, ident)
    pron = paso_pronostico(sr, desc, ident, final)
    perfil = paso_perfil_anual(sr, desc, ident, final)

    carpeta.mkdir(parents=True, exist_ok=True)
    figuras = [_guardar(fig_serie(sr.y, sr.x, sr.info.get("unidad_valor", "")), carpeta / "1_serie.png"),
               _guardar(fig_stl(desc, sr.y), carpeta / "2_descomposicion.png"),
               _guardar(fig_fac(ident, sr.s), carpeta / "3_fac_facp.png"),
               _guardar(fig_residuos(final, sr.s), carpeta / "4_diagnostico_residuos.png"),
               _guardar(fig_pronostico(sr.y, val, pron), carpeta / "5_pronostico.png")]
    por_sede = sr.info.get("por_sede")
    if por_sede is not None and sr.frecuencia == "mensual":
        figuras.append(_guardar(fig_sedes(por_sede, sr.info["unidad_valor"]), carpeta / "6_valor_por_sede.png"))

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
    tablas |= {"preparacion": tabla_preparacion(sr, desc, ident), "identificacion": ident.ruta,
              "coeficientes": final.coef, "diagnostico": final.diagnostico, "validacion": val.comparacion}
    if perfil is not None:
        tablas["perfil_anual"] = perfil
    tablas["pronostico"] = pron_tabla
    lectura = _lectura(d, sr.y, sr.s, desc.lam, desc.f_tend, desc.f_est, desc.kw_p, ident.deterministica,
                       ident.ruta, ident.eleg, ident.cand, val.comparacion, final.coef, final.diagnostico,
                       pron, final.efecto, perfil, sr.info)
    return Resultado(tablas, figuras, lectura)


def _lectura(d, y, s, lam, f_tend, f_est, kw_p, deterministica, ruta, eleg, cand, comparacion,
             coef, diagnostico, pron, ef_proy, perfil=None, info=None) -> str:
    info = info or {}
    uv = info.get("unidad_valor", "pesos")
    unidad = "mes" if s == 12 else "trimestre"
    unidades = "meses" if s == 12 else "trimestres"
    ef = coef[coef["parametro"] == "pandemia (intervención)"].iloc[0]
    mejor = comparacion.sort_values("MAPE_%").iloc[0]["modelo"]
    modelo = comparacion.iloc[0]
    diag_ok = all(diagnostico["p_valor"].iloc[:2] > 0.05)
    normal = diagnostico["p_valor"].iloc[2] > 0.05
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

2. CÓMO SE COMPORTA (figuras 1 y 2)
- Fuerza de la estacionalidad: {f_est:.2f} y de la tendencia: {f_tend:.2f} (0 = ninguna, 1 = total).
- Kruskal-Wallis entre {unidades} del año (H0: todos tienen la misma distribución): p = {kw_p:.4f}.
  {"Hay estacionalidad estadísticamente significativa." if kw_p < 0.05 else "No hay evidencia de estacionalidad."}
- {trans} (lambda de Box-Cox redondeado).
- La caída de 2020 coincide con el aislamiento obligatorio y se modela como intervención.

3. IDENTIFICACIÓN DEL MODELO (hoja "identificacion")
Se siguió el ciclo de Box-Jenkins: proponer, estimar, diagnosticar y corregir.
{pasos}
{"Conclusión: el patrón estacional es fijo, el mismo cada año. Se modela con un nivel propio para cada " + unidad + " del año, la intervención y errores ARMA." if deterministica else ""}

4. MODELO FINAL: {eleg['modelo']} + intervención
- Efecto del aislamiento de 2020: {_miles(ef_proy['estimacion'], True)} millones por {unidad} frente a un {unidad} típico
  (IC 95 %: {_miles(ef_proy['ic95_inf'], True)} a {_miles(ef_proy['ic95_sup'], True)}); p-valor = {ef['p_valor']:.4f}.
  {"Es significativo al 5 %." if ef['p_valor'] < 0.05 else ("No es significativo al 5 %: con esta serie no se distingue de la variación normal. En valor ejecutado, "
                                   "los proyectos que ya estaban en curso siguieron ejecutándose durante el aislamiento; la caída de los "
                                   "inicios se refleja en el valor de forma gradual y repartida en los meses siguientes.")}{efectos_mes}

5. VALIDACIÓN (figura 4 y hojas "diagnostico" y "validacion")
- Residuos: {"sin autocorrelación (Ljung-Box p > 0,05): el modelo capturó la estructura de la serie" if diag_ok else "persiste autocorrelación; leer con cautela"};
  {"normales (Jarque-Bera p > 0,05)" if normal else "no normales (Jarque-Bera p < 0,05), por lo que los intervalos de pronóstico son aproximados"};
  {"varianza constante (ARCH p > 0,05)" if diagnostico['p_valor'].iloc[3] > 0.05 else "varianza no constante (ARCH p < 0,05)"}.
  Por eso los errores estándar de los coeficientes se calculan de forma robusta (cuasi máxima verosimilitud).
- Pronóstico del último año sin usarlo para estimar: MAPE {modelo['MAPE_%']:.1f} %, frente a
  {comparacion.iloc[1]['MAPE_%']:.1f} % del ingenuo estacional y {comparacion.iloc[2]['MAPE_%']:.1f} % de Holt-Winters.
  Menor error: {mejor}.
  El modelo final se prefiere porque permite inferencia (efecto de la pandemia y de cada {unidad}, con IC);
  si solo interesara pronosticar, el de menor error sería una alternativa razonable.

6. PRONÓSTICO (figura 5 y hoja "pronostico")
- Próximos {s} {unidades}: {_miles(pron['pronostico'].sum())} millones de {uv}, frente a {_miles(y.iloc[-s:].sum())}
  en los últimos {s} observados.
- Los intervalos de 80 % y 95 % expresan la incertidumbre; son asimétricos por la transformación.
  El pronóstico puntual se corrigió por el sesgo de deshacer la transformación (media, no mediana).
- La prueba de Ljung-Box descuenta los parámetros ARMA estimados de sus grados de libertad.
"""
