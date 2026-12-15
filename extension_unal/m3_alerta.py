"""M3. Alerta temprana: pronóstico de la categoría de la Matriz en que se liquidará cada proyecto.

En lugar de un sí/no con un umbral elegido por el analista, se pronostica el TIEMPO hasta la
liquidación con un modelo de supervivencia. De la curva de cada proyecto salen, en el lenguaje de
la Matriz de Seguimiento a Proyectos de Extensión (instrumento propio) (escala de liquidación Quipu, meses = días / 30 desde el plazo):
- la probabilidad de liquidarlo dentro del plazo normativo (la norma: FECHA LIQUIDACION QUIPU,
  60 días sin contrato o 6 meses con entidad contratante);
- la probabilidad de cada categoría: baja (<= 6 meses de vencido), media (<= 10), media alta
  (<= 15), alta (<= 25) y extemporaneidad (> 25);
- la categoría esperada (en la que cae la mediana pronosticada).

Diseño
- Población: la de M1 (proyectos establecidos que terminaron ejecución desde 2018). Tiempo =
  días desde FECHA FIN EJECUCION hasta FECHA FIN PROCESO LIQUIDACION; los no liquidados son
  censurados. Así se usan también los proyectos recientes, sin descartar a nadie.
- Variables: solo lo conocido al iniciar el proyecto (ver NOMBRES y CONJUNTOS).
- Validación temporal: se ajusta con lo que se sabía el 1 de enero de 2023 (proyectos que
  terminaron antes, censurados en esa fecha) y se evalúa con los que terminaron después.
- Selección de variables sin tocar la prueba: dentro del entrenamiento se ajusta con lo sabido
  el 1 de enero de 2021 y se valida con lo sabido el 1 de enero de 2023.
- Modelos: referencia (AFT solo con el tipo de proyecto) y AFT con el conjunto elegido
  (distribución Weibull, log-normal o log-logística por AIC). El complejo reemplaza a la
  referencia solo si su ventaja de índice C en la validación interna tiene un IC 95 % bootstrap
  que excluye 0 (parsimonia; Steyerberg, 2019, cap. 11).
- Evaluación en la prueba, una sola vez: índice C de concordancia (Harrell, IC por bootstrap); en
  tres momentos del semáforo (al vencer el plazo, a los 6 y a los 15 meses de vencido), con solo
  proyectos que ya cumplieron esa fecha: AUC, puntaje de Brier y calibración (intercepto y
  pendiente de Cox, 1958); distribución pronosticada vs observada por categoría (Kaplan-Meier).
- Fuga: el índice C del modelo final se compara entre proyectos con y sin alerta de prórroga o
  adición, porque la duración y el valor de Hermes son los vigentes, no los originales.
- Producto: para cada proyecto vigente, su semáforo actual y su pronóstico, condicionado a que aún
  no se ha liquidado.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import LogLogisticAFTFitter, LogNormalAFTFitter, WeibullAFTFitter
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score

from .m0_datos import DatosIntegrados
from .m4_portafolio import SMMLV, grupo_servicio, tipo_entidad
from .m1_tiempo import construir_poblacion
from .m2_actores import codificar_directores
from .base import CATEGORIAS, CORTAS, DIAS_MES, distribucion_km, limites_dias, plazo_dias, semaforo_actual

SEMILLA = 2026
CORTE_ENTRENAMIENTO = pd.Timestamp("2023-01-01")   # lo que se sabía en esta fecha entrena el modelo
CORTE_INTERNO = pd.Timestamp("2021-01-01")         # validación interna dentro del entrenamiento
B_BOOT = 300
PRIOR = 2                    # suavizado del historial del director (proyectos ficticios a la media)
MIN_NIVEL = 20               # categorías con menos proyectos en el entrenamiento se agrupan
GRILLA = np.arange(0, 4001, 5, dtype=float)       # días desde el fin para evaluar las curvas
PENALIZACION = 0.01

_TIPO = ["modalidad_g", "valor_g", "duracion_g"]
_CONTRATO = ["servicio", "tipo_entidad", "acuerdo_g", "fuente_g"]
_HISTORIAL = ["dir_previos", "dir_hist_n", "dir_hist_tasa", "dir_sin_historia", "ent_previos"]
CONJUNTOS = {
    "1. Tipo de proyecto": (_TIPO, []),
    "2. Tipo + contrato": (_TIPO + _CONTRATO, ["sin_entidad"]),
    "3. Tipo + contrato + historial": (_TIPO + _CONTRATO, ["sin_entidad"] + _HISTORIAL),
    "4. Anterior + sede y origen": (_TIPO + _CONTRATO + ["unidad", "origen_g"], ["sin_entidad"] + _HISTORIAL),
    "5. Anterior + año de inicio": (_TIPO + _CONTRATO + ["unidad", "origen_g"], ["sin_entidad"] + _HISTORIAL + ["anio_inicio"]),
}
REFERENCIA = "1. Tipo de proyecto"
REF_PREFERIDA = {"modalidad_g": "Educación continua", "valor_g": "Q1 (menor valor)", "duracion_g": "Hasta 3 meses",
                 "fuente_g": "Externa"}
NOMBRES = {
    "modalidad_g": "Modalidad (MODALIDAD)", "valor_g": "Valor en SMMLV (VALOR PROYECTO / salario mínimo del año de FECHA INICIO)",
    "duracion_g": "Duración pactada (FECHA FIN EJECUCION - FECHA INICIO)", "servicio": "Tipo de servicio (SUBMODALIDAD)",
    "tipo_entidad": "Tipo de entidad (ORDEN ENTIDAD)", "acuerdo_g": "Tipo de acuerdo (TIPO ACUERDO VOLUNTADES)",
    "fuente_g": "Fuente (FUENTE FINANCIACION)", "origen_g": "Origen (ORIGEN DE LA PROPUESTA)",
    "unidad": "Sede o facultad", "sin_entidad": "Sin entidad registrada (ENTIDAD CONTRATANTE sin NIT)",
    "anio_inicio": "Año de FECHA INICIO", "dir_previos": "Proyectos previos del director (log)",
    "dir_hist_n": "Proyectos del director con resultado conocido (log)",
    "dir_hist_tasa": "Historial del director: % liquidado dentro del plazo", "dir_sin_historia": "Director sin historial",
    "ent_previos": "Proyectos previos con la entidad (log)",
}
MOMENTOS = [(0, "Al vencer el plazo normativo"), (1, "A los 6 meses de vencido (fin de Alerta baja)"),
            (3, "A los 15 meses de vencido (entrada a Alerta alta)")]

DESCRIPCIONES = {
    "datos": "Población, partición temporal y, con Kaplan-Meier, en qué categoría del semáforo terminan liquidándose.",
    "seleccion_variables": "Índice C de cada conjunto de variables en la validación interna (lo sabido en 2021 vs lo sabido en 2023).",
    "desempeno": "Por modelo, en la prueba: índice C (IC 95 % bootstrap) y diferencia con la referencia.",
    "momentos": ("AUC, Brier y calibración (intercepto y pendiente) en tres momentos del semáforo, con proyectos que ya "
                 "cumplieron esa fecha."),
    "categorias": "Distribución por categoría del semáforo: pronosticada (promedio) vs observada (Kaplan-Meier) en la prueba.",
    "fuga_prorrogas": "Índice C del modelo final en la prueba, con y sin alertas de prórroga o adición (posible fuga).",
    "pronostico_vigentes": "Por sede: proyectos vigentes por categoría esperada; y los 50 con mayor probabilidad de Alerta alta o más.",
}


@dataclass
class Resultado:
    tablas: dict[str, pd.DataFrame]
    figuras: list[Path] = field(default_factory=list)
    lectura: str = ""
    vigentes: pd.DataFrame | None = None


# ----------------------------------------------------------------------------
# Paso 1. Datos y variables al inicio del proyecto
# ----------------------------------------------------------------------------

def _agrupar(s: pd.Series, top: int, otros: str = "Otro") -> pd.Series:
    s = s.fillna("Sin dato")
    tops = s.value_counts().head(top).index
    return s.where(s.isin(tops) | (s == "Sin dato"), otros)


def valor_smmlv(proy: pd.DataFrame) -> pd.Series:
    return proy["valor_proyecto"].where(proy["valor_proyecto"] > 1) / proy["fecha_inicio"].dt.year.map(SMMLV)


def _historia(df: pd.DataFrame, hist: pd.DataFrame, clave: str, p0: float):
    """Para cada proyecto: proyectos previos del mismo actor (inicio anterior) y, para el director,
    su historial con resultado conocido al iniciar (su plazo ya había vencido antes de este inicio)."""
    previos = np.zeros(len(df)); hn = np.zeros(len(df)); hk = np.zeros(len(df))
    grupos = {k: g for k, g in hist.dropna(subset=[clave]).groupby(clave)}
    for i, (k, ini) in enumerate(zip(df[clave].to_numpy(), df["fecha_inicio"].to_numpy())):
        g = grupos.get(k)
        if g is None or pd.isna(ini):
            continue
        previos[i] = (g["fecha_inicio"].to_numpy() < ini).sum()
        conocido = g["vence_plazo"].to_numpy() < ini
        hn[i] = conocido.sum()
        hk[i] = g["a_tiempo"].to_numpy()[conocido].sum()
    return previos, hn, (hk + PRIOR * p0) / (hn + PRIOR)


def construir_variables(d: DatosIntegrados, proy: pd.DataFrame, p0: float, cortes_valor) -> pd.DataFrame:
    """Variables conocidas al inicio de cada proyecto (columnas originales entre paréntesis en NOMBRES)."""
    x = proy.copy()
    anio = x["fecha_inicio"].dt.year
    smmlv = valor_smmlv(x)
    x["valor_g"] = pd.cut(smmlv, [-np.inf, *cortes_valor, np.inf],
                          labels=["Q1 (menor valor)", "Q2", "Q3", "Q4 (mayor valor)"]).astype(object).fillna("Sin dato")
    meses = (x["fecha_fin_ejecucion"] - x["fecha_inicio"]).dt.days / DIAS_MES
    meses = meses.where(meses >= 0)          # fin anterior al inicio: error de registro -> "Sin dato"
    x["duracion_g"] = pd.cut(meses, [-np.inf, 3, 6, 12, np.inf], labels=["Hasta 3 meses", "3 a 6 meses", "6 a 12 meses",
                                                                        "Más de 12 meses"]).astype(object).fillna("Sin dato")
    x["anio_inicio"] = anio.fillna(anio.median())
    mod = x["modalidad"].fillna("Otra")
    x["modalidad_g"] = np.select([mod.str.startswith("Educación Continua"), mod.str.startswith("Servicios Académicos")],
                                 ["Educación continua", "Servicios académicos"], "Otras modalidades")
    x["servicio"] = grupo_servicio(x["submodalidad"], x["modalidad"])
    x["tipo_entidad"] = tipo_entidad(x["orden_entidad"], x["tipologia_ecp"])
    x["acuerdo_g"] = _agrupar(x["tipo_acuerdo"], 6)
    x["origen_g"] = _agrupar(x["origen_propuesta"], 5)
    f = x["fuente_financiacion"].fillna("")
    x["fuente_g"] = np.select([f.str.contains("externa", case=False) & ~f.str.contains(",", regex=False),
                               f.str.contains("inscripciones", case=False) & ~f.str.contains(",", regex=False),
                               f.str.contains(",", regex=False), f.str.contains("interna", case=False)],
                              ["Externa", "Inscripciones y venta de servicios", "Mixta", "Interna"], "Sin dato")
    x["unidad"] = x["sede"] if d.sede is None else x["facultad"].fillna("Sin facultad")
    x["sin_entidad"] = x["entidad_documento"].isna().astype(float)
    if "plazo_dias" not in x:
        x["plazo_dias"] = plazo_dias(x)

    # Historia con todos los proyectos establecidos de Hermes
    h = d.proyectos[d.proyectos["establecido"].fillna(False) & d.proyectos["codigo_hermes"].notna()].copy()
    llave = codificar_directores(d).set_index("documento_director")["codigo"]
    h["director"] = h["documento_director"].map(llave)
    h["plazo_dias"] = plazo_dias(h)
    h["vence_plazo"] = h["fecha_fin_ejecucion"] + pd.to_timedelta(h["plazo_dias"], "D")
    h["a_tiempo"] = ((h["subestado"] == "Liquidado") & h["fecha_liquidacion"].notna()
                     & (h["fecha_liquidacion"] <= h["vence_plazo"])).astype(float)
    if "director" not in x:
        x["director"] = x["documento_director"].map(llave)
    prev, hn, tasa = _historia(x, h, "director", p0)
    x["dir_previos"], x["dir_hist_n"], x["dir_hist_tasa"] = np.log1p(prev), np.log1p(hn), tasa
    x["dir_sin_historia"] = (hn == 0).astype(float)
    x["ent_previos"] = np.log1p(_historia(x, h, "entidad_documento", p0)[0])
    return x


def censurar(df: pd.DataFrame, fecha) -> tuple[np.ndarray, np.ndarray]:
    """Tiempo (días desde el fin) y evento tal como se conocían en `fecha`: si la liquidación fue
    después, el proyecto queda censurado en esa fecha."""
    fecha = pd.Timestamp(fecha)
    liq = (df["evento"] == 1) & (df["fecha_liquidacion"] <= fecha)
    t = np.where(liq, df["dias"], (fecha - df["fecha_fin_ejecucion"]).dt.days)
    return np.clip(t.astype(float), 0, None), liq.to_numpy().astype(int)


def paso_datos(d: DatosIntegrados) -> tuple[pd.DataFrame, pd.DataFrame]:
    b, _ = construir_poblacion(d)
    b["prueba"] = b["fecha_fin_ejecucion"] >= CORTE_ENTRENAMIENTO
    tr = b[~b["prueba"]]
    vencido = tr["fecha_fin_ejecucion"] + pd.to_timedelta(tr["plazo_dias"], "D") < CORTE_ENTRENAMIENTO
    p0 = float(((tr["evento"] == 1) & (tr["dias"] <= tr["plazo_dias"]))[vencido].mean())
    cortes = valor_smmlv(tr).quantile([0.25, 0.5, 0.75]).to_numpy()
    b = construir_variables(d, b, p0, cortes)
    b.attrs.update(cortes_valor=cortes, p0=p0)
    filas = []
    for nombre, m, fecha in (("Entrenamiento: fin antes de 2023 (lo sabido el 1-ene-2023)", ~b["prueba"], CORTE_ENTRENAMIENTO),
                             ("Prueba: fin desde 2023 (lo sabido al corte)", b["prueba"], d.fecha_corte)):
        g = b[m].copy()
        g["dias"], g["evento"] = censurar(g, fecha)
        km = distribucion_km(g).iloc[0]
        filas.append({"parte": nombre, "proyectos": len(g), "liquidados": int(g["evento"].sum()),
                      "censurados": int((g["evento"] == 0).sum()),
                      **{f"{c}_%": km[f"{c}_%"] for c in CORTAS}})
    return b, pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# Paso 2. Modelos de supervivencia
# ----------------------------------------------------------------------------

def matriz(df: pd.DataFrame, conjunto: str, ref: dict | None = None, extra: list[str] | None = None):
    """Matriz de diseño. Categóricas: una columna por nivel (excepto la referencia); los niveles con
    menos de MIN_NIVEL proyectos en el entrenamiento se agrupan en 'otros'. Numéricas estandarizadas."""
    cat, num = CONJUNTOS[conjunto]
    num = num + (extra or [])
    X = pd.DataFrame(index=df.index)
    nuevo = ref is None
    if nuevo:
        ref = {"niveles": {}, "mapa": {}}
    for c in cat:
        v = df[c].astype(str)
        if nuevo:
            cuenta = v.value_counts()
            niveles = [n for n in cuenta.index if cuenta[n] >= MIN_NIVEL]
            # Referencia: la preferida si existe; si no, el nivel más frecuente que no sea "Sin dato"
            # (comparar contra el dato faltante no es interpretable)
            con_dato = [n for n in niveles if n != "Sin dato"] or niveles
            base = REF_PREFERIDA.get(c) if REF_PREFERIDA.get(c) in niveles else con_dato[0]
            ref["niveles"][c] = (base, [n for n in niveles if n != base], len(niveles) < len(cuenta))
        base, otros, hay_raros = ref["niveles"][c]
        for n in otros:
            X[f"{c}={n}"] = (v == n).astype(float)
            ref["mapa"][f"{c}={n}"] = (NOMBRES.get(c, c), f"{n} (vs {base})")
        if hay_raros:
            X[f"{c}=otros"] = (~v.isin([base] + otros)).astype(float)
            ref["mapa"][f"{c}=otros"] = (NOMBRES.get(c, c), f"otros poco frecuentes (vs {base})")
    for c in num:
        X[c] = df[c].astype(float)
    if nuevo:
        binarias = [c for c in num if set(X[c].dropna().unique()) <= {0.0, 1.0}]
        ref["medias"], ref["de"] = X[num].mean(), X[num].std().replace(0, 1)
        ref["medias"][binarias], ref["de"][binarias] = 0.0, 1.0      # las de sí/no no se estandarizan
        for c in num:
            ref["mapa"][c] = (NOMBRES.get(c, c), "sí (vs no)" if c in binarias else "por desviación estándar")
        ref["cols"] = [c for c in X.columns if X[c].std() > 0]
    if num:
        X[num] = (X[num] - ref["medias"]) / ref["de"]
    return X.reindex(columns=ref["cols"], fill_value=0.0), ref


@dataclass
class Modelo:
    nombre: str
    familia: str          # 'AFT' o 'Cox'
    distribucion: str
    conjunto: str
    fitter: object
    ref: dict
    extra: list = field(default_factory=list)
    aics: pd.DataFrame | None = None

    def supervivencia(self, df: pd.DataFrame) -> np.ndarray:
        """S(t) en la GRILLA de días desde el fin (n x len(GRILLA))."""
        X, _ = matriz(df, self.conjunto, self.ref, self.extra)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = self.fitter.predict_survival_function(X, times=GRILLA + 1)
        return np.clip(np.asarray(s).T, 0, 1)


AFTS = {"Log-logística": LogLogisticAFTFitter, "Weibull": WeibullAFTFitter, "Log-normal": LogNormalAFTFitter}


def ajustar(df, T, E, conjunto, familia="AFT", distribucion=None, nombre=None, extra=None) -> Modelo:
    X, ref = matriz(df, conjunto, None, extra)
    datos = X.assign(_t=np.asarray(T) + 1, _e=np.asarray(E))   # +1: el AFT necesita tiempos positivos
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if familia == "Cox":
            f = CoxPHFitter(penalizer=PENALIZACION).fit(datos, "_t", "_e")
            return Modelo(nombre or "Cox", "Cox", "", conjunto, f, ref, extra or [])
        dists = [distribucion] if distribucion else list(AFTS)
        ajustes = {}
        for dn in dists:
            try:
                ajustes[dn] = AFTS[dn](penalizer=PENALIZACION).fit(datos, "_t", "_e")
            except Exception:
                continue
    aics = pd.DataFrame([{"distribucion": dn, "AIC": round(m.AIC_, 1)} for dn, m in ajustes.items()]).sort_values("AIC")
    mejor = aics.iloc[0]["distribucion"]
    return Modelo(nombre or f"AFT {mejor}", "AFT", mejor, conjunto, ajustes[mejor], ref, extra or [], aics)


def mediana(S: np.ndarray) -> np.ndarray:
    """Días (desde el fin) en que S cae a 0,5; si no cae en la grilla, el máximo + 1."""
    debajo = S <= 0.5
    i = np.where(debajo.any(axis=1), debajo.argmax(axis=1), len(GRILLA) - 1)
    return np.where(debajo.any(axis=1), GRILLA[i], GRILLA[-1] + 1)


def _S_en(S: np.ndarray, t: np.ndarray) -> np.ndarray:
    """S de cada proyecto evaluada en sus propios tiempos t (matriz n x k), por interpolación."""
    return np.vstack([np.interp(t[i], GRILLA, S[i]) for i in range(len(S))])


def probabilidades(S: np.ndarray, plazo: np.ndarray, t_ahora: np.ndarray | None = None) -> np.ndarray:
    """Probabilidad de liquidarse en cada categoría del semáforo (n x 6). Con t_ahora (días ya
    transcurridos sin liquidar) se condiciona: P(T <= t | T > t_ahora)."""
    lim = limites_dias(plazo)                       # n x 5
    Sl = _S_en(S, lim)
    if t_ahora is not None:
        t_ahora = np.asarray(t_ahora, float)
        S0 = np.maximum(_S_en(S, t_ahora[:, None])[:, 0], 1e-9)
        Sl = np.where(lim <= t_ahora[:, None], 1.0, np.minimum(Sl / S0[:, None], 1.0))
    F = 1 - Sl
    return np.diff(np.c_[np.zeros(len(F)), F, np.ones(len(F))], axis=1)


def paso_seleccion(b: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Validación interna: ajuste con lo sabido el 1-ene-2021 (fin antes de 2021) y validación con lo
    sabido el 1-ene-2023 en los que terminaron en 2021-2022. Se elige el conjunto con mayor índice C."""
    a = b[b["fecha_fin_ejecucion"] < CORTE_INTERNO]
    v = b[(b["fecha_fin_ejecucion"] >= CORTE_INTERNO) & (b["fecha_fin_ejecucion"] < CORTE_ENTRENAMIENTO)]
    Ta, Ea = censurar(a, CORTE_INTERNO)
    Tv, Ev = censurar(v, CORTE_ENTRENAMIENTO)
    filas = []
    for conj in CONJUNTOS:
        m = ajustar(a, Ta, Ea, conj, "AFT", "Log-logística")
        filas.append({"conjunto_de_variables": conj,
                      "indice_C_validacion": round(concordance_index(Tv, mediana(m.supervivencia(v)), Ev), 3)})
    t = pd.DataFrame(filas)
    t.attrs["n"] = (len(a), len(v))
    conjunto = t.loc[t["indice_C_validacion"].idxmax(), "conjunto_de_variables"]
    # Modelo final elegido aquí, con la validación interna y sin mirar la prueba: referencia y AFT
    # con el conjunto elegido. Regla: el complejo reemplaza a la referencia solo si su ventaja de
    # índice C en la validación interna tiene un IC 95 % bootstrap que excluye 0 (parsimonia;
    # Steyerberg, 2019, cap. 11). La prueba se usa una sola vez, después.
    mods = {NOMBRE_REF: ajustar(a, Ta, Ea, REFERENCIA, "AFT", "Log-logística", NOMBRE_REF)}
    aft = ajustar(a, Ta, Ea, conjunto, "AFT")
    mods[aft.nombre] = aft
    rng = np.random.default_rng(SEMILLA)
    idx = [rng.integers(0, len(Tv), len(Tv)) for _ in range(B_BOOT)]
    punt = {n: mediana(m.supervivencia(v)) for n, m in mods.items()}
    boot = {n: np.array([concordance_index(Tv[i], sc[i], Ev[i]) for i in idx]) for n, sc in punt.items()}
    complejo = aft.nombre
    d_ref = boot[complejo] - boot[NOMBRE_REF]
    elegido = complejo if np.percentile(d_ref, 2.5) > 0 else NOMBRE_REF
    comp = pd.DataFrame([{"modelo": n, "indice_C_validacion_interna": round(concordance_index(Tv, sc, Ev), 3),
                          "C_IC95": f"{np.percentile(boot[n], 2.5):.3f} a {np.percentile(boot[n], 97.5):.3f}",
                          "diferencia_vs_referencia": "" if n == NOMBRE_REF else
                          f"{np.mean(boot[n] - boot[NOMBRE_REF]):+.3f} ({np.percentile(boot[n] - boot[NOMBRE_REF], 2.5):+.3f} a "
                          f"{np.percentile(boot[n] - boot[NOMBRE_REF], 97.5):+.3f})",
                          "elegido": "Sí" if n == elegido else ""} for n, sc in punt.items()])
    t.attrs.update(eleccion=comp, elegido_tipo=("referencia" if elegido == NOMBRE_REF else "AFT"),
                   complejo=complejo)
    return t, conjunto


@dataclass
class Evaluacion:
    modelos: dict
    S: dict                 # supervivencia en la prueba por modelo
    desempeno: pd.DataFrame
    momentos: pd.DataFrame
    categorias: pd.DataFrame
    elegido: str
    boot: dict


NOMBRE_REF = "Referencia (AFT, solo tipo de proyecto)"


def calibracion(y: np.ndarray, p: np.ndarray) -> dict:
    """Puntaje de Brier (Brier, 1950; 0 = perfecto) y calibración de Cox (1958): regresión logística
    de y sobre logit(p). Pendiente 1 e intercepto 0 = bien calibrado; pendiente < 1 = pronósticos
    demasiado extremos; intercepto > 0 = el modelo subestima la proporción."""
    import statsmodels.api as sm
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    out = {"Brier": round(float(np.mean((p - y) ** 2)), 4)}
    try:
        lp = np.log(p / (1 - p))
        m = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
        mi = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit()
        out.update(pendiente_calibracion=round(float(m.params[1]), 3),
                   intercepto_calibracion=round(float(mi.params[0]), 3))
    except Exception:
        out.update(pendiente_calibracion=np.nan, intercepto_calibracion=np.nan)
    return out


def paso_modelos(b: pd.DataFrame, conjunto: str, corte, elegido_tipo: str = "referencia") -> Evaluacion:
    """Reentrena con todo el entrenamiento y evalúa una sola vez en la prueba. El modelo final ya
    viene elegido por la validación interna (elegido_tipo); la prueba no interviene en la decisión."""
    tr, te = b[~b["prueba"]], b[b["prueba"]]
    Ttr, Etr = censurar(tr, CORTE_ENTRENAMIENTO)
    Tte, Ete = te["dias"].to_numpy(float), te["evento"].to_numpy(int)
    modelos = {NOMBRE_REF: ajustar(tr, Ttr, Etr, REFERENCIA, "AFT", "Log-logística", NOMBRE_REF)}
    aft = ajustar(tr, Ttr, Etr, conjunto, "AFT")
    modelos[aft.nombre] = aft
    S = {n: m.supervivencia(te) for n, m in modelos.items()}
    rng = np.random.default_rng(SEMILLA)
    idx = [rng.integers(0, len(Tte), len(Tte)) for _ in range(B_BOOT)]
    puntaje = {n: mediana(s) for n, s in S.items()}
    boot = {n: np.array([concordance_index(Tte[i], sc[i], Ete[i]) for i in idx]) for n, sc in puntaje.items()}
    c_ref = concordance_index(Tte, puntaje[NOMBRE_REF], Ete)
    filas = []
    for n, sc in puntaje.items():
        c = concordance_index(Tte, sc, Ete)
        dif = boot[n] - boot[NOMBRE_REF]
        filas.append({"modelo": n, "variables": modelos[n].conjunto, "indice_C": round(c, 3),
                      "C_IC95": f"{np.percentile(boot[n], 2.5):.3f} a {np.percentile(boot[n], 97.5):.3f}",
                      "diferencia_vs_referencia": "" if n == NOMBRE_REF else
                      f"{c - c_ref:+.3f} ({np.percentile(dif, 2.5):+.3f} a {np.percentile(dif, 97.5):+.3f})"})
    des = pd.DataFrame(filas)
    complejo = aft.nombre
    elegido = {"referencia": NOMBRE_REF, "AFT": aft.nombre}[elegido_tipo]
    des["elegido"] = np.where(des["modelo"] == elegido, "Sí", "")
    boot["_complejo"] = complejo

    # Momentos del semáforo: solo proyectos que ya cumplieron esa fecha (sin censura)
    plazo = te["plazo_dias"].to_numpy(float)
    lim = limites_dias(plazo)
    mom = []
    for k, nombre in MOMENTOS:
        hasta = lim[:, k]
        elig = (te["fecha_fin_ejecucion"] + pd.to_timedelta(hasta, "D") <= pd.Timestamp(corte)).to_numpy()
        y = ((Ete == 1) & (Tte <= hasta))[elig].astype(int)
        pron = {n: 1 - _S_en(S[n][elig], hasta[elig][:, None])[:, 0] for n in dict.fromkeys((elegido, NOMBRE_REF))}
        for n, p in pron.items():
            mom.append({"momento": nombre, "modelo": n, "proyectos": int(elig.sum()),
                        "liquidado_observado_%": round(y.mean() * 100, 1),
                        "liquidado_pronosticado_%": round(p.mean() * 100, 1),
                        "AUC": round(roc_auc_score(y, p), 3) if 0 < y.sum() < len(y) else np.nan,
                        **calibracion(y, p)})
    momentos = pd.DataFrame(mom)

    obs = distribucion_km(te).iloc[0]
    pr = probabilidades(S[elegido], plazo).mean(axis=0) * 100
    categorias = pd.DataFrame({"categoria": CATEGORIAS, "pronosticado_%": pr.round(1),
                               "observado_KM_%": [obs[f"{c}_%"] for c in CORTAS]})
    return Evaluacion(modelos, S, des, momentos, categorias, elegido, boot)


# ----------------------------------------------------------------------------
# Paso 3. Fuga por prórrogas y adiciones
# ----------------------------------------------------------------------------

TIPOS_ALERTA = {"retraso": ["ALERTAS RETRASO TECNICO", "ALERTAS RETRASO FINANCIERO"], "prorrogas": ["ALERTA PRORROGAS"],
                "adiciones": ["ALERTA ADICIONES"]}


def paso_fuga(d: DatosIntegrados, b: pd.DataFrame, ev: Evaluacion) -> pd.DataFrame | None:
    """Posible fuga de información: la duración y el valor de Hermes son los vigentes, que ya
    incluyen prórrogas y adiciones (Hermes no guarda las fechas ni el valor originales). Si esa
    información futura ayudara al modelo, el desempeño sería mejor justo en los proyectos que la
    tuvieron. Se compara el índice C del modelo final en la prueba entre proyectos con y sin alerta
    de prórroga o adición durante la ejecución (IC 95 % bootstrap)."""
    if d.alertas is None:
        return None
    te = b[b["prueba"]].reset_index(drop=True)
    a = d.alertas[d.alertas["tipo_alerta"].isin(TIPOS_ALERTA["prorrogas"] + TIPOS_ALERTA["adiciones"])]
    a = a.merge(te[["codigo_hermes", "fecha_inicio", "fecha_fin_ejecucion"]], on="codigo_hermes")
    a = a[(a["fecha_evento"] >= a["fecha_inicio"]) & (a["fecha_evento"] <= a["fecha_fin_ejecucion"])]
    con = te["codigo_hermes"].isin(a["codigo_hermes"]).to_numpy()
    T, E = te["dias"].to_numpy(float), te["evento"].to_numpy(int)
    sc = mediana(ev.S[ev.elegido])
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for nombre, m in (("Con alerta de prórroga o adición", con), ("Sin alerta de prórroga o adición", ~con),
                      ("Todos los proyectos de prueba", np.ones(len(te), bool))):
        if m.sum() < 30 or E[m].sum() < 10:
            filas.append({"grupo": nombre, "proyectos": int(m.sum()), "indice_C": np.nan, "C_IC95": "pocos datos"})
            continue
        Tm, Em, Sm = T[m], E[m], sc[m]
        bs = [concordance_index(Tm[i], Sm[i], Em[i]) for i in (rng.integers(0, len(Tm), len(Tm)) for _ in range(B_BOOT))]
        filas.append({"grupo": nombre, "proyectos": int(m.sum()), "liquidados": int(Em.sum()),
                      "indice_C": round(concordance_index(Tm, Sm, Em), 3),
                      "C_IC95": f"{np.percentile(bs, 2.5):.3f} a {np.percentile(bs, 97.5):.3f}"})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# Paso 4. Pronóstico de los proyectos vigentes
# ----------------------------------------------------------------------------

def paso_vigentes(d: DatosIntegrados, b: pd.DataFrame, ev: Evaluacion) -> tuple[pd.DataFrame, pd.DataFrame, Modelo]:
    """Reajusta el modelo elegido con todos los datos (censurados al corte) y pronostica para cada
    proyecto establecido sin liquidar, condicionado a que no se ha liquidado hasta hoy."""
    e = ev.modelos[ev.elegido]
    final = ajustar(b, b["dias"].to_numpy(float), b["evento"].to_numpy(int), e.conjunto, e.familia,
                    e.distribucion or None, e.nombre)
    p = d.proyectos
    v = p[p["establecido"].fillna(False) & p["codigo_hermes"].notna() & (p["subestado"] != "Liquidado")
          & p["fecha_inicio"].notna() & p["fecha_fin_ejecucion"].notna()].copy()
    v["plazo_dias"] = plazo_dias(v)
    v = construir_variables(d, v, b.attrs["p0"], b.attrs["cortes_valor"])
    t_ahora = np.clip((d.fecha_corte - v["fecha_fin_ejecucion"]).dt.days.to_numpy(float), 0, None)
    P = probabilidades(final.supervivencia(v), v["plazo_dias"].to_numpy(float), t_ahora)
    esperada = np.array(CATEGORIAS)[np.argmax(np.cumsum(P, axis=1) >= 0.5, axis=1)]
    sem = semaforo_actual(v, d.fecha_corte)
    out = v[["codigo_hermes", "sede", "facultad", "director", "modalidad", "submodalidad", "valor_proyecto",
             "fecha_inicio", "fecha_fin_ejecucion", "fecha_liquidacion_quipu"]].copy()
    out["entidad"] = v["entidad_documento"].map(d.entidades["nombre"]) if d.entidades is not None else v["entidad_nombre"]
    out["semaforo_hoy_fin_ejecucion"] = sem["alerta_fin_ejecucion"]
    out["semaforo_hoy_liquidacion_quipu"] = sem["alerta_liquidacion_quipu"]
    for i, c in enumerate(CORTAS):
        out[f"prob_{c}_%"] = (P[:, i] * 100).round(1)
    out["prob_alta_o_extemporanea_%"] = ((P[:, 4] + P[:, 5]) * 100).round(1)
    out["categoria_esperada_al_liquidar"] = esperada
    out = out.sort_values("prob_alta_o_extemporanea_%", ascending=False).reset_index(drop=True)
    resumen = pd.crosstab(out["sede"], out["categoria_esperada_al_liquidar"], margins=True, margins_name="Total")
    resumen = resumen.reindex(columns=[c for c in CATEGORIAS + ["Total"] if c in resumen.columns], fill_value=0)
    medias = out.groupby("sede")["prob_alta_o_extemporanea_%"].mean().round(1)
    resumen["prob_media_alta_o_extemporanea_%"] = [medias.get(s, round(out["prob_alta_o_extemporanea_%"].mean(), 1))
                                                   for s in resumen.index]
    return out, resumen.reset_index(), final


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def _estilo():
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})   # 300 ppp: calidad de impresión


ETIQUETAS = ["Dentro del\nplazo", "Baja\n(<= 6 m)", "Media\n(<= 10 m)", "Media alta\n(<= 15 m)", "Alta\n(<= 25 m)",
             "Extempo-\nraneidad"]


def fig_categorias(ev: Evaluacion):
    """Distribución por categoría del semáforo en la prueba: pronosticada vs observada."""
    _estilo()
    c = ev.categorias
    x = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.bar(x - 0.2, c["observado_KM_%"], 0.4, color="#9e9e9e", label="Observado (Kaplan-Meier)")
    ax.bar(x + 0.2, c["pronosticado_%"], 0.4, color="#1f4e79", label=f"Pronosticado ({ev.elegido})")
    for i, (o, p_) in enumerate(zip(c["observado_KM_%"], c["pronosticado_%"])):
        ax.text(i - 0.2, o + 0.8, f"{o:.0f}", ha="center", fontsize=7.5)
        ax.text(i + 0.2, p_ + 0.8, f"{p_:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(ETIQUETAS, fontsize=8)
    ax.set_ylabel("% de proyectos")
    ax.set_title("Categoría del semáforo de liquidación en que se liquidan los proyectos de prueba (fin desde 2023)", fontsize=9)
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Ejecución
# ----------------------------------------------------------------------------

def ejecutar(d: DatosIntegrados, carpeta: Path) -> Resultado:
    b, datos = paso_datos(d)
    seleccion, conjunto = paso_seleccion(b)
    ev = paso_modelos(b, conjunto, d.fecha_corte, seleccion.attrs["elegido_tipo"])
    fuga = paso_fuga(d, b, ev)
    lista, resumen, final = paso_vigentes(d, b, ev)

    carpeta.mkdir(parents=True, exist_ok=True)
    fig = fig_categorias(ev)
    figuras = [carpeta / "1_categorias_pronostico_vs_observado.png"]
    fig.savefig(figuras[-1]); plt.close(fig)

    tablas = {"datos": datos, "seleccion_variables": seleccion, "eleccion_modelo": seleccion.attrs["eleccion"],
              "desempeno": ev.desempeno, "momentos": ev.momentos, "categorias": ev.categorias}
    if fuga is not None:
        tablas["fuga_prorrogas"] = fuga
    tablas["pronostico_vigentes"] = (resumen, lista.head(50))
    lectura = _lectura(d, datos, seleccion, conjunto, ev, fuga, lista, resumen)
    return Resultado(tablas, figuras, lectura, lista)


def _lectura(d, datos, seleccion, conjunto, ev, fuga, lista, resumen) -> str:
    sel = seleccion.set_index("conjunto_de_variables")
    ele = seleccion.attrs["eleccion"].set_index("modelo")
    des = ev.desempeno.set_index("modelo")
    eleg = ev.elegido
    fila = des.loc[eleg]
    na, nv = seleccion.attrs["n"]
    fuga_txt = ""
    if fuga is not None and len(fuga) == 3 and fuga["indice_C"].notna().all():
        fuga_txt = (f"- Fuga por prórrogas: índice C {fuga.iloc[0]['indice_C']:.3f} con alerta de prórroga o adición "
                    f"frente a {fuga.iloc[1]['indice_C']:.3f} sin ella (hoja fuga_prorrogas): la duración vigente "
                    "beneficia al modelo en los proyectos modificados.\n")
    return f"""M3 ALERTA TEMPRANA - LECTURA DE RESULTADOS
Corte de datos: {d.fecha_corte.date()}.

1. PREGUNTA
¿Se puede anticipar, al iniciar un proyecto, en qué categoría de la Matriz se liquidará?

2. VALIDACIÓN INTERNA (hojas seleccion_variables y eleccion_modelo)
- Partición temporal: entrena con fin antes de 2021 ({na}), valida con 2021-2022 ({nv}); la prueba
  (fin desde 2023) se usa una sola vez al final.
- Conjunto elegido: {conjunto} (índice C {sel.loc[conjunto, 'indice_C_validacion']:.3f}).
- Modelo final: {eleg} (ver eleccion_modelo; el complejo reemplaza a la referencia solo si su
  ventaja tiene IC bootstrap que excluye 0).

3. PRUEBA, UNA SOLA VEZ (hojas desempeno, momentos y categorias; figura 1)
- Índice C en la prueba: {fila['indice_C']:.3f} (IC 95 %: {fila['C_IC95']}).
- La hoja momentos da AUC, Brier y calibración en tres momentos del semáforo.
{fuga_txt}
4. PROYECTOS VIGENTES (hoja pronostico_vigentes y CSV)
- {len(lista)} proyectos vigentes con pronóstico condicionado a que no se han liquidado; los 50 de
  mayor probabilidad de Alerta alta o extemporaneidad están en la hoja.
"""
