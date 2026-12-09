"""M5. Alerta temprana: ¿se puede anticipar, al iniciar un proyecto, que no se liquidará a tiempo?

Diseño
- Población: la de M4 para el indicador principal (proyectos establecidos que terminaron
  ejecución desde 2018 y hace al menos 12 meses).
- Resultado (y = 1): REZAGO = no liquidado en los 12 meses siguientes al fin de la ejecución.
- Variables: solo información disponible al iniciar el proyecto (sin fuga de información):
  modalidad, tipo de servicio, valor (SMMLV), duración pactada, tipo de entidad, tipo de
  acuerdo, origen, fuente de financiación, sede (o facultad con una sede), año de inicio,
  experiencia del director (proyectos previos) y su historial (proporción de sus proyectos
  anteriores liquidados en 12 meses, solo de los que ya se conocía el resultado al iniciar este,
  suavizada hacia la media para no premiar ni castigar historiales cortos) y recurrencia de la
  entidad.
- Validación temporal: se entrena con proyectos que terminaron en 2018-2022 y se evalúa con los
  que terminaron desde 2023, como se usaría en la práctica (predecir el futuro con el pasado).
- Selección de variables sin mirar la prueba: dentro del entrenamiento se ajusta con 2018-2020 y
  se valida con 2021-2022 cada conjunto de variables (tipo de proyecto; + contrato; + historial
  de director y entidad; + sede y origen; + año). Cada modelo usa el conjunto con mejor AUC en esa
  validación interna. Así se detectan relaciones que cambian con el tiempo (deriva del concepto).
- Modelos: referencia (solo tipo de proyecto, el ajuste de M4), regresión logística, LASSO
  (logística con penalización L1, elige variables; lambda por validación cruzada) y bosque
  aleatorio (Random Forest).
- Métricas en la prueba: AUC con IC por bootstrap, Brier, calibración (intercepto y pendiente),
  y tasa real de rezago por nivel de riesgo (terciles definidos en el entrenamiento).
- Elección: LASSO, salvo que el bosque aleatorio sea mejor con diferencia de AUC significativa
  (IC que no incluye 0): a igual desempeño se prefiere el modelo interpretable.
- Alertas de Hermes (sensibilidad): existen desde octubre de 2021 y su parametrización falla.
  Se mide si el número de alertas durante la ejecución agrega capacidad predictiva.
- Producto: riesgo de los proyectos vigentes (aún no liquidados y sin 12 meses desde su fin).
"""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .estadistica import wilson
from .integracion import DatosIntegrados
from .m1_capacidades import SMMLV, grupo_servicio, tipo_entidad
from .m4_indicadores import codificar_directores, paso_poblacion

SEMILLA = 2026
ANIO_PRUEBA = 2023            # proyectos que terminaron desde este año: prueba
INICIO_ALERTAS = pd.Timestamp("2022-07-01")  # fin desde aquí: al menos 8 meses con alertas registradas
B_BOOT = 1000
PRIOR = 2                     # fuerza del suavizado del historial del director (proyectos ficticios)

ANIO_VALIDACION = 2021        # dentro del entrenamiento: fin desde este año = validación interna
_TIPO = ["modalidad_g", "valor_g", "duracion_g"]
_CONTRATO = ["servicio", "tipo_entidad", "acuerdo_g", "fuente_g"]
_HISTORIAL = ["dir_previos", "dir_hist_n", "dir_hist_tasa", "dir_sin_historia", "ent_previos"]
CONJUNTOS = {  # nombre: (categóricas, numéricas)
    "1. Tipo de proyecto": (_TIPO, []),
    "2. Tipo + contrato": (_TIPO + _CONTRATO, ["sin_entidad"]),
    "3. Tipo + contrato + historial": (_TIPO + _CONTRATO, ["sin_entidad"] + _HISTORIAL),
    "4. Anterior + sede y origen": (_TIPO + _CONTRATO + ["unidad", "origen_g"], ["sin_entidad"] + _HISTORIAL),
    "5. Anterior + año de inicio": (_TIPO + _CONTRATO + ["unidad", "origen_g"], ["sin_entidad"] + _HISTORIAL + ["anio_inicio"]),
}
REFERENCIA = "1. Tipo de proyecto"
CATEGORICAS, NUMERICAS = CONJUNTOS["5. Anterior + año de inicio"]
NOMBRES = {
    "valor_g": "Valor (cuartil en SMMLV)", "duracion_g": "Duración pactada",
    "modalidad_g": "Modalidad", "servicio": "Tipo de servicio", "tipo_entidad": "Tipo de entidad",
    "acuerdo_g": "Tipo de acuerdo", "origen_g": "Origen de la propuesta", "fuente_g": "Fuente de financiación",
    "unidad": "Sede o facultad", "log_valor": "Valor (log SMMLV)", "valor_falta": "Valor sin dato",
    "log_duracion": "Duración pactada (log meses)", "anio_inicio": "Año de inicio",
    "dir_previos": "Proyectos previos del director (log)", "dir_hist_n": "Proyectos del director con resultado conocido (log)",
    "dir_hist_tasa": "Historial del director: % liquidado en 12 meses", "dir_sin_historia": "Director sin historial",
    "ent_previos": "Proyectos previos con la entidad (log)", "sin_entidad": "Sin entidad registrada",
}

DESCRIPCIONES = {
    "datos": "Población, partición temporal (entrenamiento / prueba) y proporción de rezago en cada parte.",
    "seleccion_variables": "AUC de cada conjunto de variables en la validación interna (fin 2018-2020 vs 2021-2022).",
    "desempeno": "Por modelo, en la prueba: AUC (IC 95 % bootstrap), diferencia con la referencia, Brier y calibración.",
    "niveles_riesgo": "Rezago real en la prueba según el nivel de riesgo asignado (terciles del entrenamiento).",
    "importancia": "Importancia por permutación en la prueba: cuánto baja el AUC al desordenar cada variable.",
    "coeficientes": "LASSO final: variables elegidas, dirección y razón de odds (por desviación estándar o categoría).",
    "alertas": "Sensibilidad: ¿las alertas de Hermes durante la ejecución mejoran la predicción?",
    "riesgo_vigentes": "Resumen por sede de los proyectos vigentes por nivel de riesgo y los 50 de mayor riesgo.",
}


@dataclass
class Resultado:
    tablas: dict[str, pd.DataFrame]
    figuras: list[Path] = field(default_factory=list)
    lectura: str = ""
    vigentes: pd.DataFrame | None = None


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------

_NUEVA_API = inspect.signature(LogisticRegression).parameters["penalty"].default == "deprecated"


def _logistica(C: float = 1.0, l1: bool = False) -> LogisticRegression:
    """Regresión logística compatible con scikit-learn antes y después de la versión 1.8."""
    if l1:
        kw = {"l1_ratio": 1.0} if _NUEVA_API else {"penalty": "l1"}
        return LogisticRegression(C=C, solver="saga", max_iter=5000, **kw)
    return LogisticRegression(C=C, max_iter=5000)


def _preproceso(cat, num):
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), cat),
        ("num", StandardScaler(), num)])


def _agrupar(s: pd.Series, top: int, otros: str = "Otro") -> pd.Series:
    s = s.fillna("Sin dato")
    tops = s.value_counts().head(top).index
    return s.where(s.isin(tops) | (s == "Sin dato"), otros)


# ----------------------------------------------------------------------------
# Paso 1. Variables al inicio del proyecto
# ----------------------------------------------------------------------------

def _historia(df: pd.DataFrame, hist: pd.DataFrame, clave: str, p0: float):
    """Para cada proyecto de df: proyectos previos del mismo actor (inicio anterior) y, para el
    director, su historial con resultado conocido al iniciar (fin + 365 días antes del inicio)."""
    previos = np.zeros(len(df)); hn = np.zeros(len(df)); hk = np.zeros(len(df))
    grupos = {k: g for k, g in hist.dropna(subset=[clave]).groupby(clave)}
    for i, (k, ini) in enumerate(zip(df[clave].to_numpy(), df["fecha_inicio"].to_numpy())):
        g = grupos.get(k)
        if g is None or pd.isna(ini):
            continue
        previos[i] = (g["fecha_inicio"].to_numpy() < ini).sum()
        conocido = (g["fin_mas_12m"].to_numpy() < ini)
        hn[i] = conocido.sum()
        hk[i] = g["exito_12m"].to_numpy()[conocido].sum()
    tasa = (hk + PRIOR * p0) / (hn + PRIOR)
    return previos, hn, tasa


def valor_smmlv(proy: pd.DataFrame) -> pd.Series:
    return proy["valor_proyecto"].where(proy["valor_proyecto"] > 1) / proy["fecha_inicio"].dt.year.map(SMMLV)


def construir_variables(d: DatosIntegrados, proy: pd.DataFrame, p0: float, cortes_valor) -> pd.DataFrame:
    """Variables conocidas al inicio de cada proyecto de `proy`. cortes_valor: cuartiles del valor
    (SMMLV) en el entrenamiento, para clasificar igual a los proyectos nuevos."""
    x = proy.copy()
    anio = x["fecha_inicio"].dt.year
    smmlv = valor_smmlv(x)
    x["valor_g"] = pd.cut(smmlv, [-np.inf, *cortes_valor, np.inf],
                          labels=["Q1 (menor valor)", "Q2", "Q3", "Q4 (mayor valor)"]).astype(object).fillna("Sin dato")
    meses0 = (x["fecha_fin_ejecucion"] - x["fecha_inicio"]).dt.days / 30.4
    x["duracion_g"] = pd.cut(meses0, [-np.inf, 3, 6, 12, np.inf], labels=["Hasta 3 meses", "3 a 6 meses", "6 a 12 meses",
                                                                         "Más de 12 meses"]).astype(object).fillna("Sin dato")
    x["valor_falta"] = smmlv.isna().astype(float)
    x["log_valor"] = np.log1p(smmlv).fillna(np.log1p(smmlv).median())
    meses = (x["fecha_fin_ejecucion"] - x["fecha_inicio"]).dt.days / 30.4
    x["log_duracion"] = np.log1p(meses.clip(lower=0)).fillna(np.log1p(meses.clip(lower=0)).median())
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

    # Historia: todos los proyectos establecidos de Hermes
    h = d.proyectos[d.proyectos["establecido"].fillna(False) & d.proyectos["codigo_hermes"].notna()].copy()
    llave = codificar_directores(d).set_index("documento_director")["codigo"]
    h["director"] = h["documento_director"].map(llave)
    h["fin_mas_12m"] = h["fecha_fin_ejecucion"] + pd.Timedelta(days=365)
    h["exito_12m"] = ((h["subestado"] == "Liquidado") & h["fecha_liquidacion"].notna()
                      & ((h["fecha_liquidacion"] - h["fecha_fin_ejecucion"]).dt.days <= 365)).astype(float)
    if "director" not in x:
        x["director"] = x["documento_director"].map(llave)
    prev, hn, tasa = _historia(x, h, "director", p0)
    x["dir_previos"], x["dir_hist_n"], x["dir_hist_tasa"] = np.log1p(prev), np.log1p(hn), tasa
    x["dir_sin_historia"] = (hn == 0).astype(float)
    pe, _, _ = _historia(x, h, "entidad_documento", p0)
    x["ent_previos"] = np.log1p(pe)
    return x


def paso_datos(d: DatosIntegrados) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Población con resultado (rezago) y variables, y tabla de la partición temporal."""
    df, _, _ = paso_poblacion(d)
    b = df[df["base_liquidacion_12m"]].copy()
    b["rezago"] = 1 - b["liquidacion_12m"]
    b["prueba"] = b["fecha_fin_ejecucion"].dt.year >= ANIO_PRUEBA
    p0 = float(b.loc[~b["prueba"], "liquidacion_12m"].mean())
    cortes = valor_smmlv(b[~b["prueba"]]).quantile([0.25, 0.5, 0.75]).to_numpy()
    b = construir_variables(d, b, p0, cortes)
    b.attrs["cortes_valor"] = cortes
    filas = []
    for nombre, m in (("Entrenamiento (fin 2018-%d)" % (ANIO_PRUEBA - 1), ~b["prueba"]),
                      ("Prueba (fin desde %d)" % ANIO_PRUEBA, b["prueba"]), ("Total", b["prueba"] | ~b["prueba"])):
        p, li, ls = wilson(int(b.loc[m, "rezago"].sum()), int(m.sum()))
        filas.append({"parte": nombre, "proyectos": int(m.sum()), "con_rezago": int(b.loc[m, "rezago"].sum()),
                      "rezago_IC95": f"{p * 100:.1f} % ({li * 100:.1f} a {ls * 100:.1f})"})
    return b, pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# Paso 2. Modelos con validación temporal
# ----------------------------------------------------------------------------

def _bosque():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=10, max_features="sqrt", n_jobs=-1,
                                  random_state=SEMILLA)


def modelo(familia: str, conjunto: str):
    """Modelo sin ajustar de una familia con un conjunto de variables."""
    cat, num = CONJUNTOS[conjunto]
    pre = _preproceso(cat, num)
    if familia == "Bosque aleatorio":
        return Pipeline([("pre", pre), ("m", _bosque())])
    if familia == "LASSO (logística L1)":
        return GridSearchCV(Pipeline([("pre", pre), ("m", _logistica(l1=True))]), {"m__C": np.logspace(-2.5, 1, 15)},
                            scoring="neg_log_loss", cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA))
    return Pipeline([("pre", pre), ("m", _logistica(C=1e6))])


FAMILIAS = ["Regresión logística", "LASSO (logística L1)", "Bosque aleatorio"]
NOMBRE_REF = "Referencia (solo tipo de proyecto)"


def paso_seleccion(b: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Validación interna dentro del entrenamiento: ajuste con fin 2018-2020, validación con
    2021-2022. Para cada familia se elige el conjunto de variables con mayor AUC."""
    tr = b[~b["prueba"]]
    anio = tr["fecha_fin_ejecucion"].dt.year
    a, v = tr[anio < ANIO_VALIDACION], tr[anio >= ANIO_VALIDACION]
    filas, elegidos = [], {}
    if len(a) < 100 or len(v) < 50 or v["rezago"].nunique() < 2 or a["rezago"].nunique() < 2:
        t = pd.DataFrame([{"conjunto_de_variables": c, **{fam: np.nan for fam in FAMILIAS}} for c in CONJUNTOS])
        t.attrs["n"] = (len(a), len(v))
        t.attrs["sin_validacion"] = True
        return t, {fam: "2. Tipo + contrato" for fam in FAMILIAS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for conj in CONJUNTOS:
            fila = {"conjunto_de_variables": conj}
            for fam in FAMILIAS:
                m = modelo(fam, conj).fit(a, a["rezago"].to_numpy())
                fila[fam] = round(roc_auc_score(v["rezago"], m.predict_proba(v)[:, 1]), 3)
            filas.append(fila)
    t = pd.DataFrame(filas)
    for fam in FAMILIAS:
        elegidos[fam] = t.loc[t[fam].idxmax(), "conjunto_de_variables"]
    t.attrs["n"] = (len(a), len(v))
    return t, elegidos


def calibracion(y, p) -> tuple[float, float]:
    """Intercepto y pendiente de calibración: regresión logística de y sobre logit(p).
    Ideal: intercepto 0 y pendiente 1. Pendiente < 1: predicciones demasiado extremas."""
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    return float(r.params[0]), float(r.params[1])


@dataclass
class Evaluacion:
    ajustados: dict
    pred: dict              # probabilidades en la prueba
    pred_ent: dict          # probabilidades en el entrenamiento (para cortes de riesgo)
    desempeno: pd.DataFrame
    elegido: str
    boot_auc: dict
    conjunto: str = ""
    conjunto_lasso: str = ""


def paso_modelos(b: pd.DataFrame, elegidos: dict[str, str]) -> Evaluacion:
    tr, te = b[~b["prueba"]], b[b["prueba"]]
    ytr, yte = tr["rezago"].to_numpy(), te["rezago"].to_numpy()
    ajustados, pred, pred_ent = {}, {}, {}
    especificacion = {NOMBRE_REF: ("Regresión logística", REFERENCIA), **{f: (f, c) for f, c in elegidos.items()}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for nombre, (fam, conj) in especificacion.items():
            m = modelo(fam, conj)
            m.fit(tr, ytr)
            ajustados[nombre] = m
            pred[nombre] = m.predict_proba(te)[:, 1]
            pred_ent[nombre] = m.predict_proba(tr)[:, 1]
    rng = np.random.default_rng(SEMILLA)
    idx = [rng.integers(0, len(yte), len(yte)) for _ in range(B_BOOT)]
    idx = [i for i in idx if 0 < yte[i].sum() < len(i)]
    boot = {n: np.array([roc_auc_score(yte[i], p[i]) for i in idx]) for n, p in pred.items()}
    ref = NOMBRE_REF
    filas = []
    for n, p in pred.items():
        a = roc_auc_score(yte, p)
        dif = boot[n] - boot[ref]
        ci, pend = calibracion(yte, p)
        filas.append({"modelo": n, "variables": especificacion[n][1], "AUC": round(a, 3),
                      "AUC_IC95": f"{np.percentile(boot[n], 2.5):.3f} a {np.percentile(boot[n], 97.5):.3f}",
                      "diferencia_AUC_vs_referencia": "" if n == ref else
                      f"{a - roc_auc_score(yte, pred[ref]):+.3f} ({np.percentile(dif, 2.5):+.3f} a {np.percentile(dif, 97.5):+.3f})",
                      "Brier": round(brier_score_loss(yte, p), 4),
                      "Brier_sin_modelo": round(brier_score_loss(yte, np.full(len(yte), ytr.mean())), 4),
                      "calibracion_intercepto": round(ci, 2), "calibracion_pendiente": round(pend, 2),
                      "rezago_predicho_medio_%": round(p.mean() * 100, 1), "rezago_real_%": round(yte.mean() * 100, 1)})
    des = pd.DataFrame(filas)
    rf, la = "Bosque aleatorio", "LASSO (logística L1)"
    d_rf = boot[rf] - boot[la]
    elegido = rf if np.percentile(d_rf, 2.5) > 0 else la
    des["elegido"] = np.where(des["modelo"] == elegido, "Sí", "")
    ev = Evaluacion(ajustados, pred, pred_ent, des, elegido, {**boot, "_rf_menos_lasso": d_rf})
    ev.conjunto = especificacion[elegido][1]
    ev.conjunto_lasso = elegidos["LASSO (logística L1)"]
    return ev


def paso_niveles(b: pd.DataFrame, ev: Evaluacion) -> tuple[pd.DataFrame, np.ndarray]:
    """Terciles de riesgo definidos en el entrenamiento y aplicados a la prueba (como se haría en
    la práctica), con el rezago real de cada nivel."""
    te = b[b["prueba"]]
    cortes = np.quantile(ev.pred_ent[ev.elegido], [1 / 3, 2 / 3])
    nivel = np.select([ev.pred[ev.elegido] <= cortes[0], ev.pred[ev.elegido] <= cortes[1]], ["Bajo", "Medio"], "Alto")
    filas = []
    for n in ["Bajo", "Medio", "Alto"]:
        m = nivel == n
        p, li, ls = wilson(int(te["rezago"].to_numpy()[m].sum()), int(m.sum()))
        filas.append({"nivel_de_riesgo": n, "proyectos": int(m.sum()),
                      "rezago_real_IC95": f"{p * 100:.1f} % ({li * 100:.1f} a {ls * 100:.1f})",
                      "rezago_real_%": round(p * 100, 1)})
    return pd.DataFrame(filas), cortes


def paso_importancia(b: pd.DataFrame, ev: Evaluacion) -> pd.DataFrame:
    te = b[b["prueba"]]
    cat, num = CONJUNTOS[ev.conjunto]
    cols = cat + num
    r = permutation_importance(ev.ajustados[ev.elegido], te[cols], te["rezago"].to_numpy(), scoring="roc_auc",
                               n_repeats=10, random_state=SEMILLA, n_jobs=1)
    t = pd.DataFrame({"variable": [NOMBRES[c] for c in cols], "caida_AUC": r.importances_mean,
                      "de": r.importances_std}).sort_values("caida_AUC", ascending=False)
    return t.round(4)


def coeficientes_lasso(m: GridSearchCV) -> pd.DataFrame:
    best = m.best_estimator_
    nombres = best.named_steps["pre"].get_feature_names_out()
    coef = best.named_steps["m"].coef_[0]
    filas = []
    for n, c in zip(nombres, coef):
        if abs(c) < 1e-8:
            continue
        tipo, var = n.split("__", 1)
        if tipo == "cat":
            base = max((v for v in NOMBRES if var.startswith(v + "_")), key=len)
            cat = var[len(base) + 1:].replace("infrequent_sklearn", "otras (poco frecuentes)")
            nombre, detalle = NOMBRES[base], cat
        else:
            nombre, detalle = NOMBRES[var], "por cada desviación estándar"
        filas.append({"variable": nombre, "categoria_o_escala": detalle, "coeficiente": round(c, 3),
                      "razon_odds": round(np.exp(c), 2),
                      "lectura": "más riesgo de rezago" if c > 0 else "menos riesgo de rezago"})
    t = pd.DataFrame(filas, columns=["variable", "categoria_o_escala", "coeficiente", "razon_odds", "lectura"])
    return t.reindex(t["coeficiente"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Paso 3. Sensibilidad: alertas de Hermes
# ----------------------------------------------------------------------------

TIPOS_ALERTA = {"retraso": ["ALERTAS RETRASO TECNICO", "ALERTAS RETRASO FINANCIERO"], "prorrogas": ["ALERTA PRORROGAS"],
                "adiciones": ["ALERTA ADICIONES"]}


def paso_alertas(d: DatosIntegrados, b: pd.DataFrame, ev: Evaluacion) -> pd.DataFrame | None:
    """En los proyectos que terminaron desde julio de 2022 (con alertas registradas durante su
    ejecución): AUC por validación cruzada del modelo al inicio frente al mismo modelo más el
    número de alertas durante la ejecución (mismas particiones), y AUC de las alertas solas."""
    if d.alertas is None:
        return None
    s = b[b["fecha_fin_ejecucion"] >= INICIO_ALERTAS].copy()
    if len(s) < 200 or s["rezago"].nunique() < 2:
        return None
    a = d.alertas.merge(s[["codigo_hermes", "fecha_inicio", "fecha_fin_ejecucion"]], on="codigo_hermes")
    a = a[(a["fecha_evento"] >= a["fecha_inicio"]) & (a["fecha_evento"] <= a["fecha_fin_ejecucion"])]
    s["al_total"] = np.log1p(s["codigo_hermes"].map(a.groupby("codigo_hermes").size()).fillna(0))
    for k, tipos in TIPOS_ALERTA.items():
        s["al_" + k] = np.log1p(s["codigo_hermes"].map(a[a["tipo_alerta"].isin(tipos)].groupby("codigo_hermes").size()).fillna(0))
    al_cols = ["al_total"] + ["al_" + k for k in TIPOS_ALERTA]
    y = s["rezago"].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    C = ev.ajustados["LASSO (logística L1)"].best_params_["m__C"]
    cat, num = CONJUNTOS[ev.conjunto_lasso]
    sin = Pipeline([("pre", _preproceso(cat, num)), ("m", _logistica(C=C, l1=True))])
    con = Pipeline([("pre", _preproceso(cat, num + al_cols)), ("m", _logistica(C=C, l1=True))])
    solo = Pipeline([("pre", _preproceso([], al_cols)), ("m", _logistica(C=1e6))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = {n: cross_val_predict(m, s, y, cv=cv, method="predict_proba")[:, 1]
             for n, m in (("Modelo al inicio", sin), ("Modelo al inicio + alertas", con), ("Solo alertas", solo))}
    rng = np.random.default_rng(SEMILLA)
    idx = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(B_BOOT)) if 0 < y[i].sum() < len(i)]
    boot = {n: np.array([roc_auc_score(y[i], v[i]) for i in idx]) for n, v in p.items()}
    filas = []
    for n, v in p.items():
        dif = boot[n] - boot["Modelo al inicio"]
        filas.append({"modelo": n, "proyectos": len(s), "AUC_validacion_cruzada": round(roc_auc_score(y, v), 3),
                      "AUC_IC95": f"{np.percentile(boot[n], 2.5):.3f} a {np.percentile(boot[n], 97.5):.3f}",
                      "diferencia_vs_modelo_al_inicio": "" if n == "Modelo al inicio" else
                      f"{roc_auc_score(y, v) - roc_auc_score(y, p['Modelo al inicio']):+.3f} "
                      f"({np.percentile(dif, 2.5):+.3f} a {np.percentile(dif, 97.5):+.3f})"})
    t = pd.DataFrame(filas)
    t.attrs["con_alguna_alerta_%"] = round((s["al_total"] > 0).mean() * 100, 1)
    dif = boot["Modelo al inicio + alertas"] - boot["Modelo al inicio"]
    t.attrs["mejora_significativa"] = bool(np.percentile(dif, 2.5) > 0)
    t.attrs["dif"] = float(roc_auc_score(y, p["Modelo al inicio + alertas"]) - roc_auc_score(y, p["Modelo al inicio"]))
    return t


# ----------------------------------------------------------------------------
# Paso 4. Riesgo de los proyectos vigentes
# ----------------------------------------------------------------------------

def paso_vigentes(d: DatosIntegrados, b: pd.DataFrame, ev: Evaluacion) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reajusta el modelo elegido con todos los datos y calcula el riesgo de los proyectos
    establecidos no liquidados cuyo fin de ejecución es posterior a hace 12 meses (o futuro)."""
    fam = ev.elegido
    final = modelo(fam, ev.conjunto)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final.fit(b, b["rezago"].to_numpy())
    p_all = final.predict_proba(b)[:, 1]
    cortes = np.quantile(p_all, [1 / 3, 2 / 3])
    p = d.proyectos
    v = p[p["establecido"].fillna(False) & p["codigo_hermes"].notna() & (p["subestado"] != "Liquidado")
          & p["fecha_inicio"].notna()
          & (p["fecha_fin_ejecucion"].isna() | (p["fecha_fin_ejecucion"] > d.fecha_corte - pd.Timedelta(days=365)))].copy()
    p0 = float(b["liquidacion_12m"].mean())
    v = construir_variables(d, v, p0, b.attrs["cortes_valor"])
    v["entidad"] = v["entidad_documento"].map(d.entidades["nombre"]) if d.entidades is not None else v["entidad_nombre"]
    v["riesgo_rezago_%"] = (final.predict_proba(v)[:, 1] * 100).round(1)
    v["nivel_de_riesgo"] = np.select([v["riesgo_rezago_%"] <= cortes[0] * 100, v["riesgo_rezago_%"] <= cortes[1] * 100],
                                     ["Bajo", "Medio"], "Alto")
    v["situacion"] = np.where(v["fecha_fin_ejecucion"] > d.fecha_corte, "En ejecución", "Terminado, sin liquidar")
    cols = ["codigo_hermes", "sede", "facultad", "director", "entidad", "modalidad", "submodalidad", "valor_proyecto",
            "fecha_inicio", "fecha_fin_ejecucion", "situacion", "riesgo_rezago_%", "nivel_de_riesgo"]
    lista = v[cols].sort_values("riesgo_rezago_%", ascending=False).reset_index(drop=True)
    resumen = pd.crosstab(lista["sede"], lista["nivel_de_riesgo"], margins=True, margins_name="Total")
    resumen = resumen[[c for c in ["Alto", "Medio", "Bajo", "Total"] if c in resumen]].reset_index()
    if isinstance(final, GridSearchCV):
        coef = coeficientes_lasso(final)
    else:  # el elegido no es LASSO: se reporta igual el LASSO con su conjunto, para interpretar
        la = modelo("LASSO (logística L1)", ev.conjunto_lasso)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            la.fit(b, b["rezago"].to_numpy())
        coef = coeficientes_lasso(la)
    return lista, resumen, coef


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

COLORES = {"Referencia (solo tipo de proyecto)": "#9e9e9e", "Regresión logística": "#2e75b6",
           "LASSO (logística L1)": "#1f4e79", "Bosque aleatorio": "#c55a11"}


def _estilo():
    plt.rcParams.update({"figure.dpi": 120, "font.size": 9})


def fig_roc(b: pd.DataFrame, ev: Evaluacion):
    _estilo()
    y = b.loc[b["prueba"], "rezago"].to_numpy()
    fig, ax = plt.subplots(figsize=(5.4, 5))
    for n, p in ev.pred.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=COLORES[n], lw=2.2 if n == ev.elegido else 1.2,
                label=f"{n}: AUC {roc_auc_score(y, p):.3f}" + (" (elegido)" if n == ev.elegido else ""))
    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=0.8)
    ax.set_xlabel("1 - especificidad (falsas alarmas)")
    ax.set_ylabel("Sensibilidad (rezagos detectados)")
    ax.set_title(f"Curvas ROC en la prueba (fin desde {ANIO_PRUEBA})", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_calibracion(b: pd.DataFrame, ev: Evaluacion, niveles: pd.DataFrame):
    _estilo()
    y = b.loc[b["prueba"], "rezago"].to_numpy()
    p = ev.pred[ev.elegido]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    dec = pd.qcut(p, 10, labels=False, duplicates="drop")
    g = pd.DataFrame({"p": p, "y": y, "g": dec}).groupby("g").mean()
    axs[0].plot([0, 100], [0, 100], color="grey", ls=":", lw=0.8)
    axs[0].plot(g["p"] * 100, g["y"] * 100, marker="o", color=COLORES[ev.elegido])
    axs[0].set_xlabel("Riesgo predicho (%), por deciles"); axs[0].set_ylabel("Rezago observado (%)")
    axs[0].set_title("Calibración: puntos sobre la diagonal = predicción correcta", fontsize=9)
    axs[0].grid(alpha=0.3)
    colores = ["#548235", "#bf9000", "#c00000"]
    axs[1].bar(niveles["nivel_de_riesgo"], niveles["rezago_real_%"], color=colores)
    for i, (v, n) in enumerate(zip(niveles["rezago_real_%"], niveles["proyectos"])):
        axs[1].text(i, v + 1.5, f"{v:.0f} %\n(n = {n})", ha="center", fontsize=8)
    axs[1].axhline(y.mean() * 100, color="k", ls="--", lw=0.8, label=f"Promedio: {y.mean() * 100:.0f} %")
    axs[1].set_ylim(0, 105); axs[1].set_ylabel("Rezago real en la prueba (%)")
    axs[1].set_title("Rezago real por nivel de riesgo asignado al inicio", fontsize=9)
    axs[1].legend(frameon=False, fontsize=8); axs[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def fig_importancia(imp: pd.DataFrame):
    _estilo()
    t = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(t) + 1.2))
    ax.barh(t["variable"], t["caida_AUC"], xerr=t["de"], color="#1f4e79", alpha=0.85, ecolor="#888888")
    ax.axvline(0, color="k", lw=0.7)
    ax.set_xlabel("Caída del AUC al desordenar la variable (prueba)")
    ax.set_title("Importancia de cada variable (permutación)", fontsize=9.5)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Ejecución
# ----------------------------------------------------------------------------

def ejecutar(d: DatosIntegrados, carpeta: Path, d_modelo: DatosIntegrados | None = None) -> Resultado:
    """d: datos del alcance pedido (nacional o una sede). d_modelo: datos con los que se entrena;
    con una sede conviene pasar los nacionales (más ejemplos) y evaluar en los proyectos de la sede."""
    dm = d_modelo if d_modelo is not None else d
    b, datos = paso_datos(dm)
    te = b[b["prueba"]]
    if len(te) < 80 or te["rezago"].nunique() < 2 or (~b["prueba"]).sum() < 150:
        texto = ("M5 ALERTA TEMPRANA\nNo hay suficientes proyectos para entrenar y validar el modelo con este "
                 f"alcance ({(~b['prueba']).sum()} de entrenamiento y {len(te)} de prueba). Ejecute el análisis "
                 "nacional; el modelo nacional puede aplicarse luego a los proyectos de la sede.\n")
        return Resultado({"datos": datos}, [], texto)
    seleccion, elegidos = paso_seleccion(b)
    ev = paso_modelos(b, elegidos)
    niveles, _ = paso_niveles(b, ev)
    imp = paso_importancia(b, ev)
    alertas = paso_alertas(dm, b, ev)
    lista, resumen, coef = paso_vigentes(dm, b, ev)
    sede_eval = None
    if d.sede is not None and dm.sede is None:   # modelo nacional aplicado a una sede
        sede_eval = paso_evaluar_sede(b, ev, d.sede)
        lista = lista[lista["sede"] == d.sede].reset_index(drop=True)
        resumen = resumen[resumen["sede"].isin([d.sede, "Total"])]
        resumen = resumen[resumen["sede"] == d.sede]

    carpeta.mkdir(parents=True, exist_ok=True)
    figuras = []
    for fig, nombre in ((fig_roc(b, ev), "1_roc.png"), (fig_calibracion(b, ev, niveles), "2_calibracion_y_niveles.png"),
                        (fig_importancia(imp), "3_importancia.png")):
        figuras.append(carpeta / nombre); fig.savefig(figuras[-1]); plt.close(fig)

    tablas = {"datos": datos, "seleccion_variables": seleccion, "desempeno": ev.desempeno,
              "niveles_riesgo": niveles, "importancia": imp}
    if len(coef):
        tablas["coeficientes"] = coef
    if alertas is not None:
        tablas["alertas"] = alertas
    if sede_eval is not None:
        tablas["desempeno_sede"] = sede_eval
    tablas["riesgo_vigentes"] = (resumen, lista.head(50))
    lectura = _lectura(d, b, datos, ev, niveles, imp, coef, alertas, lista, resumen, seleccion, elegidos, sede_eval)
    return Resultado(tablas, figuras, lectura, lista)


def _texto_seleccion(sel: pd.DataFrame) -> str:
    if sel.attrs.get("sin_validacion"):
        return "no se pudo comparar con la validación interna."
    s = sel.set_index("conjunto_de_variables")
    peor = (s.loc["4. Anterior + sede y origen", FAMILIAS] < s.loc["3. Tipo + contrato + historial", FAMILIAS]).sum()
    if peor >= 2:
        return ("agregar la sede y el origen de la propuesta empeora la predicción de años\n"
                "  posteriores. La relación de esas variables con el rezago cambió en el tiempo (deriva del\n"
                "  concepto): por ejemplo, una sede que antes se demoraba dejó de hacerlo. El tipo de proyecto\n"
                "  y de contrato, en cambio, predicen de forma estable.")
    return "cada modelo usa el conjunto con mejor desempeño en años posteriores a los de su ajuste."


def _texto_capacidad(e) -> str:
    li = float(e["AUC_IC95"].split(" a ")[0])
    if li <= 0.5:
        return (f"Con estos datos el modelo no anticipa mejor que el azar (AUC {e['AUC']:.2f}, IC que incluye 0,5).\n"
                "  Hacen falta más proyectos: ejecute el análisis con los archivos de toda la universidad.")
    return (f"En conjunto, la capacidad de anticipar es {'moderada' if e['AUC'] < 0.75 else 'buena'} (AUC {e['AUC']:.2f}): "
            "al iniciar se sabe parte del riesgo, pero\n  buena parte del rezago depende de lo que pasa durante y "
            "después de la ejecución.")


def paso_evaluar_sede(b: pd.DataFrame, ev: Evaluacion, sede: str) -> pd.DataFrame:
    """Desempeño del modelo nacional en los proyectos de prueba de una sede."""
    te = b[b["prueba"]]
    m = (te["sede"] == sede).to_numpy()
    y = te["rezago"].to_numpy()[m]
    filas = []
    for n, p in ev.pred.items():
        p = p[m]
        if len(y) < 20 or len(set(y)) < 2:
            continue
        rng = np.random.default_rng(SEMILLA)
        boot = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B_BOOT))
                if 0 < y[i].sum() < len(i)]
        filas.append({"modelo": n, "proyectos_de_prueba_en_la_sede": int(m.sum()), "AUC": round(roc_auc_score(y, p), 3),
                      "AUC_IC95": f"{np.percentile(boot, 2.5):.3f} a {np.percentile(boot, 97.5):.3f}",
                      "rezago_real_%": round(y.mean() * 100, 1), "rezago_predicho_%": round(p.mean() * 100, 1)})
    return pd.DataFrame(filas)


def _texto_niveles(niveles: pd.DataFrame) -> str:
    n = niveles.set_index("nivel_de_riesgo")
    li = {k: float(v.split("(")[1].split(" a ")[0]) for k, v in n["rezago_real_IC95"].items()}
    ls = {k: float(v.split(" a ")[1].rstrip(")")) for k, v in n["rezago_real_IC95"].items()}
    texto = (f"entre riesgo bajo y alto hay {n.loc['Alto', 'rezago_real_%'] - n.loc['Bajo', 'rezago_real_%']:.0f} puntos de diferencia "
             "en el rezago real")
    if li["Alto"] <= ls["Medio"]:
        texto += ("; los niveles medio y alto se parecen (sus IC se cruzan), así que en la práctica el\n"
                  "  modelo distingue sobre todo a los proyectos de riesgo bajo del resto.")
    else:
        texto += "; los tres niveles se separan, así que el de riesgo alto merece seguimiento desde el inicio."
    return texto


def _lectura(d, b, datos, ev, niveles, imp, coef, alertas, lista, resumen, seleccion, elegidos, sede_eval=None) -> str:
    alcance = d.sede or "toda la universidad"
    if sede_eval is not None:
        alcance += " (modelo entrenado con toda la universidad y aplicado a la sede)"
    des = ev.desempeno.set_index("modelo")
    e = des.loc[ev.elegido]
    r = des.loc["Referencia (solo tipo de proyecto)"]
    dt = datos.set_index("parte")
    n = niveles.set_index("nivel_de_riesgo")
    d_rf = ev.boot_auc["_rf_menos_lasso"]
    tasa_tr = float(b.loc[~b["prueba"], "rezago"].mean() * 100)
    tasa_te = float(b.loc[b["prueba"], "rezago"].mean() * 100)
    txt = f"""M5 ALERTA TEMPRANA - LECTURA DE RESULTADOS
Alcance: {alcance}. Corte de datos: {d.fecha_corte.date()}.

1. PREGUNTA
Con lo que se sabe al iniciar un proyecto, ¿se puede anticipar que no se liquidará en los 12
meses siguientes al fin de su ejecución (rezago)?

2. DATOS Y VALIDACIÓN TEMPORAL (hoja datos)
- {dt.iloc[2]['proyectos']} proyectos que terminaron ejecución desde 2018 y hace al menos 12 meses.
- Entrenamiento: {dt.iloc[0]['proyectos']} proyectos que terminaron en 2018-{ANIO_PRUEBA - 1}; rezago {dt.iloc[0]['rezago_IC95']}.
  Prueba: {dt.iloc[1]['proyectos']} que terminaron desde {ANIO_PRUEBA}; rezago {dt.iloc[1]['rezago_IC95']}.
- Se valida con proyectos posteriores a los de entrenamiento porque así se usaría el modelo: con
  el pasado se predice el futuro. Una partición al azar mezclaría épocas y daría una idea
  demasiado optimista. El rezago {'bajó' if tasa_te < tasa_tr else 'subió'} de {tasa_tr:.0f} % a {tasa_te:.0f} % entre los dos periodos: la prueba mide
  también si el modelo resiste un cambio de contexto.
- Variables: solo lo conocido al iniciar (modalidad, servicio, valor, duración pactada, entidad,
  acuerdo, origen, financiación, sede, año, experiencia e historial del director, recurrencia de
  la entidad). El historial del director solo usa proyectos cuyo resultado ya se conocía al
  iniciar el nuevo, para no usar información del futuro.

3. QUÉ VARIABLES USAR (hoja seleccion_variables)
- Se probaron 5 conjuntos de variables, de menos a más. La elección se hizo sin tocar la prueba:
  dentro del entrenamiento se ajustó con los proyectos que terminaron en 2018-2020 ({seleccion.attrs['n'][0]}) y se
  validó con los de 2021-2022 ({seleccion.attrs['n'][1]}). AUC en esa validación interna:
"""
    if seleccion.attrs.get("sin_validacion"):
        txt += ("  No hay suficientes proyectos para la validación interna; se usa el conjunto que resultó mejor\n"
                "  a nivel nacional (2. Tipo + contrato).\n")
    for _, f in seleccion.dropna().iterrows():
        txt += f"  - {f['conjunto_de_variables']}: logística {f['Regresión logística']:.3f}; LASSO {f['LASSO (logística L1)']:.3f}; bosque {f['Bosque aleatorio']:.3f}\n"
    txt += f"""- Conjunto elegido: logística y LASSO, "{elegidos['LASSO (logística L1)']}"; bosque, "{elegidos['Bosque aleatorio']}".
- Lectura: {_texto_seleccion(seleccion)}

4. MODELOS Y DESEMPEÑO EN LA PRUEBA (hoja desempeno, figura 1)
- AUC: probabilidad de que el modelo asigne más riesgo a un proyecto con rezago que a uno sin
  rezago (0,5 = azar; 0,7 aceptable; 0,8 bueno). IC 95 % por bootstrap ({B_BOOT} remuestreos).
"""
    for m, f in des.iterrows():
        txt += f"  - {m}: AUC {f['AUC']:.3f} ({f['AUC_IC95']})" + (f"; frente a la referencia {f['diferencia_AUC_vs_referencia']}" if f['diferencia_AUC_vs_referencia'] else "") + "\n"
    txt += f"""- Bosque aleatorio menos LASSO: {np.mean(d_rf):+.3f} (IC 95 %: {np.percentile(d_rf, 2.5):+.3f} a {np.percentile(d_rf, 97.5):+.3f}).
  {'El bosque aleatorio es significativamente mejor, así que se elige.' if ev.elegido == 'Bosque aleatorio' else 'La diferencia no es significativa, así que se elige LASSO: igual desempeño y más fácil de interpretar.'}
- Modelo elegido: {ev.elegido}. Brier = {e['Brier']:.3f} (sin modelo, prediciendo la tasa del
  entrenamiento: {e['Brier_sin_modelo']:.3f}; más bajo es mejor).
- Calibración: intercepto {e['calibracion_intercepto']:.2f} y pendiente {e['calibracion_pendiente']:.2f} (ideal 0 y 1). El rezago medio
  predicho fue {e['rezago_predicho_medio_%']:.0f} % y el real {e['rezago_real_%']:.0f} %: {'el modelo sobreestima el riesgo reciente porque el rezago bajó después del entrenamiento; ordena bien los proyectos, pero sus porcentajes deben leerse como riesgo relativo y conviene reentrenarlo con cada corte.' if e['rezago_predicho_medio_%'] - e['rezago_real_%'] > 3 else ('el modelo subestima el riesgo reciente porque el rezago subió después del entrenamiento; conviene reentrenarlo con cada corte.' if e['rezago_real_%'] - e['rezago_predicho_medio_%'] > 3 else 'el nivel general de riesgo es adecuado.')}
- Lo que aporta el modelo frente a mirar solo el tipo de proyecto (lo que ajusta M4):
  {e['diferencia_AUC_vs_referencia']} de AUC.
- {_texto_capacidad(e)}

5. ¿SIRVE COMO ALERTA? (hoja niveles_riesgo, figura 2)
- Los niveles se definen con los terciles del riesgo predicho en el entrenamiento y se aplican
  a la prueba, como se haría con proyectos nuevos:
  - Riesgo bajo: {n.loc['Bajo', 'rezago_real_IC95']} tuvo rezago ({n.loc['Bajo', 'proyectos']} proyectos).
  - Riesgo medio: {n.loc['Medio', 'rezago_real_IC95']} ({n.loc['Medio', 'proyectos']} proyectos).
  - Riesgo alto: {n.loc['Alto', 'rezago_real_IC95']} ({n.loc['Alto', 'proyectos']} proyectos).
- Lectura: {_texto_niveles(niveles)}

6. QUÉ PESA MÁS (hojas importancia y coeficientes, figura 3)
- Importancia por permutación: cuánto baja el AUC en la prueba si se desordena cada variable.
  Las más importantes: {', '.join(imp['variable'].head(4))}.
"""
    if not len(coef):
        txt += ("- LASSO (reajustado con todos los datos) no retuvo ninguna variable: con estos datos no hay\n"
                "  evidencia suficiente para que alguna mejore la predicción frente a la tasa promedio.\n")
    if len(coef):
        txt += "- LASSO (reajustado con todos los datos) eligió estas variables, entre otras:\n"
        for _, c in coef.head(8).iterrows():
            txt += f"  - {c['variable']}: {c['categoria_o_escala']}; OR = {c['razon_odds']:.2f} ({c['lectura']})\n"
        txt += "  En las categorías, la OR compara con el promedio de las demás (codificación sin categoría de referencia).\n"
    if alertas is not None:
        a = alertas.set_index("modelo")
        txt += f"""
7. ALERTAS DE HERMES (hoja alertas; análisis de sensibilidad)
- Las alertas existen desde octubre de 2021 y su parametrización tiene fallas. Se usaron los
  {a.iloc[0]['proyectos']} proyectos que terminaron desde julio de 2022 ({alertas.attrs.get('con_alguna_alerta_%', '')} % tuvo alguna alerta durante la ejecución).
- Se usó validación cruzada (5 particiones) dentro de ese grupo, con las mismas particiones para
  ambos modelos; importa la diferencia entre ellos, no el AUC absoluto (más alto que en la
  prueba temporal porque mezcla años).
- AUC por validación cruzada: modelo al inicio {a.loc['Modelo al inicio', 'AUC_validacion_cruzada']:.3f}; con el número de alertas durante la
  ejecución {a.loc['Modelo al inicio + alertas', 'AUC_validacion_cruzada']:.3f} (diferencia {a.loc['Modelo al inicio + alertas', 'diferencia_vs_modelo_al_inicio']}); solo alertas {a.loc['Solo alertas', 'AUC_validacion_cruzada']:.3f}.
- Lectura: {('las alertas agregan información significativa pero pequeña (' + format(alertas.attrs['dif'], '+.3f') + ' de AUC), y se conocen más tarde, durante la ejecución: no reemplazan una alerta al inicio.') if alertas.attrs.get('mejora_significativa') and alertas.attrs['dif'] < 0.02 else ('las alertas agregan información significativa, aunque se conocen más tarde (durante la ejecución).' if alertas.attrs.get('mejora_significativa') else 'las alertas no agregan información significativa a lo que ya se sabe al iniciar; su configuración actual no discrimina bien.')}
  Por sí solas tienen AUC {a.loc['Solo alertas', 'AUC_validacion_cruzada']:.2f}: discriminan poco.
  El campo bandera de Hermes marca en rojo al {(d.hermes['bandera'] == 'red').mean() * 100:.0f} % de los proyectos, así que no separa el riesgo.
"""
    tot = resumen.set_index("sede").iloc[-1]
    if sede_eval is not None and len(sede_eval):
        se = sede_eval.set_index("modelo").loc[ev.elegido]
        txt += f"""
EN LA SEDE {d.sede} (hoja desempeno_sede)
- El modelo se entrenó con todos los proyectos de la universidad (más ejemplos que los de una sola
  sede) y se evaluó en los {int(se['proyectos_de_prueba_en_la_sede'])} proyectos de prueba de la sede: AUC {se['AUC']:.3f} ({se['AUC_IC95']}).
  Rezago real {se['rezago_real_%']:.0f} %; predicho {se['rezago_predicho_%']:.0f} %. {'Con tan pocos proyectos el IC es amplio: el resultado de la sede es incierto.' if float(se['AUC_IC95'].split(' a ')[0]) <= 0.5 else ''}
"""
    txt += f"""
8. PROYECTOS VIGENTES (hoja riesgo_vigentes; lista completa en M5_riesgo_proyectos_vigentes.csv)
- {len(lista)} proyectos establecidos sin liquidar, en ejecución o que terminaron hace menos de 12 meses.
  Riesgo alto: {int(tot.get('Alto', 0))}; medio: {int(tot.get('Medio', 0))}; bajo: {int(tot.get('Bajo', 0))}.
- El modelo se reentrenó con todos los datos. Los directores aparecen con el código de M4{' nacional' if sede_eval is not None else ''}.

9. LÍMITES
- Es un modelo de asociación, no causal: identifica proyectos a vigilar, no explica por qué se
  demoran. La fecha de fin puede incluir prórrogas registradas después del inicio.
- Debe reentrenarse con cada corte: el rezago cambió en el tiempo.
"""
    return txt
