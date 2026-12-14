"""M4. Indicadores por actor: sede, facultad, director y entidad contratante.

Pregunta: ¿qué actores liquidan sus proyectos a tiempo más o menos de lo que se esperaría,
dado el tipo de proyectos que manejan?

Diseño
- Población: la de M3 (proyectos establecidos que terminaron ejecución desde 2018).
- Indicadores (1 = buen resultado):
    liquidacion_plazo   PRINCIPAL. Liquidado dentro del plazo normativo (la norma): FECHA
                        LIQUIDACION QUIPU - FECHA FIN EJECUCION de Hermes, 60 días sin contrato o
                        6 meses con entidad contratante; entre proyectos cuyo plazo ya venció.
    antes_alerta_alta   Liquidado antes de entrar en "4. ALERTA ALTA" del semáforo de liquidación (escala
                        de liquidación Quipu: plazo + 15 meses), entre proyectos que ya cumplieron
                        esa fecha. Así todos tuvieron el mismo tiempo y no hay censura.
- Ajuste por tipo de proyecto (estandarización indirecta): una regresión logística con
  modalidad, valor, duración, año de fin (categórico) y plazo normativo da a cada proyecto su
  probabilidad esperada. Diagnóstico: AUC, Hosmer-Lemeshow con tabla de deciles, VIF y errores
  estándar robustos por conglomerado (director), porque los proyectos de un mismo director no
  son independientes. Para cada
  actor se comparan los observados (O) con los esperados (E): O/E > 1 es mejor de lo esperado.
  Así no se castiga a quien maneja proyectos que por naturaleza tardan más (los grandes, por ejemplo).
- Clasificación con gráfico de embudo (Spiegelhalter, 2005): los límites de 95 % y 99,8 % se
  abren cuando el actor tiene pocos proyectos, para no calificar por azar. La clase se decide con
  la distribución exacta (Poisson-binomial) del número de éxitos de cada actor. Se corrige la
  sobredispersión entre actores. No se hace una tabla de posiciones: con pocos proyectos el
  orden es inestable; se clasifica en cinco grupos.
- Directores: se muestran con un código (D0001 = el de más proyectos). La llave código-nombre se
  guarda aparte y es confidencial.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .estadistica import embudo, hosmer_lemeshow, limites_embudo, limites_embudo_exactos, wilson
from .m0_datos import DatosIntegrados
from .m3_supervivencia import _diseno, construir_poblacion
from .base import DIAS_MES, distribucion_km

N_MIN = 10               # proyectos mínimos para clasificar a un actor
# Tipo de proyecto (nada que dependa del actor). El plazo (60 días o 6 meses) entra porque el
# indicador se mide contra él; el año va como categoría porque su efecto no es lineal (con el año
# lineal la prueba de Hosmer-Lemeshow rechazaba el ajuste).
COVARIABLES = ["modalidad_g", "valor_g", "duracion_g", "anio_g", "plazo_g"]
# Si hay pocos eventos (menos de 10 por parámetro; Peduzzi et al., 1996), se usa el primer conjunto
# más pequeño que lo cumpla, para no sobreajustar (pasa con una sola sede)
COVARIABLES_REDUCIDAS = [["modalidad_g", "valor_g", "duracion_g", "anio_fin", "plazo_g"],
                         ["modalidad_g", "valor_g", "plazo_g"], ["valor_g", "plazo_g"], ["plazo_g"]]
EPV_MINIMO = 10

INDICADORES = {
    "liquidacion_plazo": "Liquidado dentro del plazo normativo (60 días o 6 meses)",
    "antes_alerta_alta": "Liquidado antes de Alerta alta (plazo + 15 meses)",
}
PRINCIPAL, SECUNDARIO = "liquidacion_plazo", "antes_alerta_alta"
NIVELES = {"sede": "Sede", "facultad": "Facultad", "director": "Director", "entidad": "Entidad contratante"}
HOJAS = {"sede": "sedes", "facultad": "facultades", "director": "directores", "entidad": "entidades"}
CLASES = ["Mejor de lo esperado (99,8 %)", "Mejor de lo esperado (95 %)", "Dentro de lo esperado",
          "Peor de lo esperado (95 %)", "Peor de lo esperado (99,8 %)"]
COLORES = {CLASES[0]: "#1a7f37", CLASES[1]: "#7cc68b", CLASES[2]: "#9e9e9e",
           CLASES[3]: "#f4a259", CLASES[4]: "#c00000"}

DESCRIPCIONES = {
    "resumen": "Por indicador y nivel: actores evaluados, sobredispersión y cuántos quedan en cada clase.",
    "modelo_ajuste": ("Regresión logística del tipo de proyecto (razón de odds, IC 95 % robusto por director) que da los "
                      "esperados; diagnóstico (AUC, Hosmer-Lemeshow, VIF) y calibración por deciles."),
    "sedes": "Por sede e indicador: observado (IC de Wilson), esperado, O/E (IC 95 %), tasa ajustada y clase.",
    "facultades": "Lo mismo por facultad.",
    "semaforo_por_actor": "Por sede y facultad: % de proyectos que se liquida en cada categoría del semáforo de liquidación (Kaplan-Meier).",
    "directores": "Lo mismo por director (código; la llave está en un archivo aparte, confidencial).",
    "entidades": "Lo mismo por entidad contratante (solo proyectos con entidad registrada).",
}


@dataclass
class Resultado:
    tablas: dict[str, pd.DataFrame]
    figuras: list[Path] = field(default_factory=list)
    lectura: str = ""
    llave_directores: pd.DataFrame | None = None


# ----------------------------------------------------------------------------
# Paso 1. Población, actores e indicadores
# ----------------------------------------------------------------------------

def codificar_directores(d: DatosIntegrados) -> pd.DataFrame:
    """Código estable dentro de un mismo corte: D0001 = director con más proyectos establecidos."""
    h = d.proyectos[d.proyectos["establecido"].fillna(False) & d.proyectos["documento_director"].notna()]
    g = (h.groupby("documento_director")
         .agg(proyectos=("codigo_hermes", "size"), nombre=("nombre_director", lambda s: s.mode().iat[0] if s.notna().any() else ""),
              sede=("sede", lambda s: s.mode().iat[0]))
         .reset_index().sort_values(["proyectos", "documento_director"], ascending=[False, True]))
    g["codigo"] = [f"D{i:04d}" for i in range(1, len(g) + 1)]
    return g[["codigo", "documento_director", "nombre", "sede", "proyectos"]]


def paso_poblacion(d: DatosIntegrados) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Población de M3 con los actores y los dos indicadores. Devuelve (proyectos, conteo, llave)."""
    df, _ = construir_poblacion(d)
    llave = codificar_directores(d)
    df["director"] = df["documento_director"].map(llave.set_index("documento_director")["codigo"])
    df["sede_"] = df["sede"]
    df["facultad"] = df["facultad"].fillna("Sin facultad")
    if d.sede is None:
        df["facultad"] = df["sede"] + " - " + df["facultad"]
    df["entidad"] = df["entidad_documento"].map(d.entidades["nombre"])
    df["entidad"] = df["entidad"].where(df["entidad"].isna(), df["entidad"] + " (" + df["entidad_documento"] + ")")
    corte = d.fecha_corte
    limite_alta = df["plazo_dias"] + 15 * DIAS_MES     # entra en "4. ALERTA ALTA"
    df["base_antes_alerta_alta"] = df["fecha_fin_ejecucion"] + pd.to_timedelta(limite_alta, "D") <= corte
    df["antes_alerta_alta"] = ((df["evento"] == 1) & (df["dias"] <= limite_alta)).astype(int)
    vencido = df["plazo_dias"].notna() & (df["fecha_fin_ejecucion"] + pd.to_timedelta(df["plazo_dias"], "D") <= corte)
    df["base_liquidacion_plazo"] = vencido
    df["liquidacion_plazo"] = ((df["evento"] == 1) & (df["dias"] <= df["plazo_dias"])).astype(int)
    filas = []
    for ind, nombre in INDICADORES.items():
        b = df[df["base_" + ind]]
        p, li, ls = wilson(int(b[ind].sum()), len(b))
        filas.append({"indicador": nombre, "proyectos": len(b), "con_buen_resultado": int(b[ind].sum()),
                      "porcentaje_IC95": f"{p * 100:.1f} % ({li * 100:.1f} a {ls * 100:.1f})"})
    return df, pd.DataFrame(filas), llave


# ----------------------------------------------------------------------------
# Paso 2. Ajuste por tipo de proyecto (regresión logística)
# ----------------------------------------------------------------------------

def paso_ajuste(df: pd.DataFrame, indicador: str, nivel: str | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """Probabilidad esperada de cada proyecto según su tipo (sin incluir ningún actor).
    Con nivel = 'entidad' el modelo se ajusta solo con los proyectos que tienen entidad registrada
    (casi todos de servicios académicos), para que la referencia sea comparable.
    Devuelve (probabilidades, coeficientes). Los coeficientes traen en .attrs['diagnostico'] el
    resumen de supuestos y en .attrs['deciles'] la tabla de calibración por deciles."""
    from sklearn.metrics import roc_auc_score
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    b = df[df["base_" + indicador]]
    if nivel is not None:
        b = b[b[nivel].notna()]
    y = b[indicador].values
    minoritarios = min(y.sum(), len(y) - y.sum())
    for conjunto in [COVARIABLES] + COVARIABLES_REDUCIDAS:
        variables = [v for v in conjunto if b[v].nunique() > 1]
        X, mapa = _diseno(b.assign(dias=0, evento=0), variables)
        X = sm.add_constant(X.drop(columns=["dias", "evento"], errors="ignore"))
        if minoritarios / max(X.shape[1] - 1, 1) >= EPV_MINIMO:
            break
    # Conglomerados: proyectos de un mismo director (los que no tienen director, cada uno solo)
    grupos = pd.factorize(b["director"].fillna("sin director " + b["codigo_hermes"].astype(str)))[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": grupos})
    prob = pd.Series(m.predict(X), index=b.index)
    ic = np.exp(m.conf_int())
    coef = pd.DataFrame({
        "indicador": INDICADORES[indicador],
        "modelo": "Proyectos con entidad registrada" if nivel == "entidad" else "Todos los proyectos",
        "variable": [mapa[c][0] if c in mapa else "Constante" for c in m.params.index],
        "categoria": [mapa[c][1] if c in mapa else "" for c in m.params.index],
        "razon_odds": np.exp(m.params.values), "ic95_inf": ic[0].values, "ic95_sup": ic[1].values,
        "p_valor": m.pvalues.values})
    coef = coef[coef["variable"] != "Constante"].reset_index(drop=True)
    # Supuestos y ajuste (Hosmer y Lemeshow, 2013): calibración, discriminación y colinealidad
    hl = hosmer_lemeshow(y, prob.values)
    vif = [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]
    eventos_por_parametro = min(y.sum(), len(y) - y.sum()) / max(X.shape[1] - 1, 1)
    coef.attrs["diagnostico"] = {
        "indicador": INDICADORES[indicador], "modelo": coef["modelo"].iloc[0] if len(coef) else "",
        "proyectos": len(b), "eventos": int(y.sum()), "parametros": X.shape[1] - 1,
        "eventos_por_parametro": round(eventos_por_parametro, 1),
        "AUC": round(roc_auc_score(y, prob), 3),
        "hosmer_lemeshow_chi2": round(hl["chi2"], 1), "hosmer_lemeshow_gl": hl["gl"],
        "hosmer_lemeshow_p": round(hl["p_valor"], 4),
        "max_dif_deciles_puntos": round(float(((hl["tabla"]["observados"] - hl["tabla"]["esperados"]).abs()
                                               / hl["tabla"]["n"]).max() * 100), 1),
        "VIF_maximo": round(float(max(vif)), 2) if vif else np.nan,
        "errores_estandar": "robustos por conglomerado (director)",
        "variables": ", ".join(variables),
        "nota": "" if conjunto is COVARIABLES else "Modelo reducido: pocos eventos por parámetro para el modelo completo"}
    coef.attrs["deciles"] = hl["tabla"].assign(indicador=INDICADORES[indicador], modelo=coef.attrs["diagnostico"]["modelo"])
    return prob, coef


# ----------------------------------------------------------------------------
# Paso 3. Observado / esperado y embudo por nivel
# ----------------------------------------------------------------------------

def paso_embudo(df: pd.DataFrame, indicador: str, p_esp: pd.Series, nivel: str) -> tuple[pd.DataFrame, dict]:
    b = df[df["base_" + indicador]].assign(p_esp=p_esp).dropna(subset=[nivel])
    t, info = embudo(b, nivel, indicador, "p_esp", n_min=N_MIN)
    wl = [wilson(o, n) for o, n in zip(t["observados"], t["n"])]
    t["observado_IC95"] = [f"{p * 100:.1f} % ({li * 100:.1f} a {ls * 100:.1f})" for p, li, ls in wl]
    valor = b.groupby(nivel)["valor_proyecto"].sum() / 1e6
    t["valor_millones"] = t[nivel].map(valor).round(0)
    if nivel == "director":
        info_sede = b.groupby("director")["sede_"].agg(lambda s: s.mode().iat[0])
        t.insert(1, "sede", t["director"].map(info_sede))
    t.insert(0, "indicador", INDICADORES[indicador])
    info.update(indicador=INDICADORES[indicador], nivel=NIVELES[nivel])
    return t.rename(columns={nivel: "actor"}), info


def tabla_salida(t: pd.DataFrame) -> pd.DataFrame:
    """Columnas legibles y redondeadas."""
    out = t.copy()
    out["esperado_%"] = (out["tasa_esperada"] * 100).round(1)
    out["ajustado_%"] = (out["tasa_ajustada"] * 100).round(1)
    out["O/E_IC95"] = [f"{a:.2f} ({b:.2f} a {c:.2f})" for a, b, c in out[["oe", "oe_ic_inf", "oe_ic_sup"]].values]
    # p-valor bilateral exacto (Poisson-binomial): el doble de la cola más pequeña, con tope 1
    out["p_exacto_bilateral"] = np.minimum(1, 2 * out[["p_cola_superior", "p_cola_inferior"]].min(axis=1)).round(4)
    orden = {c: i for i, c in enumerate(CLASES)}
    out["_o"] = out["clasificacion_sobredispersion"].map(orden).fillna(9)
    out = out.sort_values(["indicador", "_o", "oe"], ascending=[True, True, False])
    out = out[out["n"] >= N_MIN]  # solo actores clasificables: tablas cortas
    cols = ["indicador", "actor"] + (["sede"] if "sede" in out else []) + [
        "n", "observados", "observado_IC95", "esperado_%", "O/E_IC95", "ajustado_%", "p_exacto_bilateral", "clasificacion_sobredispersion",
        "clasificacion", "valor_millones"]
    return out[cols].rename(columns={"n": "proyectos", "observados": "con_buen_resultado",
                                     "clasificacion_sobredispersion": "clase_con_sobredispersion",
                                     "clasificacion": "clase_solo_azar"})


def _resumen(infos: list[dict], tablas: list[pd.DataFrame]) -> pd.DataFrame:
    filas = []
    for info, t in zip(infos, tablas):
        cuenta = t["clasificacion_sobredispersion"].value_counts()
        cuenta_azar = t["clasificacion"].value_counts()
        fila = {"indicador": info["indicador"], "nivel": info["nivel"], "actores": info["actores"],
                "evaluados (n >= %d)" % N_MIN: info["actores_evaluados"],
                "tasa_global_%": round(info["tasa_global"] * 100, 1),
                "sobredispersion_phi": round(info["phi"], 2),
                "phi_usado": round(info["phi_usado"], 2)}
        for c in CLASES:
            fila[c] = int(cuenta.get(c, 0))
        fila["fuera de lo esperado solo por azar (sin phi)"] = int(
            sum(cuenta_azar.get(c, 0) for c in CLASES if c != "Dentro de lo esperado"))
        fila["atipicos aun con sobredispersion"] = int((t["atipico_sobredispersion"] == "Sí").sum())
        filas.append(fila)
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def fig_embudo(t: pd.DataFrame, info: dict, etiquetar: str = "atipicos"):
    """Gráfico de embudo con el mismo criterio exacto de la clasificación. Límites binomiales
    exactos de 95 % y 99,8 % alrededor de la tasa global (gris) y los mismos ampliados por la
    sobredispersión phi (rojo). Cada actor se ubica en la posición que deja su misma cola exacta
    Poisson-binomial (columna posicion), así que queda fuera de una línea si y solo si su prueba
    exacta lo clasifica fuera. El color es la clase con sobredispersión."""
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})   # 300 ppp: calidad de impresión
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ev = t[t["n"] >= info["n_min"]]
    p0 = info["tasa_global"]
    n = np.unique(np.round(np.linspace(max(info["n_min"], 1), ev["n"].max() * 1.05, 300)))
    for conf, estilo in ((0.95, "--"), (0.998, ":")):
        li, ls = limites_embudo_exactos(p0, n, conf)
        ax.plot(n, li * 100, color="grey", ls=estilo, lw=1)
        ax.plot(n, ls * 100, color="grey", ls=estilo, lw=1)
    if info["phi_usado"] > 1:
        for conf, estilo in zip(info["conf_phi"], ("--", ":")):
            li, ls = limites_embudo_exactos(p0, n, conf)
            ax.plot(n, li * 100, color="#c00000", ls=estilo, lw=0.9, alpha=0.7)
            ax.plot(n, ls * 100, color="#c00000", ls=estilo, lw=0.9, alpha=0.7)
        ax.plot([], [], color="#c00000", lw=0.9, label=f"Ampliados por sobredispersión (phi = {info['phi_usado']:.2f})")
    ax.plot([], [], color="grey", lw=0.9, label="Sin sobredispersión (solo azar)")
    ax.axhline(p0 * 100, color="#333333", lw=0.9, label=f"Global: {p0 * 100:.1f} %")
    for c in CLASES:
        s_ = ev[ev["clasificacion_sobredispersion"] == c]
        if len(s_):
            ax.scatter(s_["n"], s_["posicion"] * 100, s=22 if len(ev) > 60 else 40, color=COLORES[c],
                       alpha=0.85, edgecolor="white", lw=0.4, label=f"{c} ({len(s_)})", zorder=3)
    marcar = ev if etiquetar == "todos" else ev[ev["atipico_sobredispersion"] == "Sí"]
    if etiquetar != "ninguno":
        for _, r in marcar.iterrows():
            txt = str(r["actor"])
            import textwrap
            txt = textwrap.fill(txt, 30)
            ax.annotate(txt, (r["n"], r["posicion"] * 100), fontsize=6.5, xytext=(3, 2),
                        textcoords="offset points", color="#333333")
    ax.set_xscale("log")
    ax.set_xlabel("Proyectos del actor (escala logarítmica)")
    ax.set_ylabel("% ajustado por tipo de proyecto\n(escala de la tasa global)")
    ax.set_ylim(-2, 102)
    ax.set_title(f"{info['nivel']}: {info['indicador'].lower()}\n"
                 "Límites binomiales exactos de 95 % (--) y 99,8 % (··); color = clase exacta con sobredispersión",
                 fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Ejecución
# ----------------------------------------------------------------------------

def paso_semaforo_actor(df: pd.DataFrame, d: DatosIntegrados) -> pd.DataFrame:
    """Categoría del semáforo de liquidación en la que terminan liquidándose los proyectos de cada sede y
    facultad (con al menos N_MIN proyectos), estimada con Kaplan-Meier."""
    partes = [distribucion_km(df).assign(nivel="Total")]
    for nivel in [n for n in ("sede_", "facultad") if not (n == "sede_" and d.sede is not None)]:
        g = df.groupby(nivel).filter(lambda x: len(x) >= N_MIN)
        if len(g):
            partes.append(distribucion_km(g, nivel).assign(nivel="Sede" if nivel == "sede_" else "Facultad"))
    t = pd.concat(partes, ignore_index=True)
    return t[["nivel"] + [c for c in t.columns if c != "nivel"]]


def niveles_activos(d: DatosIntegrados) -> list[str]:
    return [n for n in NIVELES if not (n == "sede" and d.sede is not None)]


def ejecutar(d: DatosIntegrados, carpeta: Path) -> Resultado:
    df, conteo, llave = paso_poblacion(d)
    coefs, por_nivel, infos_todas, tablas_todas = [], {n: [] for n in NIVELES}, [], []
    figuras_info = []
    for ind in INDICADORES:
        p_esp, coef = paso_ajuste(df, ind)
        p_ent, coef_ent = paso_ajuste(df, ind, "entidad")
        coefs += [coef, coef_ent]
        for nivel in niveles_activos(d):
            t, info = paso_embudo(df, ind, p_ent if nivel == "entidad" else p_esp, nivel)
            por_nivel[nivel].append(t)
            infos_todas.append(info)
            tablas_todas.append(t)
            if ind == PRINCIPAL and info["actores_evaluados"] > 0:
                figuras_info.append((nivel, t, info))

    carpeta.mkdir(parents=True, exist_ok=True)
    figuras = []
    for i, (nivel, t, info) in enumerate(figuras_info, start=1):
        etiq = "todos" if nivel == "sede" else ("ninguno" if nivel == "director" else "atipicos")
        fig = fig_embudo(t, info, etiq)
        figuras.append(carpeta / f"{i}_embudo_{nivel}.png")
        fig.savefig(figuras[-1]); plt.close(fig)

    resumen = _resumen(infos_todas, tablas_todas)
    diag = pd.DataFrame([c.attrs["diagnostico"] for c in coefs])
    deciles = pd.concat([c.attrs["deciles"] for c in coefs], ignore_index=True)
    deciles["observado_%"] = (deciles["observados"] / deciles["n"] * 100).round(1)
    deciles["esperado_%"] = (deciles["esperados"] / deciles["n"] * 100).round(1)
    deciles = deciles[["indicador", "modelo", "g", "n", "observado_%", "esperado_%"]].rename(columns={"g": "decil"})
    coef = pd.concat(coefs, ignore_index=True)
    tablas = {"resumen": (conteo, resumen), "modelo_ajuste": (coef, diag, deciles)}
    for nivel in niveles_activos(d):
        tablas[HOJAS[nivel]] = tabla_salida(pd.concat(por_nivel[nivel], ignore_index=True))
    tablas["semaforo_por_actor"] = paso_semaforo_actor(df, d)
    lectura = _lectura(d, conteo, resumen, tablas, coef, diag)
    return Resultado(tablas, figuras, lectura, llave)


def _lista(t: pd.DataFrame, clase_inicio: str, maximo: int = 8) -> str:
    s = t[t["clase_con_sobredispersion"].str.startswith(clase_inicio)]
    if s.empty:
        return "ninguno"
    nombres = [f"{a} (O/E {oe.split(' ')[0]})" for a, oe in zip(s["actor"], s["O/E_IC95"])]
    extra = f" y {len(nombres) - maximo} más" if len(nombres) > maximo else ""
    return "; ".join(nombres[:maximo]) + extra


def _lectura(d, conteo, resumen, tablas, coef, diag=None) -> str:
    alcance = d.sede or "toda la universidad"
    c = conteo.set_index("indicador")
    i12, ipl = INDICADORES[PRINCIPAL], INDICADORES[SECUNDARIO]
    r12 = resumen[resumen["indicador"] == i12].set_index("nivel")
    sig = coef[(coef["indicador"] == i12) & (coef["modelo"] == "Todos los proyectos") & (coef["p_valor"] < 0.05)
               & ~coef["categoria"].str.startswith("Sin dato")].sort_values("razon_odds")
    txt = f"""M4 INDICADORES POR ACTOR - LECTURA DE RESULTADOS
Alcance: {alcance}. Corte de datos: {d.fecha_corte.date()}.

1. PREGUNTA
¿Qué actores (sedes, facultades, directores, entidades contratantes) liquidan sus proyectos a
tiempo más o menos de lo que se esperaría, dado el tipo de proyectos que manejan?

2. INDICADORES (hoja resumen, primera tabla)
- Principal (la norma): {i12.lower()}.
  {c.loc[i12, 'porcentaje_IC95']} de {c.loc[i12, 'proyectos']} proyectos cuyo plazo ya venció. El plazo de cada proyecto
  es FECHA LIQUIDACION QUIPU - FECHA FIN EJECUCION en Hermes (60 días sin contrato; 6 meses con
  entidad contratante; 180 días si falta).
  Todos tuvieron el mismo tiempo para liquidarse, así que es una proporción simple, sin censura.
- Secundario (semáforo de liquidación): {ipl.lower()}.
  {c.loc[ipl, 'porcentaje_IC95']} de {c.loc[ipl, 'proyectos']} proyectos que ya cumplieron esa fecha. Mide qué tan grave
  es el incumplimiento: liquidar tarde, pero antes de que el semáforo sea crítico.
- Población: la misma de M3 (proyectos establecidos que terminaron ejecución desde 2018).

3. AJUSTE POR TIPO DE PROYECTO (hoja modelo_ajuste)
- Comparar porcentajes crudos sería injusto: un actor con proyectos grandes o largos tardaría
  más aunque gestione igual de bien. Por eso una regresión logística con modalidad, valor,
  duración, año de fin y plazo normativo (60 días o 6 meses) calcula, para cada proyecto, la
  probabilidad esperada de liquidarse a tiempo. Ningún actor entra en ese modelo
  (estandarización indirecta; Spiegelhalter, 2005).
""" + ("- Con una sede, el modelo se ajusta solo con sus proyectos: lo esperado es el comportamiento\n"
       "  de la propia sede, y se comparan sus facultades, directores y entidades entre sí.\n"
       if d.sede else "") + """- Para cada actor: O = proyectos liquidados a tiempo, E = suma de sus probabilidades esperadas.
  O/E = 1,20 significa 20 % más proyectos a tiempo de lo esperado; O/E = 0,80, 20 % menos.
- Factores del tipo de proyecto con efecto significativo (razón de odds, OR < 1 = menos probable
  liquidar dentro del plazo):
"""
    for _, r in sig.iterrows():
        cat = f", {r['categoria']}" if r["categoria"] else ""
        txt += f"  - {r['variable']}{cat}: OR = {r['razon_odds']:.2f} ({r['ic95_inf']:.2f} a {r['ic95_sup']:.2f})\n"
    txt += ("  La categoría \"Sin dato\" de valor o duración se incluye para no perder proyectos, pero no se\n"
            "  interpreta. Para las entidades el modelo se ajusta solo con proyectos que tienen entidad.\n")
    if diag is not None:
        g = diag[(diag["indicador"] == i12) & (diag["modelo"] == "Todos los proyectos")].iloc[0]
        txt += f"""- Supuestos y ajuste del modelo (hoja modelo_ajuste, tablas 2 y 3):
  - Independencia: los proyectos de un mismo director no son independientes; por eso los IC y
    p-valores usan errores estándar robustos por conglomerado (director).
  - Colinealidad: VIF máximo = {g['VIF_maximo']:.2f} (menor que 5: sin problema).
  - Tamaño: {g['eventos_por_parametro']:.0f} eventos por parámetro (se recomiendan al menos 10; Peduzzi et al., 1996).
    {('Con todas las variables no se alcanzaba ese mínimo, así que se usó un modelo reducido: ' + g['variables'] + '.') if g['nota'] else 'Variables: ' + g['variables'] + '.'}
  - Discriminación: AUC = {g['AUC']:.2f}. """ + (f"""Calibración: Hosmer-Lemeshow chi2 = {g['hosmer_lemeshow_chi2']:.1f},
    gl = {g['hosmer_lemeshow_gl']}, p = {g['hosmer_lemeshow_p']:.3f}; la mayor diferencia entre observado y esperado
    en los deciles es de {g['max_dif_deciles_puntos']:.1f} puntos.{' Con n grande la prueba rechaza por diferencias pequeñas; la tabla de deciles muestra que son pequeñas.' if g['hosmer_lemeshow_p'] < 0.05 and g['max_dif_deciles_puntos'] <= 5 else ''}
""" if g['hosmer_lemeshow_gl'] >= 1 else """Hosmer-Lemeshow no aplica: el modelo da muy pocos valores
    distintos de probabilidad (un grupo por combinación de variables), y en cada grupo lo esperado
    coincide con lo observado por construcción.
""")
    txt += f"""
4. CLASIFICACIÓN CON GRÁFICO DE EMBUDO (figuras y hojas por nivel)
- Cada punto es un actor: su porcentaje ajustado (O/E x porcentaje global) frente a su número de
  proyectos. Las líneas son los límites de 95 % y 99,8 %: se abren cuando hay pocos proyectos,
  porque ahí el porcentaje varía mucho por azar.
- La clase de cada actor se decide con la distribución exacta del número de proyectos a tiempo
  que tendría si se comportara como se espera (Poisson-binomial con las probabilidades de sus
  proyectos), no con la aproximación normal: con un cumplimiento global cercano al 10 % y pocos
  proyectos por actor, la aproximación normal casi no deja salir por abajo y deja salir por arriba
  con facilidad. Los límites del gráfico son binomiales exactos alrededor de la tasa global.
- Fuera del 99,8 % la diferencia es muy difícil de atribuir al azar; fuera del 95 % es una señal
  para revisar. Con muchos actores, algunos caen fuera del 95 % solo por azar (1 de cada 20);
  por eso el límite de 99,8 % es el que se usa para conclusiones firmes.
- Solo se clasifican actores con al menos {N_MIN} proyectos; los demás no salen en las hojas.
- Sobredispersión (phi): cuánto más difieren los actores entre sí de lo que permitiría el azar
  (phi = 1: nada más que azar). Un phi alto dice que hay diferencias reales de gestión o de
  contexto no medidas. La columna atipico_sobredispersion marca a los actores que siguen siendo
  extremos aun con límites ampliados por phi (línea roja del gráfico): son los casos más claros.
- No se hace una tabla de posiciones: con pocos proyectos el orden cambia mucho de un corte a otro.

5. RESULTADOS DEL INDICADOR PRINCIPAL
"""
    for clave, nivel in NIVELES.items():
        hoja = HOJAS[clave]
        if nivel not in r12.index:
            continue
        r = r12.loc[nivel]
        if r["evaluados (n >= %d)" % N_MIN] == 0:
            txt += f"{nivel}: ningún actor tiene {N_MIN} o más proyectos; no se clasifica.\n"
            continue
        t = tablas[hoja]
        t = t[t["indicador"] == i12]
        mejor = int(r[CLASES[0]] + r[CLASES[1]])
        peor = int(r[CLASES[3]] + r[CLASES[4]])
        txt += (f"{nivel} ({r['evaluados (n >= %d)' % N_MIN]} de {r['actores']} evaluados; phi = {r['sobredispersion_phi']:.2f}):\n"
                f"  Mejor de lo esperado: {mejor}. Dentro de lo esperado: {int(r[CLASES[2]])}. Peor de lo esperado: {peor}.\n"
                f"  Atípicos aun con sobredispersión: {int(r['atipicos aun con sobredispersion'])}.\n")
        if clave != "director":
            txt += f"  - Mejor (99,8 %): {_lista(t, 'Mejor de lo esperado (99,8')}\n"
            txt += f"  - Peor (99,8 %): {_lista(t, 'Peor de lo esperado (99,8')}\n"
    txt += f"""
6. CÓMO USARLO
- Los actores "peor de lo esperado" no son necesariamente malos gestores: son los casos en que
  vale la pena revisar qué pasa (carga de trabajo, tipo de entidad, trámites). Los "mejor de lo
  esperado" pueden mostrar prácticas para replicar.
- El cumplimiento del plazo es bajo en toda la universidad ({c.loc[i12, 'porcentaje_IC95'].split(' (')[0]}), así que la comparación
  dice quién incumple menos de lo esperado. El indicador secundario (antes de Alerta alta) aparece
  en las mismas hojas y distingue a quienes, aunque tarde, liquidan antes de que el semáforo sea
  crítico. La hoja semaforo_por_actor muestra, para sedes y facultades, en qué categoría del
  semáforo terminan liquidándose sus proyectos (Kaplan-Meier, como en M3).
- Los directores aparecen con código. La llave código-nombre está en
  CONFIDENCIAL_llave_directores.csv: es solo para uso interno y no debe ir en informes.
"""
    return txt
