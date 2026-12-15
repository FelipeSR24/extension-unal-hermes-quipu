"""M2. Actores: ¿qué sedes y facultades liquidan a tiempo más o menos de lo esperado,
dado el tipo de proyectos que manejan?

Diseño
- Población: la de M1 (proyectos establecidos que terminaron ejecución desde 2018).
- Indicador (1 = buen resultado): liquidado dentro del plazo registrado (FECHA LIQUIDACION QUIPU -
  FECHA FIN EJECUCION de Hermes: 60 días sin contrato o 6 meses con entidad), entre proyectos cuyo
  plazo ya venció (sin censura).
- Ajuste por tipo de proyecto (estandarización indirecta): una regresión logística con modalidad,
  valor, duración, año de fin (categórico) y plazo, sin ningún actor, da a cada proyecto su
  probabilidad esperada. Diagnóstico: AUC, Hosmer-Lemeshow con tabla de deciles, VIF y eventos por
  parámetro. Para cada actor se comparan los observados (O) con los esperados (E): O/E > 1 es mejor
  de lo esperado.
- Clasificación con gráfico de embudo (Spiegelhalter, 2005): límites binomiales exactos de 95 % y
  99,8 % alrededor de la tasa global; la clase se decide con la distribución exacta
  (Poisson-binomial) del número de éxitos de cada actor, y se corrige la sobredispersión phi entre
  actores. La dependencia entre proyectos de un mismo director queda recogida en phi.
- Las entidades contratantes se evalúan igual y se comentan en una frase (hoja entidades).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .estadistica import embudo, hosmer_lemeshow, limites_embudo_exactos, wilson
from .m0_datos import DatosIntegrados
from .m1_tiempo import _diseno, construir_poblacion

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
    "liquidacion_plazo": "Liquidado dentro del plazo registrado (60 días o 6 meses)",
}
PRINCIPAL = "liquidacion_plazo"
NIVELES = {"sede": "Sede", "facultad": "Facultad", "entidad": "Entidad contratante"}
HOJAS = {"sede": "sedes", "facultad": "facultades", "entidad": "entidades"}
CLASES = ["Mejor de lo esperado (99,8 %)", "Mejor de lo esperado (95 %)", "Dentro de lo esperado",
          "Peor de lo esperado (95 %)", "Peor de lo esperado (99,8 %)"]
COLORES = {CLASES[0]: "#1a7f37", CLASES[1]: "#7cc68b", CLASES[2]: "#9e9e9e",
           CLASES[3]: "#f4a259", CLASES[4]: "#c00000"}

DESCRIPCIONES = {
    "resumen": "Por nivel: actores evaluados, sobredispersión phi y cuántos quedan en cada clase.",
    "modelo_ajuste": "Diagnóstico de la regresión logística del tipo de proyecto (AUC, Hosmer-Lemeshow, VIF, eventos por parámetro) y calibración por deciles.",
    "sedes": "Por sede: observado (IC de Wilson), esperado, O/E (IC 95 %), tasa ajustada y clase.",
    "facultades": "Lo mismo por facultad.",
    "entidades": "Lo mismo por entidad contratante (solo proyectos con entidad registrada).",
}


@dataclass
class Resultado:
    tablas: dict[str, pd.DataFrame]
    figuras: list[Path] = field(default_factory=list)
    lectura: str = ""


# ----------------------------------------------------------------------------
# Paso 1. Población, actores e indicadores
# ----------------------------------------------------------------------------

def codificar_directores(d: DatosIntegrados) -> pd.DataFrame:
    """Código estable dentro de un mismo corte: D0001 = director con más proyectos establecidos."""
    h = d.proyectos[d.proyectos["establecido"].fillna(False) & d.proyectos["documento_director"].notna()]
    g = (h.groupby("documento_director")
         .agg(proyectos=("codigo_hermes", "size"), sede=("sede", lambda s: s.mode().iat[0]))
         .reset_index().sort_values(["proyectos", "documento_director"], ascending=[False, True]))
    g["codigo"] = [f"D{i:04d}" for i in range(1, len(g) + 1)]
    return g[["codigo", "documento_director", "sede", "proyectos"]]


def paso_poblacion(d: DatosIntegrados) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Población de M3 con los actores y los dos indicadores. Devuelve (proyectos, conteo, llave)."""
    df, _ = construir_poblacion(d)
    llave = codificar_directores(d)
    df["director"] = df["documento_director"].map(llave.set_index("documento_director")["codigo"])
    df["facultad"] = df["sede"] + " - " + df["facultad"].fillna("Sin facultad")
    df["entidad"] = df["entidad_documento"].map(d.entidades["nombre"])
    df["entidad"] = df["entidad"].where(df["entidad"].isna(), df["entidad"] + " (" + df["entidad_documento"] + ")")
    corte = d.fecha_corte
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
    Devuelve (probabilidades, diagnóstico). El diagnóstico trae en .attrs['deciles'] la tabla de
    calibración por deciles; el modelo solo aporta probabilidades esperadas, así que no se reportan
    sus coeficientes (la dependencia entre proyectos de un director la recoge phi)."""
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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    prob = pd.Series(m.predict(X), index=b.index)
    modelo = "Proyectos con entidad registrada" if nivel == "entidad" else "Todos los proyectos"
    # Supuestos y ajuste (Hosmer y Lemeshow, 2013): calibración, discriminación y colinealidad
    hl = hosmer_lemeshow(y, prob.values)
    vif = [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]
    eventos_por_parametro = min(y.sum(), len(y) - y.sum()) / max(X.shape[1] - 1, 1)
    diag = pd.DataFrame([{
        "modelo": modelo,
        "proyectos": len(b), "eventos": int(y.sum()), "parametros": X.shape[1] - 1,
        "eventos_por_parametro": round(eventos_por_parametro, 1),
        "AUC": round(roc_auc_score(y, prob), 3),
        "hosmer_lemeshow_chi2": round(hl["chi2"], 1), "hosmer_lemeshow_gl": hl["gl"],
        "hosmer_lemeshow_p": round(hl["p_valor"], 4),
        "max_dif_deciles_puntos": round(float(((hl["tabla"]["observados"] - hl["tabla"]["esperados"]).abs()
                                               / hl["tabla"]["n"]).max() * 100), 1),
        "VIF_maximo": round(float(max(vif)), 2) if vif else np.nan,
        "variables": ", ".join(variables),
        "nota": "" if conjunto is COVARIABLES else "Modelo reducido: pocos eventos por parámetro para el modelo completo"}])
    diag.attrs["deciles"] = hl["tabla"].assign(modelo=modelo)
    return prob, diag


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

def ejecutar(d: DatosIntegrados, carpeta: Path) -> Resultado:
    df, conteo, llave = paso_poblacion(d)
    ind = PRINCIPAL
    p_esp, diag = paso_ajuste(df, ind)
    p_ent, diag_ent = paso_ajuste(df, ind, "entidad")
    por_nivel, infos, tablas_emb = {}, [], []
    for nivel in NIVELES:
        t, info = paso_embudo(df, ind, p_ent if nivel == "entidad" else p_esp, nivel)
        por_nivel[nivel] = t
        infos.append(info)
        tablas_emb.append(t)

    carpeta.mkdir(parents=True, exist_ok=True)
    t_sede, info_sede = por_nivel["sede"], infos[0]
    fig = fig_embudo(t_sede, info_sede, "todos")
    figuras = [carpeta / "1_embudo_sede.png"]
    fig.savefig(figuras[-1]); plt.close(fig)

    resumen = _resumen(infos, tablas_emb)
    deciles = pd.concat([diag.attrs["deciles"], diag_ent.attrs["deciles"]], ignore_index=True)
    diag.attrs.clear(); diag_ent.attrs.clear()
    diags = pd.concat([diag, diag_ent], ignore_index=True)
    deciles["observado_%"] = (deciles["observados"] / deciles["n"] * 100).round(1)
    deciles["esperado_%"] = (deciles["esperados"] / deciles["n"] * 100).round(1)
    deciles = deciles[["modelo", "g", "n", "observado_%", "esperado_%"]].rename(columns={"g": "decil"})
    tablas = {"resumen": (conteo, resumen), "modelo_ajuste": (diags, deciles)}
    for nivel in NIVELES:
        tablas[HOJAS[nivel]] = tabla_salida(por_nivel[nivel])
    lectura = _lectura(d, conteo, resumen, tablas, diags)
    return Resultado(tablas, figuras, lectura)


def _lista(t: pd.DataFrame, clase_inicio: str, maximo: int = 8) -> str:
    s = t[t["clase_con_sobredispersion"].str.startswith(clase_inicio)]
    if s.empty:
        return "ninguno"
    nombres = [f"{a} (O/E {oe.split(' ')[0]})" for a, oe in zip(s["actor"], s["O/E_IC95"])]
    extra = f" y {len(nombres) - maximo} más" if len(nombres) > maximo else ""
    return "; ".join(nombres[:maximo]) + extra


def _lectura(d, conteo, resumen, tablas, diag) -> str:
    c = conteo.set_index("indicador")
    i12 = INDICADORES[PRINCIPAL]
    r12 = resumen.set_index("nivel")
    g = diag[diag["modelo"] == "Todos los proyectos"].iloc[0]
    txt = f"""M2 ACTORES - LECTURA DE RESULTADOS
Corte de datos: {d.fecha_corte.date()}.

1. PREGUNTA
¿Qué sedes y facultades liquidan sus proyectos a tiempo más o menos de lo que se esperaría,
dado el tipo de proyectos que manejan?

2. INDICADOR (hoja resumen)
- {i12}: {c.loc[i12, 'porcentaje_IC95']} de {c.loc[i12, 'proyectos']} proyectos cuyo plazo ya venció
  (proporción simple, sin censura). Población: la de M1.

3. AJUSTE POR TIPO DE PROYECTO (hoja modelo_ajuste)
- Una regresión logística con modalidad, valor, duración, año de fin y plazo (sin ningún actor)
  da la probabilidad esperada de cada proyecto (estandarización indirecta; Spiegelhalter, 2005).
- Diagnóstico: AUC = {g['AUC']:.2f}; Hosmer-Lemeshow chi2 = {g['hosmer_lemeshow_chi2']:.1f} (gl = {g['hosmer_lemeshow_gl']}, p = {g['hosmer_lemeshow_p']:.3f});
  mayor diferencia por decil = {g['max_dif_deciles_puntos']:.1f} puntos; VIF máximo = {g['VIF_maximo']:.2f};
  {g['eventos_por_parametro']:.0f} eventos por parámetro (mínimo recomendado: 10).
- El modelo solo aporta probabilidades esperadas; la dependencia entre proyectos la recoge phi.

4. CLASIFICACIÓN (figura 1 y hojas por nivel)
- O/E con IC exacto, clase por colas exactas Poisson-binomial y límites ampliados por phi.
"""
    for clave, nivel in NIVELES.items():
        if nivel not in r12.index:
            continue
        r = r12.loc[nivel]
        t = tablas[HOJAS[clave]]
        mejor = int(r[CLASES[0]] + r[CLASES[1]]); peor = int(r[CLASES[3]] + r[CLASES[4]])
        txt += (f"{nivel} ({r['evaluados (n >= %d)' % N_MIN]} de {r['actores']} evaluados; phi = {r['sobredispersion_phi']:.2f}):\n"
                f"  Mejor: {mejor}. Dentro: {int(r[CLASES[2]])}. Peor: {peor}. "
                f"Atípicos aun con sobredispersión: {int(r['atipicos aun con sobredispersion'])}.\n"
                f"  - Mejor (99,8 %): {_lista(t, 'Mejor de lo esperado (99,8')}\n"
                f"  - Peor (99,8 %): {_lista(t, 'Peor de lo esperado (99,8')}\n")
    return txt
