"""M0. Integración y calidad: cobertura del cruce, concordancia de estados entre Hermes y Quipu,
tasas de discrepancia con intervalos de confianza y diseño de una muestra de auditoría."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .estadistica import asignacion_neyman, chi_cuadrado, kappa_cohen, tabla_proporciones
from .integracion import DatosIntegrados

FECHA_MIN_QUIPU = pd.Timestamp("2019-01-01")  # el reporte Quipu casi no trae fines anteriores


def estado_hermes_resumido(p: pd.DataFrame) -> pd.Series:
    fase, sub = p["fase_num"], p["subestado"]
    r = pd.Series("Otro", index=p.index, dtype="object")
    r[p["etapa"] == "En formulación"] = "En formulación"
    r[(fase == 1) & (p["etapa"] == "No vigente")] = "Formulación no vigente"
    r[(fase == 2) & (sub == "En curso")] = "Ejecución"
    r[(fase == 2) & (sub != "En curso")] = "Ejecución no vigente (derogado o para liquidar)"
    r[(fase == 3) & (sub == "En curso")] = "Liquidación en proceso"
    r[(fase == 3) & (sub == "Liquidado")] = "Liquidado"
    r[p["codigo_hermes"].isna()] = np.nan
    return r


def clasificar_concordancia(eh: pd.Series, eq: pd.Series) -> pd.Series:
    """Regla de negocio: Hermes en ejecución o liquidación en proceso debe estar ACTIVO en Quipu;
    Hermes liquidado debe estar LIQUIDADO en Quipu."""
    abierto = eh.isin(["Ejecución", "Liquidación en proceso"])
    c = pd.Series("Sin regla", index=eh.index, dtype="object")
    c[(abierto & (eq == "ACTIVO")) | ((eh == "Liquidado") & (eq == "LIQUIDADO"))] = "Concordante"
    c[(eh == "Liquidado") & (eq == "ACTIVO")] = "Pendiente Quipu"
    c[abierto & (eq == "LIQUIDADO")] = "Pendiente Hermes"
    c[eh == "En formulación"] = "En formulación con código Quipu"
    nv = eh.isin(["Formulación no vigente", "Ejecución no vigente (derogado o para liquidar)"])
    c[nv & (eq == "ACTIVO")] = "No vigente en Hermes, ACTIVO en Quipu"
    c[nv & (eq != "ACTIVO")] = "No vigente en Hermes"
    c[eq == "X"] = "Quipu en estado X"
    return c


def preparar(d: DatosIntegrados) -> pd.DataFrame:
    p = d.proyectos.copy()
    p["establecido"] = p["etapa"].eq("Establecido")
    p["estado_h"] = estado_hermes_resumido(p)
    ambos = p["origen"] == "Hermes y Quipu"
    p["concordancia"] = np.where(ambos, clasificar_concordancia(p["estado_h"], p["q_estado"]), np.nan)
    p["inconsistencia_estado"] = p["concordancia"].isin(["Pendiente Quipu", "Pendiente Hermes"])
    dif_ini = (p["fecha_inicio"] - p["q_fecha_inicio"]).dt.days
    p["fecha_inicio_distinta"] = ambos & dif_ini.notna() & (dif_ini != 0)
    p["director_distinto"] = (ambos & p["documento_director"].notna() & p["q_doc_director"].notna()
                              & (p["documento_director"] != p["q_doc_director"]))
    razon = p["q_valor_proyecto"] / p["valor_proyecto"]
    p["valor_quipu_mayor"] = ambos & (razon > 1.01)
    p["sede_distinta"] = ambos & p["sede"].notna() & p["q_sede"].notna() & (p["sede"] != p["q_sede"])
    p["cruce_solo_codigo"] = p["tipo_cruce"].eq("solo código")
    return p


# ----------------------------------------------------------------------------

def resumen_fuentes(d: DatosIntegrados) -> pd.DataFrame:
    filas = [
        ("Quipu", "Filas (proyecto x fuente)", len(d.quipu_fuentes)),
        ("Quipu", "Proyectos (empresa + código)", len(d.quipu)),
        ("Quipu", "Proyectos de extensión (código 3xx)", int(d.quipu["es_extension"].sum())),
        ("Quipu", "Proyectos con varias fuentes", int((d.quipu["n_fuentes"] > 1).sum())),
        ("Hermes", "Proyectos", len(d.hermes)),
        ("Hermes", "Proyectos con código Quipu válido", int(d.hermes["codigo_quipu_valido"].sum())),
        ("Cruce", "Enlaces por empresa y código", int((d.enlaces["tipo_cruce"] == "empresa y código").sum())),
        ("Cruce", "Enlaces solo por código", int((d.enlaces["tipo_cruce"] == "solo código").sum())),
        ("Universo", "Proyectos en Hermes y Quipu", int((d.proyectos["origen"] == "Hermes y Quipu").sum())),
        ("Universo", "Solo en Hermes", int((d.proyectos["origen"] == "Solo Hermes").sum())),
        ("Universo", "Solo en Quipu", int((d.proyectos["origen"] == "Solo Quipu").sum())),
    ]
    if d.rup is not None:
        filas += [("RUP", "Filas", len(d.rup)), ("RUP", "Contratos", d.rup["id_contrato"].nunique())]
    if d.alertas is not None:
        filas += [("Alertas", "Eventos", len(d.alertas)),
                  ("Alertas", "Proyectos con eventos", d.alertas["codigo_hermes"].nunique())]
    return pd.DataFrame(filas, columns=["fuente", "medida", "valor"])


def cobertura(p: pd.DataFrame, confianza: float) -> dict[str, pd.DataFrame]:
    q = p[p["q_codigo"].notna() & p["q_es_extension"].fillna(False).astype(bool)].copy()
    q["en_hermes"] = q["origen"] == "Hermes y Quipu"
    cob_q = tabla_proporciones(q, "sede_final", "en_hermes", confianza)

    # Solo proyectos establecidos (ejecución, liquidación o liquidado): los que están en formulación
    # o ya no están vigentes no tienen por qué existir en Quipu.
    h = p[p["establecido"] & p["codigo_quipu_valido"].fillna(False).astype(bool)].copy()
    h["en_quipu"] = h["origen"] == "Hermes y Quipu"
    cob_h = tabla_proporciones(h, "sede_final", "en_quipu", confianza)

    no = h[~h["en_quipu"]].copy()
    motivo = pd.Series("Otro motivo", index=no.index, dtype="object")
    motivo[no["fecha_fin_ejecucion"] < FECHA_MIN_QUIPU] = "Terminó antes de 2019 (fuera del reporte Quipu)"
    sedes_q = set(p.loc[p["q_codigo"].notna(), "q_sede"].dropna())
    motivo[~no["sede"].isin(sedes_q)] = "Sede sin archivo Quipu"
    no["motivo"] = motivo
    if no.empty:
        motivos = pd.DataFrame(columns=["sede_final"])
    else:
        motivos = no.groupby(["sede_final", "motivo"]).size().unstack(fill_value=0).reset_index()
    return {"cobertura_quipu": cob_q, "cobertura_hermes": cob_h, "no_cruzados_motivo": motivos}


def concordancia(p: pd.DataFrame, confianza: float) -> dict[str, pd.DataFrame]:
    a = p[p["origen"] == "Hermes y Quipu"].copy()
    tabla = pd.crosstab(a["estado_h"], a["q_estado"], margins=True, margins_name="Total").reset_index()
    clases = a.groupby(["sede_final", "concordancia"]).size().unstack(fill_value=0)
    clases.loc["TOTAL"] = clases.sum()
    clases = clases.reset_index()

    # Kappa sobre 'liquidado sí/no' en los proyectos con regla definida
    base = a[a["estado_h"].isin(["Ejecución", "Liquidación en proceso", "Liquidado"])
             & a["q_estado"].isin(["ACTIVO", "LIQUIDADO"])]
    filas = []
    for sede, g in list(base.groupby("sede_final")) + [("TOTAL", base)]:
        k = kappa_cohen(g["estado_h"].eq("Liquidado"), g["q_estado"].eq("LIQUIDADO"), confianza)
        filas.append({"sede": sede, **k})
    kappa = pd.DataFrame(filas)
    return {"estados_cruzados": tabla, "concordancia_por_sede": clases, "kappa_liquidado": kappa}


def discrepancias(p: pd.DataFrame, confianza: float) -> dict[str, pd.DataFrame]:
    a = p[(p["origen"] == "Hermes y Quipu") & p["establecido"]].copy()
    indicadores = {
        "inconsistencia_estado": "Estado inconsistente (pendiente en Hermes o en Quipu)",
        "fecha_inicio_distinta": "Fecha de inicio distinta",
        "director_distinto": "Documento del director distinto",
        "sede_distinta": "Sede distinta",
        "cruce_solo_codigo": "Cruce solo por código (empresa distinta)",
        "valor_quipu_mayor": "Valor Quipu > Hermes (informativo: falla de vigencias en Quipu)",
    }
    partes, pruebas = [], []
    for col, nombre in indicadores.items():
        t = tabla_proporciones(a, "sede_final", col, confianza)
        t.insert(0, "indicador", nombre)
        partes.append(t)
        pr = chi_cuadrado(a, "sede_final", col)
        pr["advertencia"] = ("Más del 20 % de celdas con frecuencia esperada < 5 (regla de Cochran): usar el "
                             "p-valor de Monte Carlo" if pr["pct_celdas_esperado_menor_5"] > 20 else "")
        pruebas.append({"indicador": nombre, **pr})
    tasas = pd.concat(partes, ignore_index=True)
    return {"discrepancias_por_sede": tasas, "pruebas_chi2_sede": pd.DataFrame(pruebas)}


def problemas_registro(d: DatosIntegrados, p: pd.DataFrame) -> pd.DataFrame:
    h, q = d.hermes, d.quipu
    cod = h.loc[h["codigo_quipu"].notna() & (h["codigo_quipu"] != 0), "codigo_quipu"]
    activo_vencido = (q["estado"] == "ACTIVO") & (q["fecha_fin"] < d.fecha_corte)
    filas = [
        ("Hermes", "Código Quipu vacío", int(h["codigo_quipu"].isna().sum())),
        ("Hermes", "Código Quipu igual a 0", int((h["codigo_quipu"] == 0).sum())),
        ("Hermes", "Código Quipu con longitud anómala", int((h["codigo_quipu"].notna() & (h["codigo_quipu"] != 0)
                                                              & ~h["codigo_quipu_valido"]).sum())),
        ("Hermes", "Códigos Quipu asignados a más de un proyecto", int(cod[cod.duplicated(keep=False)].nunique())),
        ("Hermes", "Porcentaje de cumplimiento fuera de [0, 1]",
         int((~h["pct_cumplimiento"].between(0, 1) & h["pct_cumplimiento"].notna()).sum())),
        ("Hermes", "Facultad vacía (se completa con la UAB)", int(h["facultad_vacia"].sum())),
        ("Hermes", "Establecidos con fin de ejecución anterior al inicio (duración = Sin dato)",
         int((h["establecido"] & (h["fecha_fin_ejecucion"] < h["fecha_inicio"])).sum())),
        ("Hermes", "Entidad escrita pero sin documento reconocible",
         int((h["entidad_contratante"].notna() & h["entidad_documento"].isna()).sum())),
        ("Hermes", "NIT de entidad sin nombre en ningún registro",
         int((d.entidades["fuente"] == "Sin nombre en ningún registro").sum()) if d.entidades is not None else 0),
        ("Cruce", "No vigente en Hermes (fuera del ciclo de vida) y ACTIVO en Quipu",
         int((p["concordancia"] == "No vigente en Hermes, ACTIVO en Quipu").sum())),
        ("Quipu", "Proyectos en estado X", int((q["estado"] == "X").sum())),
        ("Quipu", "Proyectos ACTIVOS con fecha fin vencida", int(activo_vencido.sum())),
        ("Quipu", "Fecha fin anterior a la de inicio", int((q["fecha_fin"] < q["fecha_inicio"]).sum())),
        ("Quipu", "Valor del proyecto 0 o 1 peso", int(q["valor_proyecto"].isin([0, 1]).sum())),
        ("Quipu", "Nombre con tildes perdidas (�)", int(q["tiene_reemplazo"].sum())),
        ("Quipu", "Código repetido en otra empresa", int(q["codigo_repetido_otra_empresa"].sum())),
        ("Quipu", "Proyectos que no son de extensión (código 2xx)", int((~q["es_extension"]).sum())),
    ]
    con_h = q["codigo_hermes_en_nombre"].notna()
    if con_h.any():
        x = q[con_h].merge(h[["codigo_hermes", "empresa", "codigo_quipu"]], left_on="codigo_hermes_en_nombre",
                           right_on="codigo_hermes", how="left", suffixes=("", "_h"))
        filas += [("Quipu", "Nombre con código Hermes (H: nnnnn)", int(con_h.sum())),
                  ("Quipu", "  ... cuyo código Hermes apunta a otro código Quipu",
                   int((x["codigo_hermes"].notna() & (x["codigo_quipu_h"] != x["codigo_quipu"])).sum()))]
    return pd.DataFrame(filas, columns=["sistema", "problema", "casos"])


def semaforo_pimre(d: DatosIntegrados) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Semáforo de la Matriz de Seguimiento PIMRE al corte, para proyectos activos en Hermes
    (formulación vigente o establecidos sin liquidar), por sede: ALERTA FIN EJECUCIÓN y ALERTA
    LIQUIDACIÓN QUIPU (meses vencidos = días / 30 desde FECHA FIN EJECUCION y desde FECHA
    LIQUIDACION QUIPU)."""
    from .semaforo import CATEGORIAS, NA, semaforo_actual
    p = d.proyectos[d.proyectos["codigo_hermes"].notna()]
    sem = semaforo_actual(p, d.fecha_corte)
    activos = p.index[sem["alerta_fin_ejecucion"] != NA]
    salida = []
    for col, nombre in (("alerta_fin_ejecucion", "ALERTA FIN EJECUCIÓN"), ("alerta_liquidacion_quipu", "ALERTA LIQUIDACIÓN QUIPU")):
        t = pd.crosstab(p.loc[activos, "sede_final"], sem.loc[activos, col]).reindex(columns=CATEGORIAS, fill_value=0)
        t.loc["TOTAL"] = t.sum()
        t.insert(0, "activos", t.sum(axis=1))
        t = t.reset_index().rename(columns={"sede_final": "sede"})
        t.insert(0, "alerta", nombre)
        salida.append(t)
    return salida[0], salida[1]


def entidades_sin_nombre(d: DatosIntegrados) -> pd.DataFrame:
    """NIT sin nombre en ningún registro, con el nombre de un proyecto y una sugerencia automática
    para que el usuario confirme el nombre en el archivo de correcciones."""
    from .lectura import sugerir_nombre
    if d.entidades is None:
        return pd.DataFrame()
    nits = d.entidades.index[d.entidades["fuente"] == "Sin nombre en ningún registro"]
    h = d.hermes[d.hermes["entidad_documento"].isin(nits)]
    if h.empty:
        return pd.DataFrame()
    g = h.groupby("entidad_documento").agg(proyectos=("codigo_hermes", "size"), sede=("sede", "first"),
                                           nombre_proyecto=("nombre_proyecto", "first"))
    g["sugerencia_a_confirmar"] = g["nombre_proyecto"].map(sugerir_nombre)
    return g.reset_index().rename(columns={"entidad_documento": "nit"})


def muestra_auditoria(p: pd.DataFrame, margen: float, confianza: float, semilla: int) -> dict[str, pd.DataFrame]:
    """Muestra estratificada por sede de proyectos con regla de concordancia, para verificar
    expedientes y estimar la tasa real de inconsistencia de estado."""
    a = p[(p["origen"] == "Hermes y Quipu") & p["concordancia"].isin(
        ["Concordante", "Pendiente Quipu", "Pendiente Hermes"])]
    est = a.groupby("sede_final").agg(N=("codigo_hermes", "size"),
                                      p=("inconsistencia_estado", "mean")).reset_index()
    est = est.rename(columns={"sede_final": "estrato"})
    plan = asignacion_neyman(est, margen, confianza)
    rng = np.random.default_rng(semilla)
    sel = []
    for _, fila in plan.iterrows():
        g = a[a["sede_final"] == fila["estrato"]]
        idx = rng.choice(len(g), size=int(fila["n_h"]), replace=False)
        sel.append(g.iloc[np.sort(idx)])
    cols = ["sede_final", "codigo_hermes", "codigo_quipu", "empresa", "nombre_proyecto", "estado_hermes",
            "q_estado", "concordancia", "fecha_fin_ejecucion", "q_fecha_fin"]
    muestra = pd.concat(sel)[cols].reset_index(drop=True)
    plan = plan.rename(columns={"estrato": "sede", "N": "N_proyectos", "p": "p_observada",
                                "p_usada": "p_para_calculo", "S": "desv_estandar", "n_h": "n_muestra"})
    plan.loc[len(plan)] = {"sede": "TOTAL", "N_proyectos": plan["N_proyectos"].sum(),
                           "n_muestra": plan["n_muestra"].sum()}
    return {"plan_muestra_auditoria": plan, "muestra_auditoria": muestra}


# ----------------------------------------------------------------------------
# Salida compacta
# ----------------------------------------------------------------------------

def _pct(p, li, ls) -> str:
    if pd.isna(p):
        return ""
    return f"{p * 100:.1f} % ({li * 100:.1f} a {ls * 100:.1f})"


def tabla_cobertura(cob: dict) -> pd.DataFrame:
    q = cob["cobertura_quipu"].rename(columns={"sede_final": "sede"})
    h = cob["cobertura_hermes"].rename(columns={"sede_final": "sede"})
    out = pd.DataFrame({"sede": q["sede"], "proyectos_quipu_extension": q["n"],
                        "con_pareja_en_hermes_IC95": [_pct(*r) for r in q[["proporcion", "ic_inf", "ic_sup"]].values]})
    hh = pd.DataFrame({"sede": h["sede"], "proyectos_hermes_con_codigo": h["n"],
                       "encontrados_en_quipu_IC95": [_pct(*r) for r in h[["proporcion", "ic_inf", "ic_sup"]].values]})
    out = out.merge(hh, on="sede", how="outer")
    mot = cob["no_cruzados_motivo"].rename(columns={"sede_final": "sede"})
    if len(mot.columns) > 1:
        mot = mot.rename(columns={
            "Terminó antes de 2019 (fuera del reporte Quipu)": "no_cruzados_fin_antes_2019",
            "Sede sin archivo Quipu": "no_cruzados_sede_sin_quipu", "Otro motivo": "no_cruzados_otro"})
        tot = mot.drop(columns="sede").sum()
        mot = pd.concat([mot, pd.DataFrame([{"sede": "TOTAL", **tot}])], ignore_index=True)
        out = out.merge(mot, on="sede", how="left")
    orden = [x for x in out["sede"] if x != "TOTAL"] + ["TOTAL"]
    out = out.set_index("sede").loc[orden].reset_index()
    for c in ["proyectos_quipu_extension", "proyectos_hermes_con_codigo", "no_cruzados_fin_antes_2019",
              "no_cruzados_sede_sin_quipu", "no_cruzados_otro"]:
        if c in out:
            out[c] = out[c].fillna(0).astype(int)
    cols = [c for c in ["sede", "proyectos_quipu_extension", "con_pareja_en_hermes_IC95",
                        "proyectos_hermes_con_codigo", "encontrados_en_quipu_IC95", "no_cruzados_fin_antes_2019",
                        "no_cruzados_sede_sin_quipu", "no_cruzados_otro"] if c in out]
    return out[cols].fillna("")


def tabla_concordancia(conc: dict) -> pd.DataFrame:
    c = conc["concordancia_por_sede"].rename(columns={"sede_final": "sede"})
    k = conc["kappa_liquidado"][["sede", "n", "kappa", "ic_inf", "ic_sup"]]
    k = k.assign(kappa_IC95=[f"{a:.2f} ({b:.2f} a {d:.2f})" for a, b, d in k[["kappa", "ic_inf", "ic_sup"]].values])
    return c.merge(k[["sede", "kappa_IC95"]], on="sede", how="left")


def tabla_discrepancias(disc: dict) -> pd.DataFrame:
    t = disc["discrepancias_por_sede"]
    principales = ["Estado inconsistente (pendiente en Hermes o en Quipu)", "Fecha de inicio distinta",
                   "Documento del director distinto"]
    t = t[t["indicador"].isin(principales)].copy()
    t["valor"] = [_pct(*r) for r in t[["proporcion", "ic_inf", "ic_sup"]].values]
    ancho = t.pivot(index="sede_final", columns="indicador", values="valor")[principales]
    n = t.drop_duplicates("sede_final").set_index("sede_final")["n"]
    ancho.insert(0, "proyectos_cruzados", n.astype(int))
    orden = [x for x in ancho.index if x != "TOTAL"] + ["TOTAL"]
    ancho = ancho.loc[orden].reset_index().rename(columns={"sede_final": "sede"})
    pr = disc["pruebas_chi2_sede"].set_index("indicador")
    fila = {"sede": "Chi-cuadrado sede x indicador: p-valor (V de Cramér)", "proyectos_cruzados": ""}
    for ind in principales:
        if ind in pr.index and pd.notna(pr.loc[ind, "p_valor"]):
            mc = pr.loc[ind, "p_valor_monte_carlo"]
            fila[ind] = (f"p = {pr.loc[ind, 'p_valor']:.4f}" + (f"; Monte Carlo p = {mc:.4f}" if pd.notna(mc) else "")
                         + f" (V = {pr.loc[ind, 'v_cramer']:.2f})")
    return pd.concat([ancho, pd.DataFrame([fila])], ignore_index=True)


def _indicadores(d: DatosIntegrados, p: pd.DataFrame, cob: dict, conc: dict | None, disc: dict | None,
                 plan: pd.DataFrame | None) -> pd.DataFrame:
    fq = cob["cobertura_quipu"].set_index("sede_final").loc["TOTAL"]
    fh = cob["cobertura_hermes"].set_index("sede_final").loc["TOTAL"]
    filas = [
        ("Proyectos en Hermes (sin pruebas)", f"{len(d.hermes):,}"),
        ("  ... establecidos (ejecución, liquidación o liquidado)", f"{int(d.hermes['establecido'].sum()):,}"),
        ("  ... en formulación", f"{int((d.hermes['etapa'] == 'En formulación').sum()):,}"),
        ("  ... no vigentes (salieron del ciclo de vida)", f"{int((d.hermes['etapa'] == 'No vigente').sum()):,}"),
        ("Proyectos en Quipu (empresa + código)", f"{len(d.quipu):,}"),
        ("Proyectos en ambos sistemas", f"{int((p['origen'] == 'Hermes y Quipu').sum()):,}"),
        ("Quipu de extensión con pareja en Hermes", _pct(fq["proporcion"], fq["ic_inf"], fq["ic_sup"])),
        ("Hermes establecidos con código Quipu encontrados en Quipu", _pct(fh["proporcion"], fh["ic_inf"], fh["ic_sup"])),
    ]
    if conc is not None:
        k = conc["kappa_liquidado"].set_index("sede").loc["TOTAL"]
        filas.append(("Kappa de Cohen, estado liquidado (IC 95 %)", f"{k['kappa']:.2f} ({k['ic_inf']:.2f} a {k['ic_sup']:.2f})"))
    if disc is not None:
        t = disc["discrepancias_por_sede"]
        e = t[(t["indicador"].str.startswith("Estado")) & (t["sede_final"] == "TOTAL")].iloc[0]
        filas.append(("Proyectos con estado inconsistente (IC 95 %)", f"{int(e['casos'])} - " + _pct(e["proporcion"], e["ic_inf"], e["ic_sup"])))
    if plan is not None:
        filas.append(("Muestra de auditoría (expedientes a revisar)", str(int(plan["n_muestra"].iloc[-1]))))
    return pd.DataFrame(filas, columns=["indicador", "valor"])


def _lectura(d, ind: pd.DataFrame, conc, disc) -> str:
    v = dict(ind.values)
    sede = d.sede or "toda la universidad"
    txt = f"""M0 INTEGRACIÓN Y CALIDAD - LECTURA DE RESULTADOS
Alcance: {sede}. Corte de datos: {d.fecha_corte.date()}.

1. QUÉ SE HIZO
Se unieron los reportes de Hermes (seguimiento técnico) y Quipu (financiero) con la llave
empresa + código Quipu, y se midió qué tan completos y coherentes son entre sí.
- Etapa del proyecto en Hermes: de {v['Proyectos en Hermes (sin pruebas)']} proyectos, {v['  ... establecidos (ejecución, liquidación o liquidado)']} están establecidos
  (ejecución, liquidación o liquidado), {v['  ... en formulación']} están en formulación y {v['  ... no vigentes (salieron del ciclo de vida)']} ya no están vigentes
  (salieron del ciclo de vida). Las cifras de cobertura, concordancia y discrepancias
  se calculan solo con los establecidos: los otros no han existido como proyecto en ejecución.

2. COBERTURA DEL CRUCE (hoja cobertura)
- Proyectos de extensión de Quipu que tienen su pareja en Hermes: {v['Quipu de extensión con pareja en Hermes']}.
- Proyectos establecidos de Hermes con código Quipu que aparecen en Quipu: {v['Hermes establecidos con código Quipu encontrados en Quipu']}.
- Entre paréntesis va el intervalo de confianza del 95 % (método de Wilson).
- Casi todos los proyectos de Hermes que no aparecen en Quipu terminaron antes de 2019: el reporte
  Quipu no los incluye. No son errores de registro.
"""
    if conc is not None:
        n_nv = int(conc["concordancia_por_sede"].set_index("sede_final").get(
            "No vigente en Hermes, ACTIVO en Quipu", pd.Series(dtype=float)).get("TOTAL", 0))
        txt += f"""
3. CONCORDANCIA DE ESTADOS (hojas estados_cruzados y concordancia)
- Regla: un proyecto liquidado en Hermes debe estar LIQUIDADO en Quipu; uno en ejecución o en
  liquidación debe estar ACTIVO.
- Kappa de Cohen: {v['Kappa de Cohen, estado liquidado (IC 95 %)']}. Mide el acuerdo descontando el azar
  (0 = azar, 1 = perfecto; según Landis y Koch, 1977: 0,61 a 0,80 sustancial y más de 0,80 casi perfecto).
- Inconsistentes: {v['Proyectos con estado inconsistente (IC 95 %)']}.
  "Pendiente Hermes": liquidado en Quipu pero abierto en Hermes. "Pendiente Quipu": lo contrario.
- La hoja estados_cruzados muestra todas las etapas solo como descripción. Aparte, hay
  {n_nv} proyectos no vigentes en Hermes (fuera del ciclo de vida) que siguen ACTIVOS en Quipu:
  conviene cerrarlos en Quipu (hoja problemas_registro).
"""
    if disc is not None:
        txt += """
4. DISCREPANCIAS POR SEDE (hoja discrepancias)
- Para cada sede, porcentaje de proyectos con estado inconsistente, fecha de inicio distinta y
  documento del director distinto, con IC 95 %.
- La última fila prueba si la sede se asocia con cada discrepancia (chi-cuadrado). La V de Cramér
  mide la fuerza de esa asociación (0 a 1; menos de 0,1 es débil).
- No se compara el valor del proyecto: Quipu lo sobreestima por la falla de vigencias.
"""
    if "Muestra de auditoría (expedientes a revisar)" in v:
        txt += f"""
5. MUESTRA DE AUDITORÍA (hoja muestra_auditoria)
- {v['Muestra de auditoría (expedientes a revisar)']} expedientes elegidos al azar por sede (muestreo estratificado con asignación de
  Neyman), suficientes para estimar la tasa real de inconsistencia con un margen de error de 5 %
  y 95 % de confianza. Revisarlos permite saber cuál de los dos sistemas tiene el dato correcto.
"""
    return txt


def _lectura_semaforo(sem) -> str:
    fin, liq = (t.set_index("sede").loc["TOTAL"] for t in sem)
    n = int(fin["activos"])
    if n == 0:
        return ""
    def pct(fila, cats):
        return sum(fila[c] for c in cats) / n * 100
    altas = ["4. ALERTA ALTA", "5. ALERTA DE EXTEMPORANEIDAD"]
    return f"""
6. SEMÁFORO PIMRE AL CORTE (hoja semaforo_pimre)
- Mismas categorías de la Matriz de Seguimiento a Proyectos de Extensión: meses vencidos = días / 30
  hasta la fecha de corte; 0 no vencido, baja <= 6, media <= 10, media alta <= 15, alta <= 25,
  extemporaneidad > 25. Se aplica a los {n} proyectos activos en Hermes (formulación vigente o
  establecidos sin liquidar).
- Desde la FECHA FIN EJECUCION: {fin['0. NO VENCIDO']} no vencidos; {pct(fin, altas):.0f} % en alerta alta o extemporaneidad.
- Desde la FECHA LIQUIDACION QUIPU (plazo normativo): {liq['0. NO VENCIDO']} dentro del plazo; {pct(liq, altas):.0f} % en alerta alta o
  extemporaneidad.
"""


DESCRIPCIONES = {
    "indicadores_clave": "Resumen de una página con las cifras principales.",
    "cobertura": "Por sede: proyectos de cada sistema que encuentran su pareja en el otro (IC 95 %), y motivos de los no cruzados.",
    "estados_cruzados": "Estado en Hermes (filas) frente a estado en Quipu (columnas), proyectos cruzados de todas las etapas (descriptivo).",
    "concordancia": "Por sede: clasificación de la concordancia de estados y kappa de Cohen (IC 95 %).",
    "discrepancias": "Por sede, proyectos establecidos: porcentaje de discrepancias (IC 95 %) y prueba chi-cuadrado de asociación con la sede.",
    "semaforo_pimre": ("Semáforo de la Matriz de Seguimiento PIMRE al corte, proyectos activos en Hermes, por sede: "
                       "meses vencidos (días / 30) desde el fin de ejecución y desde la fecha de liquidación Quipu."),
    "problemas_registro": "Conteo de problemas de registro detectados en Hermes y en Quipu.",
    "entidades_sin_nombre": ("NIT sin nombre en ningún registro, con una sugerencia tomada del nombre del proyecto. "
                             "Confirme y copie nit,nombre en data/raw/correcciones_entidades.csv."),
    "muestra_auditoria": "Plan de muestreo por sede y lista de proyectos seleccionados al azar para revisar.",
    "diccionario_variables": ("Diccionario de las variables de análisis: columnas de origen, cálculo, tipo y escala de "
                              "medición, unidad, categorías y módulos que las usan."),
    "descriptivo": ("Población de análisis (M3 a M5): resumen de variables numéricas (incluye asimetría y atípicos de "
                    "Tukey), frecuencias de las categóricas, faltantes por columna original y correlaciones de Spearman."),
}


def ejecutar(d: DatosIntegrados, confianza: float = 0.95, margen: float = 0.05,
             semilla: int = 2026, carpeta=None) -> tuple[dict[str, pd.DataFrame], str]:
    """Calidad e integración y, si se da `carpeta`, análisis descriptivo con sus figuras."""
    p = preparar(d)
    cob = cobertura(p, confianza)
    hay_cruce = (p["origen"] == "Hermes y Quipu").any()
    conc = concordancia(p, confianza) if hay_cruce else None
    disc = discrepancias(p, confianza) if hay_cruce else None
    aud = muestra_auditoria(p, margen, confianza, semilla) if hay_cruce else None
    plan = aud["plan_muestra_auditoria"] if aud else None

    ind = _indicadores(d, p, cob, conc, disc, plan)
    tablas = {"indicadores_clave": ind, "cobertura": tabla_cobertura(cob)}
    if hay_cruce:
        tablas["estados_cruzados"] = conc["estados_cruzados"]
        tablas["concordancia"] = tabla_concordancia(conc)
        tablas["discrepancias"] = tabla_discrepancias(disc)
    sem = semaforo_pimre(d)
    tablas["semaforo_pimre"] = sem
    tablas["problemas_registro"] = problemas_registro(d, p)
    sin_nombre = entidades_sin_nombre(d)
    if len(sin_nombre):
        tablas["entidades_sin_nombre"] = sin_nombre
    if aud:
        pl = plan[["sede", "N_proyectos", "p_observada", "n_muestra"]].copy()
        pl["p_observada"] = pl["p_observada"].round(3)
        tablas["muestra_auditoria"] = (pl, aud["muestra_auditoria"])
    texto_desc = ""
    from . import descriptivo
    tablas["diccionario_variables"] = descriptivo.tabla_diccionario()
    try:
        from .m5_alerta import paso_datos
        base, _ = paso_datos(d)
        desc = descriptivo.describir(base)
        tablas["descriptivo"] = (desc["numericas"], desc["categoricas"], desc["faltantes"], desc["correlaciones"])
        if carpeta is not None:
            descriptivo.figuras(desc, carpeta)
        texto_desc = descriptivo.lectura(desc)
    except Exception as e:  # p. ej., una sede sin proyectos terminados
        texto_desc = f"\n7. ANÁLISIS DESCRIPTIVO\n- No se pudo calcular con este alcance ({e}).\n"
    notas = list(d.notas)
    if not hay_cruce:
        notas.append("No hay proyectos cruzados entre Hermes y Quipu con este filtro: se omiten la "
                     "concordancia, las discrepancias y la muestra de auditoría.")
    texto = _lectura(d, ind, conc, disc) + _lectura_semaforo(sem) + texto_desc + "\nNOTAS\n" + "\n".join("- " + n for n in notas) + "\n"
    return tablas, texto
