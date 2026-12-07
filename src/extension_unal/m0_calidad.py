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
    r[fase == 1] = "Formulación"
    r[(fase == 2) & (sub == "En curso")] = "Ejecución"
    r[(fase == 2) & (sub == "Derogado")] = "Derogado"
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
    c[(eh == "Formulación")] = "Formulación con código Quipu"
    c[eq == "X"] = "Quipu en estado X"
    return c


def preparar(d: DatosIntegrados) -> pd.DataFrame:
    p = d.proyectos.copy()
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

    h = p[p["codigo_hermes"].notna() & p["codigo_quipu_valido"].fillna(False).astype(bool)].copy()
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
    a = p[p["origen"] == "Hermes y Quipu"].copy()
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
        pr["advertencia"] = ("Más del 20 % de celdas con frecuencia esperada < 5: leer con cautela "
                             "o agrupar las sedes pequeñas" if pr["pct_celdas_esperado_menor_5"] > 20 else "")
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

def ejecutar(d: DatosIntegrados, confianza: float = 0.95, margen: float = 0.05,
             semilla: int = 2026) -> dict[str, pd.DataFrame]:
    p = preparar(d)
    salidas = {"resumen_fuentes": resumen_fuentes(d)}
    salidas.update(cobertura(p, confianza))
    notas = list(d.notas)
    if (p["origen"] == "Hermes y Quipu").any():
        salidas.update(concordancia(p, confianza))
        salidas.update(discrepancias(p, confianza))
    else:
        notas.append("No hay proyectos cruzados entre Hermes y Quipu con este filtro: "
                     "se omiten la concordancia, las discrepancias y la muestra de auditoría.")
    salidas["problemas_registro"] = problemas_registro(d, p)
    if (p["origen"] == "Hermes y Quipu").any():
        salidas.update(muestra_auditoria(p, margen, confianza, semilla))
    salidas["notas"] = pd.DataFrame({"nota": notas})
    return salidas
