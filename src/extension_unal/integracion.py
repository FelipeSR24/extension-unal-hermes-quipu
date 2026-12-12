"""Integración de Hermes, Quipu, RUP y Alertas.

Reglas principales
- Quipu trae una fila por proyecto y fuente de financiación; se lleva a una fila por proyecto
  con la llave (empresa, codigo_quipu). El código solo no es único entre empresas.
- El cruce con Hermes se hace primero por (empresa, código). Si no hay coincidencia, el código
  existe una sola vez en Quipu y ambos registros son de la misma sede, se acepta el cruce por
  código y se marca como tal.
- El valor del proyecto se toma de Hermes: Quipu sobreestima el valor porque suma de nuevo el
  saldo de la vigencia anterior al cambiar de vigencia.
- El filtro de sede se aplica después de integrar, con la sede de Hermes o, si no existe, la de Quipu.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from . import lectura

LLAVE_Q = ["empresa", "codigo_quipu"]


@dataclass
class DatosIntegrados:
    sede: str | None
    fecha_corte: pd.Timestamp
    hermes: pd.DataFrame            # proyectos Hermes (sin registros de prueba)
    quipu_fuentes: pd.DataFrame     # Quipu, una fila por proyecto x fuente
    quipu: pd.DataFrame             # Quipu, una fila por proyecto
    enlaces: pd.DataFrame           # codigo_hermes <-> (empresa, codigo_quipu)
    proyectos: pd.DataFrame         # universo integrado: Hermes, Quipu o ambos
    rup: pd.DataFrame | None
    alertas: pd.DataFrame | None
    notas: list[str]
    entidades: pd.DataFrame | None = None  # nombre de cada entidad por NIT y de dónde salió
    ipc: pd.Series | None = None            # IPC mensual del DANE (para pesos constantes en M6)


# ----------------------------------------------------------------------------

def quipu_por_proyecto(qf: pd.DataFrame) -> pd.DataFrame:
    """Una fila por proyecto Quipu, con el resumen de sus fuentes de financiación."""
    qf = qf.sort_values(LLAVE_Q + ["linea"])
    atributos = ["sede", "archivo", "nombre_empresa", "nombre_proyecto", "fecha_creacion",
                 "codigo_area", "nombre_area", "doc_director", "nombre_director",
                 "doc_aprobacion", "nro_aprobacion", "fecha_aprobacion", "fecha_inicio",
                 "fecha_fin", "dias", "valor_proyecto", "estado", "objeto", "resultado",
                 "prefijo_modalidad", "es_extension", "tiene_reemplazo", "codigo_hermes_en_nombre"]
    base = qf.groupby(LLAVE_Q, as_index=False)[atributos].first()
    externa = qf["tipo_fuente"].eq("EXTERNA")
    fuentes = qf.assign(
        _ext=externa.astype(int),
        _ap_ext=qf["aporte_fuente"].where(externa, 0),
        _ap_int=qf["aporte_fuente"].where(~externa, 0),
    ).groupby(LLAVE_Q).agg(
        n_fuentes=("linea", "size"),
        n_fuentes_externas=("_ext", "sum"),
        aporte_externo=("_ap_ext", "sum"),
        aporte_interno=("_ap_int", "sum"),
    ).reset_index()
    nits = (qf[externa].dropna(subset=["nit_fuente"]).groupby(LLAVE_Q)["nit_fuente"]
            .agg(lambda s: ";".join(sorted(set(s)))).rename("nits_externos").reset_index())
    out = base.merge(fuentes, on=LLAVE_Q, how="left").merge(nits, on=LLAVE_Q, how="left")
    out["codigo_repetido_otra_empresa"] = out.duplicated("codigo_quipu", keep=False)
    return out


def enlazar(hermes: pd.DataFrame, quipu: pd.DataFrame) -> pd.DataFrame:
    """Tabla de enlaces codigo_hermes -> (empresa, codigo_quipu) con el tipo de cruce."""
    hv = hermes.loc[hermes["codigo_quipu_valido"], ["codigo_hermes", "empresa", "codigo_quipu", "sede"]]
    k = hv.drop(columns="sede").merge(quipu[LLAVE_Q], on=LLAVE_Q, how="inner")
    k = k.rename(columns={"empresa": "q_empresa", "codigo_quipu": "q_codigo"})
    k["tipo_cruce"] = "empresa y código"
    resto = hv[~hv["codigo_hermes"].isin(k["codigo_hermes"])]
    # Cruce solo por código: el código debe ser único en Quipu y de la misma sede
    unicos = quipu[~quipu["codigo_repetido_otra_empresa"]][LLAVE_Q + ["sede"]]
    c = resto[["codigo_hermes", "codigo_quipu", "sede"]].merge(unicos, on=["codigo_quipu", "sede"], how="inner")
    c = c.drop(columns="sede")
    c = c.rename(columns={"empresa": "q_empresa", "codigo_quipu": "q_codigo"})
    c["tipo_cruce"] = "solo código"
    enl = pd.concat([k, c], ignore_index=True)
    enl["hermes_por_quipu"] = enl.groupby(["q_empresa", "q_codigo"])["codigo_hermes"].transform("size")
    return enl


def universo(hermes: pd.DataFrame, quipu: pd.DataFrame, enlaces: pd.DataFrame) -> pd.DataFrame:
    """Proyectos de Hermes y de Quipu en una sola tabla. Columnas de Quipu con prefijo q_."""
    qp = quipu.add_prefix("q_").rename(columns={"q_empresa": "q_empresa", "q_codigo_quipu": "q_codigo"})
    h = hermes.merge(enlaces[["codigo_hermes", "q_empresa", "q_codigo", "tipo_cruce", "hermes_por_quipu"]],
                     on="codigo_hermes", how="left")
    h = h.merge(qp, on=["q_empresa", "q_codigo"], how="left")
    h["origen"] = np.where(h["q_codigo"].notna(), "Hermes y Quipu", "Solo Hermes")
    enlazados = enlaces[["q_empresa", "q_codigo"]].drop_duplicates()
    solo_q = qp.merge(enlazados, on=["q_empresa", "q_codigo"], how="left", indicator=True)
    solo_q = solo_q[solo_q["_merge"] == "left_only"].drop(columns="_merge")
    solo_q["origen"] = "Solo Quipu"
    out = pd.concat([h, solo_q], ignore_index=True)
    out["sede_final"] = out["sede"].fillna(out["q_sede"]) if "sede" in out else out["q_sede"]
    out["valor"] = out["valor_proyecto"]  # valor de referencia: Hermes
    return out


def resumen_rup(rup: pd.DataFrame) -> pd.DataFrame:
    """Una fila por proyecto Hermes con sus contratos RUP."""
    c = rup.drop_duplicates("id_contrato")
    seg = (rup.dropna(subset=["segmento"]).groupby("codigo_hermes")["segmento"]
           .agg(lambda s: ";".join(sorted(set(s)))).rename("rup_segmentos"))
    agg = c.dropna(subset=["codigo_hermes"]).groupby("codigo_hermes").agg(
        rup_n_contratos=("id_contrato", "nunique"),
        rup_valor_pesos=("valor_pesos", "sum"),
        rup_valor_smlv=("valor_smlv", "sum"),
        rup_estado=("estado_contrato", "first"),
    )
    return agg.join(seg).reset_index()


# ----------------------------------------------------------------------------

def cargar_e_integrar(cfg: Config) -> DatosIntegrados:
    print("Leyendo archivos...")
    qf = lectura.leer_quipu(cfg.buscar("quipu"))
    h = lectura.leer_hermes(cfg.buscar("hermes_proyectos"))
    rup_r = cfg.buscar("hermes_rup")
    al_r = cfg.buscar("alertas")
    rup = lectura.leer_rup(rup_r[0] if rup_r else None)
    alertas = lectura.leer_alertas(al_r[0] if al_r else None)

    notas = []
    n_prueba = int((h["es_prueba"] | h["sede"].isna()).sum())
    h = h[~h["es_prueba"] & h["sede"].notna()].copy()
    notas.append(f"Se excluyeron {n_prueba} registros Hermes de prueba o sin sede.")
    sedes_q = sorted(qf["sede"].dropna().unique())
    sedes_h = sorted(h["sede"].dropna().unique())
    sin_quipu = [s for s in sedes_h if s not in sedes_q]
    if sin_quipu:
        notas.append("Sedes con proyectos en Hermes pero sin archivo Quipu: " + ", ".join(sin_quipu) + ".")

    if cfg.fecha_corte:
        corte = pd.Timestamp(cfg.fecha_corte)
    else:
        corte = pd.Timestamp(h["fecha_corte"].max()).normalize()
    notas.append(f"Fecha de corte: {corte.date()}.")

    print("Integrando...")
    q = quipu_por_proyecto(qf)
    enl = enlazar(h, q)
    proy = universo(h, q, enl)
    if rup is not None:
        proy = proy.merge(resumen_rup(rup), on="codigo_hermes", how="left")

    # Nombre de cada entidad por NIT, con todos los registros (antes de filtrar por sede)
    correcciones = lectura.leer_correcciones_entidades(cfg.buscar("correcciones_entidades"))
    entidades = lectura.nombres_entidad(h, rup, correcciones)
    sin_nombre = int((entidades["fuente"] == "Sin nombre en ningún registro").sum())
    if len(correcciones):
        notas.append(f"Correcciones de entidades del usuario: {len(correcciones)} NIT.")
    if sin_nombre:
        notas.append(f"{sin_nombre} NIT de entidad sin nombre en ningún registro (ver M0, hoja entidades_sin_nombre).")

    if cfg.sede:
        proy = proy[proy["sede_final"] == cfg.sede].copy()
        h = h[h["sede"] == cfg.sede].copy()
        q = q[q["sede"] == cfg.sede].copy()
        qf = qf[qf["sede"] == cfg.sede].copy()
        enl = enl[enl["codigo_hermes"].isin(h["codigo_hermes"])].copy()
        rup = rup[rup["sede"] == cfg.sede].copy() if rup is not None else None
        alertas = alertas[alertas["sede"] == cfg.sede].copy() if alertas is not None else None
        notas.append(f"Análisis filtrado a la sede {cfg.sede}.")

    print(f"  Universo: {len(proy)} proyectos "
          f"({proy['origen'].value_counts().to_dict()})")
    ipc = lectura.leer_ipc(cfg.buscar("ipc"))
    if ipc is None:
        notas.append("No se encontró el archivo del IPC del DANE: M6 queda en pesos corrientes.")
    return DatosIntegrados(cfg.sede, corte, h, qf, q, enl, proy.reset_index(drop=True),
                           rup, alertas, notas, entidades, ipc)
