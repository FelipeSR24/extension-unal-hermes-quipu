"""M0. Datos: integración de Hermes, Quipu, RUP, alertas e IPC; diccionario de variables, análisis
descriptivo y calidad de los datos (cobertura, concordancia, discrepancias y auditoría).

Cada sección conserva la documentación del archivo del que viene."""

from __future__ import annotations


# ================================================================================================
# INTEGRACION
# ================================================================================================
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


from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import Config
from . import base as lectura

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


# ================================================================================================
# DESCRIPTIVO
# ================================================================================================
"""Análisis descriptivo de las variables de análisis y diccionario de variables derivadas.

Responde a la pauta 8 del Trabajo Final: diccionario de variables (explicación, unidad y categorías)
y análisis descriptivo completo de los datos. Se describe la población de análisis de M3, M4 y M5:
proyectos Hermes establecidos (ejecución, liquidación o liquidado) que terminaron ejecución entre
2018-01-01 y la fecha de corte.

Para cada variable numérica: tamaño, faltantes, media, desviación estándar, cuartiles, asimetría,
curtosis y atípicos por la regla de Tukey (fuera de Q1 - 1,5 RIC o Q3 + 1,5 RIC; Tukey, 1977).
Para cada categórica: frecuencias absolutas y relativas. El tiempo hasta liquidar se resume con
Kaplan-Meier porque una parte está censurada (los no liquidados): su media simple entre los
liquidados subestima el tiempo real.
"""


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Diccionario de variables de análisis: (variable, columnas de origen, cálculo, tipo y escala,
# unidad, categorías o rango, módulos que la usan)
DICCIONARIO = [
    ("dias", "FECHA FIN EJECUCION; FECHA FIN PROCESO LIQUIDACION (Hermes)",
     "Liquidados: fin proceso liquidación - fin ejecución. No liquidados: fecha de corte - fin ejecución (censurado).",
     "Cuantitativa continua (razón)", "días", ">= 0", "M3, M4, M5"),
    ("evento", "ESTADO HERMES; FECHA FIN PROCESO LIQUIDACION",
     "1 si el subestado es Liquidado y hay fecha de liquidación (o de resolución); 0 si no (censurado).",
     "Cualitativa dicotómica (nominal)", "-", "1 = liquidado; 0 = censurado", "M3, M4, M5"),
    ("plazo_dias", "FECHA LIQUIDACION QUIPU; FECHA FIN EJECUCION",
     "FECHA LIQUIDACION QUIPU - FECHA FIN EJECUCION; 180 si falta o está fuera de 1 a 400 días.",
     "Cuantitativa discreta (razón)", "días", "60 (sin entidad) o 180 a 184 (con entidad)", "M3, M4, M5"),
    ("plazo_g", "plazo_dias", "60 días si plazo_dias <= 90; 6 meses en otro caso.",
     "Cualitativa dicotómica (nominal)", "-", "60 días (sin entidad contratante); 6 meses (con entidad)", "M3, M4"),
    ("liquidacion_plazo", "dias; evento; plazo_dias",
     "1 si se liquidó con dias <= plazo_dias. Solo proyectos cuyo plazo ya venció al corte.",
     "Cualitativa dicotómica (nominal)", "-", "1 = dentro del plazo; 0 = fuera", "M3, M4"),
    ("antes_alerta_alta", "dias; evento; plazo_dias",
     "1 si se liquidó con dias <= plazo_dias + 15 x 30. Solo proyectos que ya cumplieron esa fecha.",
     "Cualitativa dicotómica (nominal)", "-", "1 = antes de Alerta alta; 0 = después", "M4"),
    ("categoria semáforo", "dias; plazo_dias",
     "Meses vencidos = (dias - plazo_dias) / 30, clasificados como la Matriz de Seguimiento.",
     "Cualitativa ordinal", "meses de 30 días",
     "0 no vencido (<= 0); 1 baja (<= 6); 2 media (<= 10); 3 media alta (<= 15); 4 alta (<= 25); 5 extemporaneidad (> 25)",
     "M0, M3, M4, M5"),
    ("valor_smmlv", "VALOR PROYECTO; FECHA INICIO (Hermes)",
     "VALOR PROYECTO / salario mínimo del año de FECHA INICIO; vacío si el valor es 0 o 1 peso.",
     "Cuantitativa continua (razón)", "SMMLV", "> 0", "M1, M2, M5"),
    ("valor_g", "valor_smmlv", "Cuartiles del valor en SMMLV (en M5, los cuartiles del entrenamiento).",
     "Cualitativa ordinal", "-", "Q1 (menor valor); Q2; Q3; Q4 (mayor valor); Sin dato", "M3, M4, M5"),
    ("duracion_meses", "FECHA INICIO; FECHA FIN EJECUCION", "(FECHA FIN EJECUCION - FECHA INICIO) / 30.",
     "Cuantitativa continua (razón)", "meses de 30 días", ">= 0", "descriptivo"),
    ("duracion_g", "duracion_meses", "Cortes en 3, 6 y 12 meses.", "Cualitativa ordinal", "-",
     "Hasta 3 meses; 3 a 6 meses; 6 a 12 meses; Más de 12 meses; Sin dato", "M3, M4, M5"),
    ("modalidad_g", "MODALIDAD", "Educación Continua y Permanente; Servicios Académicos; resto agrupado.",
     "Cualitativa nominal", "-", "Educación continua; Servicios académicos; Otras modalidades", "M3, M4, M5"),
    ("servicio", "SUBMODALIDAD; MODALIDAD", "Agrupación por palabras clave de la submodalidad (p. ej., «diplomado», «curso», «consultoría»).",
     "Cualitativa nominal", "-",
     "Consultorías y asesorías; Interventorías; Laboratorio y otros servicios; Diplomados; Cursos; Eventos académicos; "
     "Extensión solidaria; Otros", "M1, M2, M5"),
    ("tipo_entidad", "ORDEN ENTIDAD; TIPOLOGIA ECP", "Primer orden no vacío; 'Abierto al público' si no hay entidad y es abierto.",
     "Cualitativa nominal", "-", "Nacional; Departamental; Municipal; Privada; Internacional; Abierto al público; Sin dato", "M1, M5"),
    ("acuerdo_g", "TIPO ACUERDO VOLUNTADES", "Seis tipos más frecuentes; el resto en 'Otro'.", "Cualitativa nominal", "-",
     "Contrato interadministrativo; Contrato de prestación de servicios; Convenio interadministrativo; Carta de aceptación; Orden de servicio; Otro; Sin dato", "M5"),
    ("fuente_g", "FUENTE FINANCIACION", "Externa, Inscripciones y venta de servicios, Mixta (varias), Interna.",
     "Cualitativa nominal", "-", "Externa; Inscripciones y venta de servicios; Mixta; Interna; Sin dato", "M5"),
    ("origen_g", "ORIGEN DE LA PROPUESTA", "Orígenes con 100 o más proyectos; el resto en 'Otros orígenes'.", "Cualitativa nominal", "-",
     "Invitación directa; Iniciativa propia; Iniciativa de la UAB o Facultad; Invitación directa entre dependencias de la Universidad Nacional; Otros orígenes", "M3, M5"),
    ("sin_entidad", "ENTIDAD CONTRATANTE", "1 si no hay documento de entidad reconocible.",
     "Cualitativa dicotómica", "-", "1 = sin entidad; 0 = con entidad", "M5"),
    ("unidad", "SEDE (nacional) o FACULTAD (una sede)", "Grupos con menos de 100 (o 30) proyectos se agrupan en 'Otras'.",
     "Cualitativa nominal", "-", "Bogotá; Medellín; Manizales; Palmira; Otras sedes (Amazonía, Caribe, La Paz, Orinoquía, Tumaco)", "M3, M5"),
    ("anio_fin / anio_g", "FECHA FIN EJECUCION", "Año de fin (centrado en 2022 en M3; categoría en M4).",
     "Cuantitativa discreta / cualitativa ordinal", "año", "2018 a 2026", "M3, M4"),
    ("dir_hist_tasa", "historial del director en Hermes",
     "(proyectos previos a tiempo + 2 p0) / (proyectos previos con resultado conocido + 2): tasa suavizada.",
     "Cuantitativa continua", "proporción", "0 a 1", "M5 (candidata)"),
    ("director", "DOCUMENTO DIRECTOR", "Código asignado por número de proyectos (D0001 = el de más proyectos); el código no permite identificar a la persona y la correspondencia con los nombres es confidencial.",
     "Cualitativa nominal (identificador)", "-", "Códigos de cuatro dígitos precedidos de D", "M1, M2, M4"),
    ("entidad", "ENTIDAD CONTRATANTE (+ RUP, correcciones)", "Nombre por NIT sin dígito de verificación.",
     "Cualitativa nominal (identificador)", "-", "Nombre de la entidad (NIT)", "M1, M2, M4"),
    ("segmento UNSPSC", "SEGMENTO (RUP)", "Segmento con más clases UNSPSC en el contrato; ocho más frecuentes, resto agrupado.",
     "Cualitativa nominal", "-", "Segmentos del catálogo UNSPSC", "M1"),
    ("valor ejecutado mensual", "VALOR PROYECTO; FECHA INICIO; FECHA FIN EJECUCION (Hermes); IPC del DANE",
     "Valor del proyecto / días de ejecución x días del proyecto en el mes, sumado sobre los proyectos activos; "
     "multiplicado por IPC(último mes) / IPC(mes).",
     "Cuantitativa continua (razón)", "millones de pesos constantes del último mes", ">= 0", "M6"),
    ("ipc", "IPC total nacional, DANE (Índices - Serie de empalme, base dic. 2018 = 100)",
     "Leído del archivo anex-IPC-Indices-<mes><año>.xlsx.", "Cuantitativa continua (índice)", "índice", "> 0", "M6"),
]


def tabla_diccionario() -> pd.DataFrame:
    return pd.DataFrame(DICCIONARIO, columns=["variable", "columnas_de_origen", "calculo", "tipo_y_escala",
                                              "unidad", "categorias_o_rango", "usada_en"])


def resumen_numerico(x: pd.Series, nombre: str, unidad: str) -> dict:
    """Medidas de tendencia central, dispersión, forma y atípicos (regla de Tukey) de una variable."""
    v = pd.to_numeric(x, errors="coerce")
    ok = v.dropna()
    q1, q2, q3 = ok.quantile([0.25, 0.5, 0.75])
    ric = q3 - q1
    atip = ((ok < q1 - 1.5 * ric) | (ok > q3 + 1.5 * ric)).sum()
    return {"variable": nombre, "unidad": unidad, "n": int(ok.size), "faltantes": int(v.isna().sum()),
            "%_faltantes": round(v.isna().mean() * 100, 1), "media": ok.mean(), "desv_estandar": ok.std(),
            "minimo": ok.min(), "Q1": q1, "mediana": q2, "Q3": q3, "maximo": ok.max(),
            "coef_variacion_%": ok.std() / ok.mean() * 100 if ok.mean() else np.nan,
            "asimetria": stats.skew(ok), "curtosis_exceso": stats.kurtosis(ok),
            "atipicos_tukey": int(atip), "%_atipicos": round(atip / max(ok.size, 1) * 100, 1)}


def describir(b: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """b: población de análisis con las variables derivadas (m5_alerta.paso_datos)."""
    from lifelines import KaplanMeierFitter
    b = b.copy()
    from .m1_capacidades import SMMLV
    b["valor_smmlv"] = b["valor_proyecto"].where(b["valor_proyecto"] > 1) / b["fecha_inicio"].dt.year.map(SMMLV)
    b["duracion_meses"] = (b["fecha_fin_ejecucion"] - b["fecha_inicio"]).dt.days / 30
    b["duracion_meses"] = b["duracion_meses"].where(b["duracion_meses"] >= 0)   # fin antes del inicio: error
    b["log10_valor_smmlv"] = np.log10(b["valor_smmlv"])
    liq = b[b["evento"] == 1]
    num = pd.DataFrame([
        resumen_numerico(b["valor_smmlv"], "Valor del proyecto", "SMMLV"),
        resumen_numerico(b["log10_valor_smmlv"], "log10 del valor", "log10(SMMLV)"),
        resumen_numerico(b["duracion_meses"], "Duración de la ejecución", "meses"),
        resumen_numerico(b["plazo_dias"], "Plazo normativo", "días"),
        resumen_numerico(liq["dias"], "Días hasta liquidar (solo liquidados; sesgado a la baja)", "días"),
    ])
    km = KaplanMeierFitter().fit(b["dias"], b["evento"])
    q = {p: km.percentile(p) for p in (0.75, 0.5, 0.25)}   # percentile(p) = tiempo en que S(t) = p
    km_fila = {"variable": "Días hasta liquidar (Kaplan-Meier, con censurados)", "unidad": "días",
               "n": len(b), "faltantes": 0, "%_faltantes": 0.0, "Q1": q[0.75], "mediana": q[0.5], "Q3": q[0.25]}
    num = pd.concat([num, pd.DataFrame([km_fila])], ignore_index=True)
    num = num.round({c: 2 for c in num.columns if num[c].dtype.kind == "f"})

    cats = {"Sede": "sede", "Modalidad": "modalidad_g", "Tipo de servicio": "servicio", "Tipo de entidad": "tipo_entidad",
            "Tipo de acuerdo": "acuerdo_g", "Fuente de financiación": "fuente_g", "Origen de la propuesta": "origen_g",
            "Valor (cuartiles)": "valor_g", "Duración": "duracion_g", "Plazo normativo": "plazo_g",
            "Año de fin de la ejecución": "anio_g", "Liquidado al corte": "evento_txt"}
    b["plazo_g"] = np.where(b["plazo_dias"] <= 90, "60 días (sin entidad)", "6 meses (con entidad)")
    b["anio_g"] = b["fecha_fin_ejecucion"].dt.year.astype(int).astype(str)
    b["evento_txt"] = np.where(b["evento"] == 1, "Sí", "No (censurado)")
    filas = []
    for nombre, col in cats.items():
        f = b[col].fillna("Sin dato").value_counts()
        for cat, n in f.items():
            filas.append({"variable": nombre, "categoria": cat, "proyectos": int(n), "%": round(n / len(b) * 100, 1)})
    cat = pd.DataFrame(filas)

    # Faltantes en las columnas originales que alimentan los análisis
    origen = {"FECHA INICIO": "fecha_inicio", "FECHA FIN EJECUCION": "fecha_fin_ejecucion",
              "FECHA LIQUIDACION QUIPU": "fecha_liquidacion_quipu", "FECHA FIN PROCESO LIQUIDACION (liquidados)": None,
              "VALOR PROYECTO (0 o 1 peso = faltante)": None, "MODALIDAD": "modalidad", "SUBMODALIDAD": "submodalidad",
              "ENTIDAD CONTRATANTE (documento)": "entidad_documento", "ORDEN ENTIDAD": "orden_entidad",
              "TIPO ACUERDO VOLUNTADES": "tipo_acuerdo", "FUENTE FINANCIACION": "fuente_financiacion",
              "ORIGEN DE LA PROPUESTA": "origen_propuesta", "DOCUMENTO DIRECTOR": "documento_director",
              "FACULTAD (vacía, completada con la UAB)": "facultad_vacia"}
    falt = []
    for nombre, col in origen.items():
        base = len(b)
        if nombre.startswith("FECHA FIN PROCESO"):          # solo tiene sentido en los liquidados
            liquidado = b["subestado"] == "Liquidado"
            m, base = int((liquidado & b["fecha_liquidacion"].isna()).sum()), int(liquidado.sum())
        elif nombre.startswith("VALOR"):                    # 0 o 1 peso son marcadores, no valores
            m = int((~(b["valor_proyecto"] > 1).fillna(False)).sum())
        elif col == "facultad_vacia":
            m = int(b[col].fillna(False).astype(bool).sum())
        else:
            m = int(b[col].isna().sum())
        falt.append({"columna_original": nombre, "registros": base, "faltantes": m,
                     "%_faltantes": round(m / max(base, 1) * 100, 1)})
    faltantes = pd.DataFrame(falt)

    # Relación entre las variables cuantitativas (Spearman: no exige normalidad y es robusta a atípicos)
    rel = []
    for a, c in (("valor_smmlv", "duracion_meses"), ("valor_smmlv", "dias"), ("duracion_meses", "dias")):
        sub = liq[[a, c]].dropna() if "dias" in (a, c) else b[[a, c]].dropna()
        r, p = stats.spearmanr(sub[a], sub[c])
        rel.append({"variables": f"{a} vs {c}" + (" (solo liquidados)" if "dias" in (a, c) else ""),
                    "n": len(sub), "rho_spearman": round(r, 3), "p_valor": p})
    return {"numericas": num, "categoricas": cat, "faltantes": faltantes, "correlaciones": pd.DataFrame(rel), "_b": b}


def figuras(desc: dict, carpeta: Path) -> list[Path]:
    """Histograma del valor (escala log), histograma de la duración y curva de Kaplan-Meier del tiempo
    hasta liquidar frente al histograma de los liquidados (muestra el sesgo de ignorar la censura)."""
    from lifelines import KaplanMeierFitter
    b = desc["_b"]
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})   # 300 ppp: calidad de impresión
    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    v = b["log10_valor_smmlv"].dropna()
    axs[0].hist(v, bins=40, color="#1f4e79", alpha=0.85)
    axs[0].set_xlabel("Valor del proyecto (log10 de SMMLV; 1 = 10 SMMLV, 2 = 100)")
    axs[0].set_ylabel("Proyectos")
    axs[0].set_title(f"Valor: muy asimétrico (asimetría en SMMLV = {stats.skew(10 ** v):.1f})", fontsize=9)
    dmes = b["duracion_meses"].dropna()
    axs[1].hist(dmes.clip(upper=36), bins=36, color="#c55a11", alpha=0.85)
    axs[1].set_xlabel("Duración de la ejecución (meses; > 36 se acumulan al final)")
    axs[1].set_title(f"Duración: mediana {dmes.median():.1f} meses", fontsize=9)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    rutas.append(carpeta / "1_valor_y_duracion.png"); fig.savefig(rutas[-1]); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    liq = b.loc[b["evento"] == 1, "dias"] / 30
    ax.hist(liq.clip(upper=60), bins=60, density=True, color="#9e9e9e", alpha=0.7,
            label=f"Liquidados ({len(liq)}): mediana {liq.median():.1f} meses")
    ax2 = ax.twinx()
    km = KaplanMeierFitter().fit(b["dias"] / 30, b["evento"])
    ax2.step(km.survival_function_.index, 1 - km.survival_function_.iloc[:, 0], where="post", color="#1f4e79",
             label=f"Kaplan-Meier con censurados: mediana {km.median_survival_time_:.1f} meses")
    ax2.set_ylim(0, 1); ax2.set_ylabel("Proporción liquidada (Kaplan-Meier)")
    ax.set_xlim(0, 60); ax.set_xlabel("Meses desde el fin de la ejecución"); ax.set_ylabel("Densidad (liquidados)")
    ax.set_title("Tiempo hasta liquidar: ignorar a los no liquidados lo subestima", fontsize=9)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    rutas.append(carpeta / "2_tiempo_hasta_liquidar.png"); fig.savefig(rutas[-1]); plt.close(fig)
    return rutas


def lectura_descriptivo(desc: dict) -> str:
    n = desc["numericas"].set_index("variable")
    b = desc["_b"]
    v, dur, liq, km = (n.loc["Valor del proyecto"], n.loc["Duración de la ejecución"],
                       n.loc["Días hasta liquidar (solo liquidados; sesgado a la baja)"],
                       n.loc["Días hasta liquidar (Kaplan-Meier, con censurados)"])
    c = desc["categoricas"]
    mod = "; ".join(f"{r.categoria} {r._4:.0f} %" for r in c[c["variable"] == "Modalidad"].itertuples())
    pl = "; ".join(f"{r.categoria} {r._4:.0f} %" for r in c[c["variable"] == "Plazo normativo"].itertuples())
    f = desc["faltantes"].sort_values("%_faltantes", ascending=False).head(4)
    r = desc["correlaciones"]
    return f"""
7. ANÁLISIS DESCRIPTIVO DE LA POBLACIÓN DE ANÁLISIS (hojas diccionario_variables y descriptivo; figuras 1 y 2)
- Población: {len(b)} proyectos establecidos que terminaron ejecución desde 2018 (la misma de M3, M4 y M5).
  La hoja diccionario_variables explica cada variable de análisis: columnas de origen, cálculo,
  tipo y escala de medición, unidad y categorías.
- Valor: mediana {v['mediana']:.0f} SMMLV (RIC {v['Q1']:.0f} a {v['Q3']:.0f}); media {v['media']:.0f}, muy por encima de la mediana
  (asimetría {v['asimetria']:.1f}): pocos proyectos muy grandes. {v['%_atipicos']:.0f} % son atípicos por la regla de Tukey; no son
  errores, sino la cola natural de una variable monetaria. Por eso se usa la mediana, la escala
  logarítmica o los cuartiles (valor_g), y no la media. Faltante (0 o 1 peso): {v['%_faltantes']:.0f} %.
- Duración: mediana {dur['mediana']:.1f} meses (RIC {dur['Q1']:.1f} a {dur['Q3']:.1f}); asimetría {dur['asimetria']:.1f}.
- Modalidad: {mod}. Plazo normativo: {pl}.
- Tiempo hasta liquidar: entre los liquidados la mediana es {liq['mediana']:.0f} días; con Kaplan-Meier, que usa
  también a los {int((b['evento'] == 0).sum())} no liquidados, es {km['mediana']:.0f} días. La diferencia muestra por qué se usa
  análisis de supervivencia (figura 2).
- Correlación de Spearman (no exige normalidad): """ + "; ".join(
        f"{x.variables}: rho = {x.rho_spearman:.2f}" for x in r.itertuples()) + """.
- Columnas con más faltantes: """ + "; ".join(f"{x.columna_original} {x._4:.0f} %" for x in f.itertuples()) + """.
  Las categóricas con faltantes se conservan como categoría "Sin dato" para no perder proyectos;
  esa categoría no se interpreta.
"""


# ================================================================================================
# M0_CALIDAD
# ================================================================================================
"""M0. Integración y calidad: cobertura del cruce, concordancia de estados entre Hermes y Quipu,
tasas de discrepancia con intervalos de confianza y diseño de una muestra de auditoría."""


import numpy as np
import pandas as pd

from .estadistica import asignacion_neyman, chi_cuadrado, kappa_cohen, tabla_proporciones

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


def semaforo_corte(d: DatosIntegrados) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Semáforo de la Matriz de Seguimiento al corte, para proyectos activos en Hermes
    (formulación vigente o establecidos sin liquidar), por sede: ALERTA FIN EJECUCIÓN y ALERTA
    LIQUIDACIÓN QUIPU (meses vencidos = días / 30 desde FECHA FIN EJECUCION y desde FECHA
    LIQUIDACION QUIPU)."""
    from .base import CATEGORIAS, NA, semaforo_actual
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
    from .base import sugerir_nombre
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
6. SEMÁFORO DE LIQUIDACIÓN AL CORTE (hoja semaforo_corte)
- Mismas categorías de la Matriz de Seguimiento a Proyectos de Extensión (instrumento propio): meses vencidos = días / 30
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
    "semaforo_corte": ("Semáforo de la Matriz de Seguimiento al corte, proyectos activos en Hermes, por sede: "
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
    sem = semaforo_corte(d)
    tablas["semaforo_corte"] = sem
    tablas["problemas_registro"] = problemas_registro(d, p)
    sin_nombre = entidades_sin_nombre(d)
    if len(sin_nombre):
        tablas["entidades_sin_nombre"] = sin_nombre
    if aud:
        pl = plan[["sede", "N_proyectos", "p_observada", "n_muestra"]].copy()
        pl["p_observada"] = pl["p_observada"].round(3)
        tablas["muestra_auditoria"] = (pl, aud["muestra_auditoria"])
    texto_desc = ""
    tablas["diccionario_variables"] = tabla_diccionario()
    try:
        from .m5_alerta import paso_datos
        base, _ = paso_datos(d)
        desc = describir(base)
        tablas["descriptivo"] = (desc["numericas"], desc["categoricas"], desc["faltantes"], desc["correlaciones"])
        if carpeta is not None:
            figuras(desc, carpeta)
        texto_desc = lectura_descriptivo(desc)
    except Exception as e:  # p. ej., una sede sin proyectos terminados
        texto_desc = f"\n7. ANÁLISIS DESCRIPTIVO\n- No se pudo calcular con este alcance ({e}).\n"
    notas = list(d.notas)
    if not hay_cruce:
        notas.append("No hay proyectos cruzados entre Hermes y Quipu con este filtro: se omiten la "
                     "concordancia, las discrepancias y la muestra de auditoría.")
    texto = _lectura(d, ind, conc, disc) + _lectura_semaforo(sem) + texto_desc + "\nNOTAS\n" + "\n".join("- " + n for n in notas) + "\n"
    return tablas, texto
