"""Lectura y tipado de los reportes de Quipu, Hermes (proyectos), RUP y Consolidado de alertas.

Cada lector devuelve un DataFrame con nombres de columna en snake_case y tipos correctos.
Los encabezados se reconocen sin importar tildes, mayúsculas o espacios sobrantes.
"""

from __future__ import annotations

import html

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .sedes import sede_canonica
from .texto import (a_numero, fecha, fecha_oracle, limpiar_nulos, normalizar,
                    solo_digitos)

# ----------------------------------------------------------------------------
# Diccionarios de columnas (encabezado normalizado -> nombre interno)
# ----------------------------------------------------------------------------

COLUMNAS_QUIPU = {
    "EMPRESA": "empresa", "NOMBRE EMPRESA": "nombre_empresa", "SEDE": "sede_quipu",
    "CODIGO PROY": "codigo_quipu", "NOMBRE PROY": "nombre_proyecto",
    "FEC CREA": "fecha_creacion", "TP EMP INT EXT": "tipo_fuente",
    "VALOR EMP APO INT EXT": "aporte_fuente", "CONTRATOASOC": "contrato_asociado",
    "NIT FTE FIANCIC": "nit_fuente", "NOMBRE FTE FINANCL": "nombre_fuente",
    "AREA RESP": "codigo_area", "NOMBRE AREA": "nombre_area",
    "NIT DIRECT": "doc_director", "NOMBREDIRECT": "nombre_director",
    "DOC APROB": "doc_aprobacion", "NRO APROB": "nro_aprobacion",
    "FECHA APROB": "fecha_aprobacion", "FECHA INICIO": "fecha_inicio",
    "FECHA FIN": "fecha_fin", "DIAS": "dias", "VALOR PROY": "valor_proyecto",
    "ESTADO PY": "estado", "OBJETO GRAL PROY": "objeto", "RESULTADO PROY": "resultado",
}

COLUMNAS_HERMES = {
    "REPORTE PROYECTO": "reporte", "FECHA CORTE": "fecha_corte", "PRIORIDAD": "prioridad",
    "BANDERA": "bandera", "PORCENTAJE CUMPLIMIENTO": "pct_cumplimiento",
    "CODIGO HERMES": "codigo_hermes", "CODIGO QUIPU": "codigo_quipu",
    "CODIGO EMPRESA": "empresa", "SEDE": "sede_hermes", "FACULTAD": "facultad",
    "UAB RESPONSABLE": "uab", "ESTADO HERMES": "estado_hermes", "MODALIDAD": "modalidad",
    "SUBMODALIDAD": "submodalidad", "NOMBRE PROYECTO": "nombre_proyecto",
    "ORIGEN DE LA PROPUESTA": "origen_propuesta", "TIENE ACUERDO INTERFIC": "tiene_interfic",
    "ID ACUERDO INTERFIC": "id_interfic", "NOMBRE ACUERDO INTERFIC": "nombre_interfic",
    "TIPOLOGIA ECP": "tipologia_ecp", "ORDEN ENTIDAD": "orden_entidad",
    "ENTIDAD CONTRATANTE": "entidad_contratante",
    "TIPO ACUERDO VOLUNTADES": "tipo_acuerdo", "NUMERO ACUERDO VOLUNTADES": "numero_acuerdo",
    "VALOR PROYECTO": "valor_proyecto", "DIRECTOR PROYECTO": "nombre_director",
    "DOCUMENTO DIRECTOR": "documento_director", "SUPERVISOR PROYECTO": "nombre_supervisor",
    "DOCUMENTO SUPERVISOR": "documento_supervisor", "FECHA INICIO": "fecha_inicio",
    "FECHA FIN EJECUCION": "fecha_fin_ejecucion",
    "FECHA LIQUIDACION QUIPU": "fecha_liquidacion_quipu",
    "ANO FIN PROYECTO": "anio_fin", "FUENTE FINANCIACION": "fuente_financiacion",
    "INGRESOS INTERNOS": "ingresos_internos", "INGRESOS EXTERNOS": "ingresos_externos",
    "TOTAL INGRESOS": "total_ingresos", "COSTOS DIRECTOS": "costos_directos",
    "TRANSFERENCIAS MENORES": "transferencias_menores",
    "TRANSFERENCIAS PLANEADAS": "transferencias_planeadas",
    "TRANSFERENCIAS EJECUTADAS": "transferencias_ejecutadas",
    "DISTRIBUYE COSTOS INDIRECTOS": "distribuye_costos_indirectos",
    "NUMERO RESOLUCION LIQUIDACION": "numero_resolucion_liquidacion",
    "FECHA RESOLUCION LIQUIDACION": "fecha_resolucion_liquidacion",
    "NUMERO ESTUDIANTES VINCULADOS": "n_estudiantes", "NUMERO DOCENTES VINCULADOS": "n_docentes",
    "FECHA CREACION PROYECTO": "fecha_creacion",
    "FECHA FIN PROCESO LIQUIDACION": "fecha_liquidacion",
}

COLUMNAS_RUP = {
    "ID CONTRATO": "id_contrato", "ID PROYECTO": "codigo_hermes", "CODIGO QUIPU": "codigo_quipu",
    "SEDE": "sede_rup", "FACULTAD": "facultad", "UAB": "uab", "CONTRATO NO": "numero_contrato",
    "CONTRAPARTIDA EN ESPECIE": "contrapartida_especie", "NIT CONTRATANTE": "nit_contratante",
    "NOMBRE ENTIDAD CONTRATANTE": "entidad_contratante", "OBJETO DEL CONTRATO": "objeto",
    "FECHA DE INICIO CONTRATO": "fecha_inicio", "FECHA DE FIN DE CONTRATO": "fecha_fin",
    "FECHA DE SUSCRIPCION DEL CONTRATO": "fecha_suscripcion",
    "DURACION DEL CONTRATO": "duracion_meses", "ANO DE SUSCRIPCION": "anio_suscripcion",
    "VR CONTRATO EJECUTADO EN PESOS": "valor_pesos",
    "VR CONTRATO EJECUTADO EN SALARIOS MINIMOS": "valor_smlv",
    "VR SMLV": "smlv", "ANO DEL SMLV": "anio_smlv", "ESTADO DEL CONTRATO": "estado_contrato",
    "CLASIFICACION UNSPCS": "unspsc", "SEGMENTO": "segmento", "FAMILIA": "familia",
    "CLASE": "clase", "ESTADO DEL CODIGO UNSPCS": "estado_unspsc",
    "TIPO DOCUMENTO SOPORTE": "tipo_soporte", "ENLACE DOCUMENTO SOPORTE": "enlace_soporte",
    "ESTADO ACTUAL RUP": "estado_rup", "MEDIO DE ACREDITACION DE EXPERIENCIA": "medio_acreditacion",
    "NUMERO DE CONSECUTIVO RUP": "consecutivo_rup", "FECHA DE ACTUALIZACION RUP": "fecha_actualizacion_rup",
    "OBSERVACIONES": "observaciones",
}

COLUMNAS_ALERTAS = {
    "CODIGO HERMES": "codigo_hermes", "OBSERVACION": "observacion_tipo", "SEDE": "sede_hermes",
    "FACULTAD": "facultad", "UAB RESPONSABLE": "uab", "NOMBRE PROYECTO": "nombre_proyecto",
    "CODIGO QUIPU": "codigo_quipu", "ID PRODUCTO": "id_producto", "PRODUCTO": "producto",
    "ID RIESGO": "id_riesgo", "RIESGO": "riesgo", "ALERTA OBSERVADA": "tipo_alerta",
    "OBSERVACION 1": "observacion", "USUARIO QUE REALIZO LA OBSERVACION": "usuario",
    "FECHA DE OBSERVACION": "fecha_evento", "ESTADO AL MOMENTO DE LA OBSERVACION": "estado_alerta",
}


def _renombrar(df: pd.DataFrame, mapa: dict[str, str], fuente: str) -> pd.DataFrame:
    nuevos, faltan = {}, []
    for col in df.columns:
        clave = normalizar(col)
        if isinstance(clave, str) and clave in mapa:
            nuevos[col] = mapa[clave]
    df = df.rename(columns=nuevos)
    faltan = [v for v in mapa.values() if v not in df.columns]
    if faltan:
        print(f"  [aviso] {fuente}: columnas no encontradas -> {faltan}")
    return df


def _codigo_entero(serie: pd.Series) -> pd.Series:
    """Códigos numéricos (Quipu, Hermes, empresa) como entero con nulos."""
    return pd.to_numeric(serie.astype("string").str.replace(r"\.0$", "", regex=True)
                         .str.strip(), errors="coerce").astype("Int64")


# ----------------------------------------------------------------------------
# Quipu
# ----------------------------------------------------------------------------

def _decodificar(datos: bytes) -> tuple[str, str]:
    try:
        return datos.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return datos.decode("cp1252", errors="replace"), "cp1252"


def leer_quipu_archivo(ruta: Path) -> pd.DataFrame:
    """Un TXT de Quipu. Soporta el formato con encabezado repetido en cada línea
    (25 nombres + 25 valores) y el formato clásico (encabezado solo en la primera línea).
    Separador '{' o tabulador, detectado automáticamente."""
    texto, codificacion = _decodificar(Path(ruta).read_bytes())
    lineas = [l for l in texto.replace("\r\n", "\n").replace("\r", "\n").split("\n") if l.strip()]
    if not lineas:
        return pd.DataFrame()
    sep = "{" if lineas[0].count("{") >= lineas[0].count("\t") else "\t"
    primera = lineas[0].split(sep)
    if primera and primera[-1] == "":
        primera = primera[:-1]
    claves = [normalizar(c) for c in primera]
    # ¿Cuántos nombres de campo trae al inicio? (25 en el formato actual)
    n_enc = 0
    while n_enc < len(claves) and claves[n_enc] in COLUMNAS_QUIPU:
        n_enc += 1
    encabezado = primera[:n_enc]
    repetido = len(primera) >= 2 * n_enc and n_enc > 0
    filas, rechazadas = [], 0
    for i, linea in enumerate(lineas):
        partes = linea.split(sep)
        if partes and partes[-1] == "":
            partes = partes[:-1]
        if repetido:
            valores = partes[n_enc:2 * n_enc]
        else:
            if i == 0:
                continue
            valores = partes[:n_enc]
        if len(valores) != n_enc:
            rechazadas += 1
            continue
        filas.append(valores)
    df = pd.DataFrame(filas, columns=encabezado)
    df = _renombrar(df, COLUMNAS_QUIPU, f"Quipu {Path(ruta).name}")
    m = re.search(r"QUIPU_([A-Za-z]+)", Path(ruta).stem, flags=re.I)
    df["sede"] = sede_canonica(m.group(1)) if m else np.nan
    df["archivo"] = Path(ruta).name
    df["linea"] = np.arange(1, len(df) + 1)
    df.attrs["codificacion"] = codificacion
    df.attrs["rechazadas"] = rechazadas
    return df


def tipar_quipu(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("string"):
            if c not in ("archivo", "sede"):
                df[c] = limpiar_nulos(df[c])
    df["empresa"] = _codigo_entero(df["empresa"])
    df["codigo_quipu"] = _codigo_entero(df["codigo_quipu"])
    for c in ("fecha_creacion", "fecha_aprobacion", "fecha_inicio", "fecha_fin"):
        df[c] = fecha_oracle(df[c])
    for c in ("aporte_fuente", "valor_proyecto", "dias"):
        df[c] = a_numero(df[c])
    df["doc_director"] = solo_digitos(df["doc_director"])
    df["nit_fuente"] = solo_digitos(df["nit_fuente"])
    df["tipo_fuente"] = df["tipo_fuente"].str.upper()
    df["estado"] = df["estado"].str.upper()
    df["prefijo_modalidad"] = df["codigo_quipu"].astype("string").str[:3]
    df["es_extension"] = df["prefijo_modalidad"].str.startswith("3").fillna(False).astype(bool)
    df["tiene_reemplazo"] = (df["nombre_proyecto"].str.contains("�", regex=False)
                             .fillna(False).astype(bool))
    df["codigo_hermes_en_nombre"] = _codigo_entero(
        df["nombre_proyecto"].str.extract(r"(?:\bH\s*:\s*|HERMES\s*)(\d{3,6})", flags=re.I)[0])
    return df


def leer_quipu(rutas: list[Path]) -> pd.DataFrame:
    """Todos los TXT de Quipu, una fila por proyecto y fuente de financiación."""
    partes = []
    for r in rutas:
        d = leer_quipu_archivo(r)
        print(f"  Quipu {r.name}: {len(d)} filas ({d.attrs.get('codificacion')}, "
              f"{d.attrs.get('rechazadas', 0)} rechazadas)")
        partes.append(d)
    if not partes:
        raise FileNotFoundError("No se encontraron archivos de Quipu en la carpeta de datos.")
    return tipar_quipu(pd.concat(partes, ignore_index=True))


# ----------------------------------------------------------------------------
# Hermes proyectos
# ----------------------------------------------------------------------------

_MAPA_MODALIDAD = {
    "301": "INACTIVO-Servicios Académicos", "302": "INACTIVO-Servicios de Educación",
    "303": "INACTIVO-Educación Continua", "304": "INACTIVO-Servicio Docente Asistencial",
    "305": "INACTIVO-Extensión Solidaria", "306": "INACTIVO-Prácticas y Pasantías",
    "307": "INACTIVO-Otros", "308": "Proyectos de Innovación y Gestión Tecnológica",
    "309": "Servicios Académicos", "310": "Servicios de Educación",
    "311": "Educación Continua y Permanente", "312": "Servicio Docente Asistencial",
    "313": "Proyectos de Creación Artística", "314": "Extensión Solidaria",
    "315": "Prácticas y Pasantías", "316": "Proyectos de Cooperación Internacional",
    "317": "Fondo Nacional de Extensión Solidaria", "318": "Fondo de Riesgos",
}


def _partir_estado(estado: pd.Series) -> pd.DataFrame:
    """'3. Liquidación - Liquidado' -> fase 3, 'Liquidación', subestado 'Liquidado'.
    Sin subestado -> 'En curso'."""
    s = estado.astype("string").str.replace("\xa0", " ", regex=False).str.strip()
    partes = s.str.extract(r"^(\d)\.\s*([^-]+?)\s*(?:-\s*(.*))?$")
    sub = partes[2].astype("string").str.strip()
    sub = sub.mask(sub.isna() | (sub == ""), "En curso")
    return pd.DataFrame({
        "estado_hermes": s,
        "fase_num": pd.to_numeric(partes[0], errors="coerce").astype("Int64"),
        "fase": partes[1].astype("string").str.strip(),
        "subestado": sub,
    })


def etapa_ciclo_vida(fase_num: pd.Series, subestado: pd.Series) -> pd.Series:
    """Etapa del proyecto en su ciclo de vida. Solo cuatro estados siguen dentro del ciclo:
    - 'En formulación': 1. Formulación & Legalización (sin subestado). Aún no empieza ejecución
      y puede no concretarse.
    - 'Establecido': 2. Ejecución, 3. Liquidación y 3. Liquidación - Liquidado (sin subestado,
      salvo Liquidado). Son los proyectos reales; los análisis se hacen sobre ellos.
    - 'No vigente': cualquier otro subestado (estudio de mercado finalizado, desistida, no aceptada,
      no avalada, no autorizado, no aprobado, firmado sin aprobación, derogado, para liquidar).
      Salió del ciclo de vida y no pasará al siguiente estado."""
    e = pd.Series("No vigente", index=fase_num.index, dtype="object")
    en_curso = subestado == "En curso"   # 'En curso' = estado sin subestado
    e[(fase_num == 1) & en_curso] = "En formulación"
    e[(fase_num.isin([2, 3]) & en_curso) | ((fase_num == 3) & (subestado == "Liquidado"))] = "Establecido"
    e[fase_num.isna()] = pd.NA
    return e


def digito_verificacion(nit9: str) -> int:
    """Dígito de verificación de un NIT colombiano (algoritmo de la DIAN, módulo 11)."""
    pesos = [3, 7, 13, 17, 19, 23, 29, 37, 41, 43, 47, 53, 59, 67, 71]
    r = sum(int(c) * pesos[i] for i, c in enumerate(reversed(nit9))) % 11
    return r if r < 2 else 11 - r


def normalizar_nit(doc: pd.Series) -> pd.Series:
    """Quita el dígito de verificación cuando el NIT viene con él: 10 dígitos que empiezan por 8 o 9
    y cuyo último dígito es el de verificación de los 9 primeros ('8300279041' -> '830027904').
    Así la misma entidad no aparece dos veces."""
    def f(x):
        if isinstance(x, str) and len(x) == 10 and x[0] in "89" and x.isdigit() \
                and digito_verificacion(x[:9]) == int(x[9]):
            return x[:9]
        return x
    return doc.map(f).astype("string")


_ENTIDAD = re.compile(r"^\s*([A-Za-z][A-Za-z\.]{0,8})\s+(\S+)\s+-\s*(.*)$", re.S)
_ENTIDAD_PEGADA = re.compile(r"^\s*([A-Za-z\.]+)\s*([\d\-]+)\s*-\s*(.*)$", re.S)  # '890801167- NOMBRE'


def limpiar_documento(token: str) -> str | None:
    """Documento de la entidad tal como venga escrito: '891.480.035-9' -> '891480035' (el guion
    separa el dígito de verificación), '8600|29924-7' -> '860029924', 'CTM140822BS2' se conserva
    (identificación tributaria extranjera). '-1885' -> 'H1885': Hermes usa números negativos como
    código interno de entidades registradas sin NIT; se conservan con prefijo H para no confundirlos
    con un NIT. '0' o vacío -> None."""
    t = str(token).replace("\xad", "").strip()
    if re.fullmatch(r"-\d+", t):
        return "H" + t[1:].lstrip("0") if t[1:].strip("0") else None
    if re.fullmatch(r"[\d\.\|\s]+-\d", t):
        t = t.rsplit("-", 1)[0]
    t = re.sub(r"[^0-9A-Za-z]", "", t).upper()
    if t.isdigit():
        t = t.lstrip("0")
    return t or None


def _una_entidad(texto: str) -> tuple[str | None, str | None, str | None]:
    """'N.I.T. 891.480.035-9 - Universidad Tecnológica de Pereira' -> ('NIT', '891480035', nombre).
    Si hay varias entidades separadas por ';', se toma la primera con documento válido."""
    if not isinstance(texto, str) or not texto.strip():
        return None, None, None
    partes = [p for p in re.split(r";\s*(?=[A-Za-z]\.?\s?[A-Za-z]\.?)", texto) if p.strip()]
    primera = None
    for parte in partes:
        m = _ENTIDAD.match(parte) or _ENTIDAD_PEGADA.match(parte)
        if not m:
            primera = primera or (None, None, re.sub(r"\s+", " ", parte).strip())
            continue
        tipo = re.sub(r"[^A-Za-z]", "", m.group(1)).upper()
        doc = limpiar_documento(m.group(2))
        nombre = html.unescape(re.sub(r"\s+", " ", m.group(3)).strip()) or None
        if doc:
            return tipo, doc, nombre
        primera = primera or (tipo, None, nombre)
    return primera or (None, None, None)


_SUFIJO = re.compile(r"\b(S\.?\s?A\.?\s?S\.?|S\.?\s?A\.?|E\.?\s?S\.?\s?P\.?|LTDA\.?)(?=\W|$)", re.I)
_CONECTORES = {"de", "del", "la", "las", "los", "y", "&", "e"}


def sugerir_nombre(texto: str) -> str | None:
    """Sugerencia (para revisión humana, no se aplica sola) del nombre de una entidad a partir del
    nombre u objeto del proyecto: una razón social (palabras con mayúscula inicial antes de S.A.S,
    S.A., E.S.P. o Ltda.) o el nombre de una institución (Universidad, Institución, Municipio...)."""
    if not isinstance(texto, str):
        return None
    for seg in reversed(re.sub(r"\s+", " ", texto).split(" - ")):
        m = _SUFIJO.search(seg)
        if m:
            previas = seg[:m.start()].split()
            nombre = []
            for w in reversed(previas[-6:]):
                if w[:1].isupper() or w.lower() in _CONECTORES:
                    nombre.insert(0, w)
                else:
                    break
            while nombre and nombre[0].lower() in _CONECTORES:
                nombre.pop(0)
            if nombre:
                return " ".join(nombre + [m.group(1)])
    m = re.search(r"((?:Institución|Universidad|Corporación|Fundación|Municipio|Alcaldía|Gobernación|Departamento|"
                  r"Secretaría|Ministerio|Instituto|Hospital|Cámara)\b[^,.;:()\-]{3,70})", texto, re.I)
    return m.group(1).strip() if m else None


def leer_correcciones_entidades(rutas: list[Path]) -> pd.DataFrame:
    """Archivo opcional (CSV con columnas nit y nombre) con nombres de entidad confirmados por el
    usuario para NIT que no tienen nombre en ningún registro."""
    if not rutas:
        return pd.DataFrame(columns=["nit", "nombre"])
    c = pd.read_csv(rutas[0], dtype=str, sep=None, engine="python", encoding="utf-8-sig")
    c.columns = [normalizar(x).lower() for x in c.columns]
    c["nit"] = normalizar_nit(c["nit"].map(limpiar_documento))
    return c.dropna(subset=["nit", "nombre"])[["nit", "nombre"]].drop_duplicates("nit")


def nombres_entidad(hermes: pd.DataFrame, rup: pd.DataFrame | None = None,
                    correcciones: pd.DataFrame | None = None) -> pd.DataFrame:
    """Nombre de cada entidad (por NIT) y de dónde salió, en este orden de prioridad:
    1. el nombre más frecuente entre los registros Hermes con ese NIT;
    2. el nombre de la entidad en el contrato RUP del mismo proyecto (código Hermes);
    3. el archivo de correcciones del usuario;
    4. 'NIT <número>'.
    Devuelve un DataFrame indexado por NIT con columnas nombre y fuente."""
    e = hermes.dropna(subset=["entidad_documento"])
    todos = pd.Index(e["entidad_documento"].unique(), name="nit")
    out = pd.DataFrame(index=todos, columns=["nombre", "fuente"], dtype="object")
    h = e.dropna(subset=["entidad_nombre"]).groupby("entidad_documento")["entidad_nombre"].agg(lambda s: s.mode().iat[0])
    out.loc[h.index, ["nombre", "fuente"]] = np.c_[h.values, np.repeat("Hermes, mismo NIT", len(h))]
    falta = out["nombre"].isna()
    if rup is not None and falta.any():
        r = (e[e["entidad_documento"].isin(out.index[falta])][["entidad_documento", "codigo_hermes"]]
             .merge(rup[["codigo_hermes", "entidad_contratante"]].dropna(), on="codigo_hermes")
             .groupby("entidad_documento")["entidad_contratante"].agg(lambda s: s.mode().iat[0]))
        out.loc[r.index, ["nombre", "fuente"]] = np.c_[r.values, np.repeat("RUP, mismo proyecto", len(r))]
    falta = out["nombre"].isna()
    if correcciones is not None and len(correcciones) and falta.any():
        c = correcciones.set_index("nit")["nombre"]
        c = c[c.index.isin(out.index[falta])]
        out.loc[c.index, ["nombre", "fuente"]] = np.c_[c.values, np.repeat("Archivo de correcciones", len(c))]
    falta = out["nombre"].isna()
    out.loc[falta, "nombre"] = "NIT " + out.index[falta].astype(str)
    out.loc[falta, "fuente"] = "Sin nombre en ningún registro"
    return out


def _partir_entidad(entidad: pd.Series) -> pd.DataFrame:
    """Tipo de documento, documento (sin dígito de verificación) y nombre de la entidad contratante."""
    filas = [_una_entidad(x) for x in entidad.astype(object).where(entidad.notna(), None)]
    p = pd.DataFrame(filas, columns=["entidad_tipo_doc", "entidad_documento", "entidad_nombre"], index=entidad.index)
    p["entidad_documento"] = normalizar_nit(p["entidad_documento"])
    p["entidad_nombre"] = p["entidad_nombre"].astype("string")
    return p


def leer_hermes(rutas: list[Path]) -> pd.DataFrame:
    """Uno o varios reportes Hermes de proyectos (se concatenan y se quitan duplicados)."""
    if not rutas:
        raise FileNotFoundError("No se encontró el reporte Hermes de proyectos.")
    partes = []
    for r in rutas:
        d = pd.read_excel(r, dtype=object)
        d = _renombrar(d, COLUMNAS_HERMES, f"Hermes {r.name}")
        d["archivo"] = r.name
        print(f"  Hermes {r.name}: {len(d)} filas")
        partes.append(d)
    df = pd.concat(partes, ignore_index=True)
    df["codigo_hermes"] = _codigo_entero(df["codigo_hermes"])
    df = df.drop_duplicates(subset="codigo_hermes", keep="first")
    df["codigo_quipu"] = _codigo_entero(df["codigo_quipu"])
    df["empresa"] = _codigo_entero(df["empresa"])
    df["sede"] = df["sede_hermes"].map(sede_canonica)
    df["es_prueba"] = df["sede_hermes"].astype("string").str.contains("Prueba", case=False).fillna(False)
    df = pd.concat([df.drop(columns=["estado_hermes"]), _partir_estado(df["estado_hermes"])], axis=1)
    df["etapa"] = etapa_ciclo_vida(df["fase_num"], df["subestado"])
    df["establecido"] = df["etapa"].eq("Establecido")
    df = pd.concat([df, _partir_entidad(df["entidad_contratante"])], axis=1)
    for c in ("fecha_corte", "fecha_inicio", "fecha_fin_ejecucion", "fecha_liquidacion_quipu",
              "fecha_resolucion_liquidacion", "fecha_creacion", "fecha_liquidacion"):
        df[c] = fecha(df[c])
    for c in ("pct_cumplimiento", "valor_proyecto", "ingresos_internos", "ingresos_externos",
              "total_ingresos", "costos_directos", "transferencias_planeadas",
              "transferencias_ejecutadas", "n_estudiantes", "n_docentes", "anio_fin"):
        df[c] = a_numero(df[c])
    for c in ("facultad", "uab", "modalidad", "submodalidad", "origen_propuesta", "orden_entidad",
              "tipo_acuerdo", "tipologia_ecp", "nombre_director", "nombre_supervisor"):
        df[c] = limpiar_nulos(df[c])
    df["facultad_vacia"] = df["facultad"].isna()
    df["facultad"] = df["facultad"].fillna(df["uab"])  # misma regla que los notebooks
    df["nombre_director"] = df["nombre_director"].str.strip()
    df["documento_director"] = solo_digitos(df["documento_director"])
    df["documento_supervisor"] = solo_digitos(df["documento_supervisor"])
    largo = df["codigo_quipu"].astype("string").str.len()
    df["codigo_quipu_valido"] = (df["codigo_quipu"].notna() & (df["codigo_quipu"] != 0)
                                 & largo.between(10, 12)).fillna(False).astype(bool)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# RUP
# ----------------------------------------------------------------------------

def leer_rup(ruta: Path | None) -> pd.DataFrame | None:
    """Reporte RUP (una fila por contrato x UNSPSC x soporte). Quita filas 100 % duplicadas."""
    if ruta is None:
        return None
    df = pd.read_excel(ruta, dtype=object)
    df = _renombrar(df, COLUMNAS_RUP, f"RUP {Path(ruta).name}")
    n0 = len(df)
    df = df.drop_duplicates()
    print(f"  RUP {Path(ruta).name}: {n0} filas ({n0 - len(df)} duplicadas exactas)")
    df["id_contrato"] = _codigo_entero(df["id_contrato"])
    df["codigo_hermes"] = _codigo_entero(df["codigo_hermes"])
    df["codigo_quipu"] = _codigo_entero(df["codigo_quipu"])
    df["sede"] = df["sede_rup"].map(sede_canonica)
    for c in ("fecha_inicio", "fecha_fin", "fecha_suscripcion"):
        df[c] = fecha(df[c])
    for c in ("duracion_meses", "anio_suscripcion", "valor_pesos", "valor_smlv", "smlv", "anio_smlv"):
        df[c] = a_numero(df[c])
    df["nit_contratante"] = solo_digitos(df["nit_contratante"].astype("string").str.split("-").str[0])
    df["id_soporte"] = df["enlace_soporte"].astype("string").str.extract(r"i_id=(\d+)")[0]
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Consolidado de alertas
# ----------------------------------------------------------------------------

def leer_alertas(ruta: Path | None) -> pd.DataFrame | None:
    """Historial de eventos de alertas de Hermes (una fila por cambio de estado)."""
    if ruta is None:
        return None
    df = pd.read_excel(ruta, dtype=object)
    df = _renombrar(df, COLUMNAS_ALERTAS, f"Alertas {Path(ruta).name}")
    n0 = len(df)
    df = df.drop_duplicates()
    print(f"  Alertas {Path(ruta).name}: {n0} eventos ({n0 - len(df)} duplicados exactos)")
    df["codigo_hermes"] = _codigo_entero(df["codigo_hermes"])
    df["codigo_quipu"] = _codigo_entero(df["codigo_quipu"])
    df["sede"] = df["sede_hermes"].map(sede_canonica)
    df["tipo_alerta"] = df["tipo_alerta"].astype("string").str.strip()
    df["estado_alerta"] = df["estado_alerta"].astype("string").str.strip()
    df["fecha_evento"] = fecha(df["fecha_evento"])
    df["es_sistema"] = df["usuario"].astype("string").str.upper().eq("SISTEMA HERMES").fillna(False)
    df["inactiva"] = df["estado_alerta"].str.upper().eq("INACTIVA").fillna(False)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# IPC del DANE (índices, serie de empalme)
# ----------------------------------------------------------------------------

MESES_ES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
            "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}


def leer_ipc(rutas: list[Path]) -> pd.Series | None:
    """Índice de Precios al Consumidor total nacional (DANE, base diciembre 2018 = 100), mensual.
    El archivo trae una fila 'Mes' con los años como columnas y una fila por mes (Enero..Diciembre).
    Devuelve una serie con índice mensual (Period) o None si no hay archivo."""
    if not rutas:
        return None
    crudo = pd.read_excel(rutas[-1], header=None)
    # Fila de encabezado: la que dice "Mes" en la primera columna
    fila = crudo.index[crudo.iloc[:, 0].astype(str).str.strip().str.lower().eq("mes")][0]
    anios = pd.to_numeric(crudo.iloc[fila, 1:], errors="coerce")
    datos = []
    for _, r in crudo.iloc[fila + 1:].iterrows():
        mes = MESES_ES.get(str(r.iloc[0]).strip().lower())
        if mes is None:
            continue
        for anio, v in zip(anios, r.iloc[1:]):
            v = pd.to_numeric(v, errors="coerce")
            if pd.notna(anio) and pd.notna(v):
                datos.append((pd.Period(year=int(anio), month=mes, freq="M"), float(v)))
    if not datos:
        return None
    ipc = pd.Series(dict(datos), name="ipc").sort_index()
    ipc.index = pd.PeriodIndex(ipc.index, freq="M")
    return ipc

