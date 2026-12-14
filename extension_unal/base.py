"""Base común: normalización de texto y fechas, sedes, configuración, lectura de los archivos,
salida a Excel y semáforo de liquidación (Matriz de Seguimiento a Proyectos de Extensión, instrumento propio).

Cada sección conserva la documentación del archivo del que viene."""

from __future__ import annotations


# ================================================================================================
# TEXTO
# ================================================================================================
"""Utilidades de texto y conversión de tipos."""


import re
import unicodedata

import numpy as np
import pandas as pd

REEMPLAZO = "�"  # carácter que aparece cuando la exportación pierde tildes y eñes

MESES_EN = {
    "JAN": "01", "FEB": "02", "MAR": "03", "APR": "04", "MAY": "05", "JUN": "06",
    "JUL": "07", "AUG": "08", "SEP": "09", "OCT": "10", "NOV": "11", "DEC": "12",
}

NULOS_TEXTO = {"", ".", "..", ",", "-", "nan", "NaN", "None"}


def sin_tildes(texto: str) -> str:
    """Quita tildes y diacríticos; conserva la ñ como n."""
    forma = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in forma if not unicodedata.combining(c))


def normalizar(texto) -> str | float:
    """Texto comparable entre sistemas: mayúsculas, sin tildes, sin '�', espacios simples."""
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return np.nan
    t = str(texto).replace("\xa0", " ").replace(REEMPLAZO, "")
    t = sin_tildes(t).upper()
    t = re.sub(r"[^A-Z0-9 ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t if t else np.nan


def limpiar_nulos(serie: pd.Series) -> pd.Series:
    """Convierte marcadores de vacío ('', '.', '-', ...) en NaN y recorta espacios."""
    s = serie.astype("string").str.replace("\xa0", " ", regex=False).str.strip()
    return s.mask(s.isin(NULOS_TEXTO))


def a_numero(serie: pd.Series) -> pd.Series:
    return pd.to_numeric(serie, errors="coerce")


def solo_digitos(serie: pd.Series) -> pd.Series:
    """Extrae la secuencia de dígitos (cédula, NIT) como texto, sin ceros a la izquierda."""
    d = serie.astype("string").str.replace(r"\D", "", regex=True)
    d = d.str.lstrip("0")
    return d.mask(d.isna() | (d == ""))


def fecha_oracle(serie: pd.Series) -> pd.Series:
    """Fechas tipo 24-JAN-05 (formato de Quipu) sin depender del idioma del sistema."""
    s = serie.astype("string").str.strip().str.upper()
    for mes, num in MESES_EN.items():
        s = s.str.replace(f"-{mes}-", f"-{num}-", regex=False)
    return pd.to_datetime(s, format="%d-%m-%y", errors="coerce")


def fecha(serie: pd.Series) -> pd.Series:
    return pd.to_datetime(serie, errors="coerce")


# ================================================================================================
# SEDES
# ================================================================================================
"""Nombres canónicos de sede y su normalización desde Hermes, Quipu y RUP."""


import numpy as np


SEDES = {
    "AMAZONIA": "Amazonía",
    "BOGOTA": "Bogotá",
    "CARIBE": "Caribe",
    "LA_PAZ": "La Paz",
    "MANIZALES": "Manizales",
    "MEDELLIN": "Medellín",
    "ORINOQUIA": "Orinoquía",
    "PALMIRA": "Palmira",
    "TUMACO": "Tumaco",
}

_ALIAS = {
    "AMAZONIA": "AMAZONIA", "AMAZONAS": "AMAZONIA", "LETICIA": "AMAZONIA",
    "BOGOTA": "BOGOTA",
    "CARIBE": "CARIBE", "SAN ANDRES": "CARIBE",
    "LA PAZ": "LA_PAZ", "DELAPAZ": "LA_PAZ", "DE LA PAZ": "LA_PAZ", "PAZ": "LA_PAZ",
    "MANIZALES": "MANIZALES",
    "MEDELLIN": "MEDELLIN",
    "ORINOQUIA": "ORINOQUIA", "ARAUCA": "ORINOQUIA",
    "PALMIRA": "PALMIRA",
    "TUMACO": "TUMACO",
}


def sede_canonica(valor) -> str | float:
    """'SEDE DE LA PAZ', 'Sede Medellín', 'DELAPAZ' -> 'LA_PAZ', 'MEDELLIN'.
    Devuelve NaN para valores vacíos o de prueba ('Sede Pruebas')."""
    t = normalizar(valor)
    if not isinstance(t, str):
        return np.nan
    t = t.replace("SEDE ", "").replace(" SEDE", "").strip()
    if "PRUEBA" in t:
        return np.nan
    if t in _ALIAS:
        return _ALIAS[t]
    for alias, clave in _ALIAS.items():
        if alias in t:
            return clave
    return np.nan


def validar_sede(sede: str | None) -> str | None:
    """Valida el parámetro de configuración. Vacío -> None (análisis nacional)."""
    if sede is None or str(sede).strip() == "":
        return None
    clave = sede_canonica(sede)
    if not isinstance(clave, str):
        raise ValueError(f"Sede no reconocida: {sede!r}. Opciones: {', '.join(SEDES)}")
    return clave


# ================================================================================================
# CONFIG
# ================================================================================================
"""Lectura de config.toml y localización de los archivos de entrada."""


import fnmatch
import tomllib
from dataclasses import dataclass, field
from pathlib import Path



# Archivos opcionales: si un config.toml anterior no trae su patrón, se usa este
PATRONES_OPCIONALES = {"correcciones_entidades": "*correcciones_entidades*.csv", "ipc": "*IPC*Indices*.xlsx"}


@dataclass
class Config:
    raiz: Path
    datos: Path
    salidas: Path
    patrones: dict[str, str]
    sede: str | None = None
    fecha_corte: str | None = None
    semilla: int = 2026
    calidad: dict = field(default_factory=dict)

    def buscar(self, clave: str) -> list[Path]:
        """Archivos de la carpeta de datos que cumplen el patrón (sin distinguir mayúsculas).
        Los archivos opcionales tienen un patrón por defecto si config.toml no lo trae."""
        patron = self.patrones.get(clave, PATRONES_OPCIONALES.get(clave, "")).lower()
        if not patron:
            return []
        return sorted(p for p in self.datos.iterdir()
                      if p.is_file() and fnmatch.fnmatch(p.name.lower(), patron))

    @property
    def etiqueta(self) -> str:
        return self.sede or "NACIONAL"


def cargar_config(ruta: str | Path = "config.toml", sede: str | None = None) -> Config:
    """Lee la configuración. El argumento `sede` reemplaza al del archivo si se indica."""
    ruta = Path(ruta).resolve()
    with open(ruta, "rb") as f:
        c = tomllib.load(f)
    raiz = ruta.parent
    an = c.get("analisis", {})
    sede_final = sede if sede is not None else an.get("sede", "")
    return Config(
        raiz=raiz,
        datos=(raiz / c["rutas"]["datos"]).resolve(),
        salidas=(raiz / c["rutas"]["salidas"]).resolve(),
        patrones=c["archivos"],
        sede=validar_sede(sede_final),
        fecha_corte=an.get("fecha_corte") or None,
        semilla=int(an.get("semilla", 2026)),
        calidad=c.get("calidad", {}),
    )


# ================================================================================================
# LECTURA
# ================================================================================================
"""Lectura y tipado de los reportes de Quipu, Hermes (proyectos), RUP y Consolidado de alertas.

Cada lector devuelve un DataFrame con nombres de columna en snake_case y tipos correctos.
Los encabezados se reconocen sin importar tildes, mayúsculas o espacios sobrantes.
"""


import html

import re
from pathlib import Path

import numpy as np
import pandas as pd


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



# ================================================================================================
# REPORTE
# ================================================================================================
"""Escritura de resultados: Excel con hoja LEEME y archivo de lectura en texto."""


from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

_ENCABEZADO = PatternFill("solid", fgColor="DDE7F0")


def _formato(ws, df: pd.DataFrame, fila_encabezado: int = 1) -> None:
    for i, col in enumerate(df.columns, start=1):
        largos = [len(str(x)) for x in df[col].head(200).tolist()]
        ancho = max([len(str(col))] + largos)
        letra = get_column_letter(i)
        ws.column_dimensions[letra].width = max(ws.column_dimensions[letra].width or 0, min(max(10, ancho + 2), 60))
        celda = ws.cell(row=fila_encabezado, column=i)
        celda.font = Font(bold=True)
        celda.fill = _ENCABEZADO
        celda.alignment = Alignment(wrap_text=True, vertical="top")


def escribir_excel(tablas: dict, ruta: Path, titulo: str, descripciones: dict[str, str] | None = None) -> Path:
    """Cada valor es un DataFrame o una tupla de DataFrames (se apilan en la misma hoja)."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    descripciones = descripciones or {}
    leeme = pd.DataFrame({"hoja": list(tablas.keys()),
                          "contenido": [descripciones.get(k, "") for k in tablas]})
    with pd.ExcelWriter(ruta, engine="openpyxl") as w:
        leeme.to_excel(w, sheet_name="LEEME", index=False, startrow=2)
        ws = w.sheets["LEEME"]
        ws["A1"] = titulo
        ws["A1"].font = Font(bold=True, size=13)
        ws.column_dimensions["A"].width = 24
        ws.column_dimensions["B"].width = 110
        for nombre, valor in tablas.items():
            hoja = nombre[:31]
            partes = valor if isinstance(valor, tuple) else (valor,)
            fila = 0
            for df in partes:
                df.to_excel(w, sheet_name=hoja, index=False, startrow=fila)
                _formato(w.sheets[hoja], df, fila + 1)
                fila += len(df) + 3
            w.sheets[hoja].freeze_panes = "A2" if len(partes) == 1 else None
    return ruta


def escribir_texto(texto: str, ruta: Path) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(texto, encoding="utf-8")
    return ruta


# ================================================================================================
# SEMAFORO
# ================================================================================================
"""Semáforo de liquidación de la Matriz de Seguimiento a Proyectos de Extensión (instrumento propio).

La Matriz de Seguimiento es un instrumento de elaboración propia del autor (no es un estándar de
la Universidad): clasifica el atraso de cada proyecto en seis categorías según los meses
vencidos. Este módulo replica sus reglas.

Replica exactamente la regla de la matriz: los meses vencidos se cuentan como días / 30 desde
una fecha de referencia hasta la fecha de corte, y se clasifican así:
    0. NO VENCIDO                  meses <= 0
    1. ALERTA BAJA                 meses <= 6
    2. ALERTA MEDIA                meses <= 10
    3. ALERTA MEDIA ALTA           meses <= 15
    4. ALERTA ALTA                 meses <= 25
    5. ALERTA DE EXTEMPORANEIDAD   meses > 25
    6. N/A                         sin fecha
Dos escalas, como en la matriz:
- ALERTA FIN EJECUCIÓN: desde FECHA FIN EJECUCION (Hermes).
- ALERTA LIQUIDACIÓN QUIPU: desde FECHA LIQUIDACION QUIPU (Hermes), que es el plazo normativo
  para liquidar: fin + 60 días (proyectos sin contrato, abiertos al público) o fin + 6 meses
  (proyectos con entidad contratante).
Fundamento del plazo:
- Con entidad contratante: la Ley 1150 de 2007, art. 11, da 4 meses para la liquidación de mutuo
  acuerdo y 2 meses más para la unilateral (6 meses); la Circular conjunta 005 de 2026 de la
  Dirección Nacional de Extensión, Innovación y Propiedad Intelectual y la Gerencia Nacional
  Financiera y Administrativa (18 de febrero de 2026) reitera los 4 meses del mutuo acuerdo.
- Sin entidad contratante (iniciativas institucionales: educación continua abierta, servicios de
  laboratorio): la misma circular fija la duración en Quipu como el plazo de ejecución más 2 meses
  para la liquidación interna (60 días).
"""


import numpy as np
import pandas as pd

# Salario mínimo mensual legal vigente por año (decretos del Gobierno nacional)
SMMLV = {2013: 589500, 2014: 616000, 2015: 644350, 2016: 689455, 2017: 737717, 2018: 781242, 2019: 828116,
         2020: 877803, 2021: 908526, 2022: 1000000, 2023: 1160000, 2024: 1300000, 2025: 1423500, 2026: 1750905}

DIAS_MES = 30                      # como la Matriz de Seguimiento
LIMITES_MESES = [0, 6, 10, 15, 25]
CATEGORIAS = ["0. NO VENCIDO", "1. ALERTA BAJA", "2. ALERTA MEDIA", "3. ALERTA MEDIA ALTA",
              "4. ALERTA ALTA", "5. ALERTA DE EXTEMPORANEIDAD"]
NA = "6. N/A"
CORTAS = ["Dentro del plazo", "Baja", "Media", "Media alta", "Alta", "Extemporaneidad"]
PLAZO_POR_DEFECTO = 180            # días, si el proyecto no trae FECHA LIQUIDACION QUIPU válida


def meses_vencidos(desde: pd.Series, corte) -> pd.Series:
    """(corte - fecha) en días / 30."""
    return (pd.Timestamp(corte) - desde).dt.days / DIAS_MES


def categoria(meses: pd.Series) -> pd.Series:
    """Categoría del semáforo para unos meses vencidos (NaN -> '6. N/A')."""
    m = pd.to_numeric(meses, errors="coerce")
    out = pd.Series(NA, index=m.index, dtype="object")
    ok = m.notna()
    idx = np.searchsorted(np.array(LIMITES_MESES, float), m[ok].to_numpy(), side="left")
    out[ok] = [CATEGORIAS[i] for i in idx]
    return out


def plazo_dias(df: pd.DataFrame) -> pd.Series:
    """Plazo normativo de cada proyecto en días: FECHA LIQUIDACION QUIPU - FECHA FIN EJECUCION.
    Si falta o no es razonable (fuera de 1 a 400 días), 180 días (6 meses)."""
    p = (df["fecha_liquidacion_quipu"] - df["fecha_fin_ejecucion"]).dt.days
    return p.where(p.between(1, 400), PLAZO_POR_DEFECTO).astype(float)


def limites_dias(plazo: np.ndarray) -> np.ndarray:
    """Para cada proyecto, los días desde el fin de ejecución en que termina cada categoría:
    plazo + 0, 6, 10, 15 y 25 meses (matriz n x 5)."""
    return np.asarray(plazo, float)[:, None] + np.array(LIMITES_MESES, float)[None, :] * DIAS_MES


def categoria_al_liquidar(dias_hasta_liquidar: pd.Series, plazo: pd.Series) -> pd.Series:
    """Categoría (escala de liquidación Quipu) en la que quedó un proyecto ya liquidado."""
    return categoria((dias_hasta_liquidar - plazo) / DIAS_MES)


def semaforo_actual(proyectos: pd.DataFrame, corte) -> pd.DataFrame:
    """Las dos alertas de la matriz para proyectos activos en Hermes (en formulación vigente o
    establecidos sin liquidar). Los demás quedan en '6. N/A'."""
    p = proyectos
    activo = p["etapa"].isin(["En formulación", "Establecido"]) & (p["subestado"] != "Liquidado")
    fin = categoria(meses_vencidos(p["fecha_fin_ejecucion"], corte).where(activo))
    liq = categoria(meses_vencidos(p["fecha_liquidacion_quipu"], corte).where(activo))
    return pd.DataFrame({"alerta_fin_ejecucion": fin, "alerta_liquidacion_quipu": liq}, index=p.index)


def distribucion_km(df: pd.DataFrame, grupo: str | None = None) -> pd.DataFrame:
    """Proporción de proyectos que terminan liquidándose en cada categoría del semáforo (escala de
    liquidación Quipu), estimada con Kaplan-Meier para usar también a los no liquidados
    (censurados). df necesita: dias (desde el fin), evento (1 = liquidado) y plazo_dias.
    Tiempo = días después del plazo (negativo si se liquidó antes); se desplaza para que sea >= 0."""
    from lifelines import KaplanMeierFitter
    filas = []
    grupos = [("Total", df)] if grupo is None else sorted(df.groupby(grupo), key=lambda x: -len(x[1]))
    for nombre, g in grupos:
        t = g["dias"] - g["plazo_dias"]
        corr = -t.min() if t.min() < 0 else 0
        km = KaplanMeierFitter().fit(t + corr, g["evento"])
        F = [1 - float(km.survival_function_at_times(m * DIAS_MES + corr).iloc[0]) for m in LIMITES_MESES]
        p = np.diff([0.0] + F + [1.0])
        fila = {"grupo": nombre, "proyectos": len(g)}
        fila.update({f"{c}_%": round(v * 100, 1) for c, v in zip(CORTAS, p)})
        filas.append(fila)
    return pd.DataFrame(filas)
