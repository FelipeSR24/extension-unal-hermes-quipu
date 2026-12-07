"""Utilidades de texto y conversión de tipos."""

from __future__ import annotations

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
