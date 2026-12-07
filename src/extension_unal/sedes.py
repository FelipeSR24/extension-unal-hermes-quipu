"""Nombres canónicos de sede y su normalización desde Hermes, Quipu y RUP."""

from __future__ import annotations

import numpy as np

from .texto import normalizar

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
