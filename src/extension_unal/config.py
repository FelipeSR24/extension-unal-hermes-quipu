"""Lectura de config.toml y localización de los archivos de entrada."""

from __future__ import annotations

import fnmatch
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .sedes import validar_sede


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
