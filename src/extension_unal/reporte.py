"""Escritura de resultados: Excel con hoja LEEME y archivo de lectura en texto."""

from __future__ import annotations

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
