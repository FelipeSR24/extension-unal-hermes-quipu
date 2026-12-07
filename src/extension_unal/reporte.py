"""Escritura de resultados en Excel, con una hoja LEEME que describe cada hoja."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

DESCRIPCIONES_M0 = {
    "resumen_fuentes": "Tamaño de cada fuente y resultado del cruce.",
    "cobertura_quipu": "Proyectos Quipu de extensión (3xx) que tienen pareja en Hermes, por sede, con IC de Wilson.",
    "cobertura_hermes": "Proyectos Hermes con código Quipu válido que aparecen en el reporte Quipu, por sede.",
    "no_cruzados_motivo": "Proyectos Hermes con código Quipu que no aparecen en Quipu, según el motivo probable.",
    "estados_cruzados": "Tabla cruzada del estado Hermes (resumido) frente al estado Quipu.",
    "concordancia_por_sede": "Clasificación de la concordancia de estados por sede.",
    "kappa_liquidado": "Kappa de Cohen entre 'liquidado en Hermes' y 'liquidado en Quipu', con IC, por sede.",
    "discrepancias_por_sede": "Tasas de cada tipo de discrepancia entre sistemas, por sede, con IC de Wilson.",
    "pruebas_chi2_sede": "Prueba chi-cuadrado de independencia entre la sede y cada discrepancia; V de Cramér.",
    "problemas_registro": "Conteo de problemas de registro detectados en Hermes y en Quipu.",
    "plan_muestra_auditoria": "Tamaño de muestra estratificada por sede (asignación de Neyman) para auditar expedientes.",
    "muestra_auditoria": "Proyectos seleccionados al azar (semilla fija) para la auditoría documental.",
    "notas": "Notas de la corrida: exclusiones, sedes sin archivo, fecha de corte.",
}

_ENCABEZADO = PatternFill("solid", fgColor="DDE7F0")


def _ajustar(ws, df: pd.DataFrame) -> None:
    for i, col in enumerate(df.columns, start=1):
        largos = [len(str(x)) for x in df[col].head(200).tolist()]
        ancho = max([len(str(col))] + largos)
        ws.column_dimensions[get_column_letter(i)].width = min(max(10, ancho + 2), 60)
        celda = ws.cell(row=1, column=i)
        celda.font = Font(bold=True)
        celda.fill = _ENCABEZADO
        celda.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"


def escribir_excel(tablas: dict[str, pd.DataFrame], ruta: Path, titulo: str,
                   descripciones: dict[str, str] | None = None) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    descripciones = descripciones or {}
    leeme = pd.DataFrame({
        "hoja": list(tablas.keys()),
        "contenido": [descripciones.get(k, "") for k in tablas],
    })
    with pd.ExcelWriter(ruta, engine="openpyxl") as w:
        leeme.to_excel(w, sheet_name="LEEME", index=False, startrow=2)
        ws = w.sheets["LEEME"]
        ws["A1"] = titulo
        ws["A1"].font = Font(bold=True, size=13)
        ws.column_dimensions["A"].width = 28
        ws.column_dimensions["B"].width = 110
        for nombre, df in tablas.items():
            hoja = nombre[:31]
            df.to_excel(w, sheet_name=hoja, index=False)
            _ajustar(w.sheets[hoja], df)
    return ruta
