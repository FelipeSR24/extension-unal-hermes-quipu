"""Punto de entrada.

Uso (desde la carpeta del proyecto):
    python -m extension_unal                       # toda la universidad
    python -m extension_unal --sede MANIZALES      # una sede
    python -m extension_unal --config otra.toml
"""

from __future__ import annotations

import argparse
import time
import warnings

import pandas as pd

from . import m0_calidad
from .config import cargar_config
from .integracion import cargar_e_integrar
from .reporte import DESCRIPCIONES_M0, escribir_excel

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")


def columnas_integradas(p: pd.DataFrame) -> list[str]:
    base = ["origen", "sede_final", "codigo_hermes", "codigo_quipu", "empresa", "q_empresa", "q_codigo",
            "tipo_cruce", "nombre_proyecto", "facultad", "uab", "modalidad", "submodalidad",
            "estado_hermes", "fase", "subestado", "q_estado", "origen_propuesta", "orden_entidad",
            "entidad_tipo_doc", "entidad_documento", "entidad_nombre", "tipo_acuerdo", "valor",
            "documento_director", "nombre_director", "fecha_creacion", "fecha_inicio",
            "fecha_fin_ejecucion", "fecha_limite_liquidacion", "fecha_liquidacion",
            "q_fecha_inicio", "q_fecha_fin", "q_n_fuentes", "q_n_fuentes_externas",
            "rup_n_contratos", "rup_valor_pesos", "rup_segmentos"]
    return [c for c in base if c in p.columns]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Análisis de proyectos de extensión Hermes-Quipu")
    ap.add_argument("--config", default="config.toml", help="ruta del archivo de configuración")
    ap.add_argument("--sede", default=None, help="sede a analizar (vacío = nacional)")
    args = ap.parse_args(argv)

    t0 = time.time()
    cfg = cargar_config(args.config, sede=args.sede)
    print(f"Análisis: {cfg.etiqueta}")
    datos = cargar_e_integrar(cfg)

    carpeta = cfg.salidas / f"{datos.fecha_corte:%Y%m%d}_{cfg.etiqueta}"
    carpeta.mkdir(parents=True, exist_ok=True)

    datos.proyectos[columnas_integradas(datos.proyectos)].to_csv(
        carpeta / "proyectos_integrados.csv", index=False, encoding="utf-8-sig")

    print("M0 calidad y concordancia...")
    cal = cfg.calidad
    m0 = m0_calidad.ejecutar(datos, confianza=cal.get("confianza", 0.95),
                             margen=cal.get("margen_error", 0.05), semilla=cfg.semilla)
    ruta = escribir_excel(m0, carpeta / "M0_calidad.xlsx",
                          f"M0 Integración y calidad - {cfg.etiqueta} - corte {datos.fecha_corte.date()}",
                          DESCRIPCIONES_M0)
    print(f"  -> {ruta}")
    print(f"Listo en {time.time() - t0:.0f} s. Resultados en {carpeta}")


if __name__ == "__main__":
    main()
