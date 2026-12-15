"""Punto de entrada.

Uso (desde la carpeta del proyecto):
    python -m extension_unal                  # todos los módulos
    python -m extension_unal --modulos m6     # solo un módulo
"""

from __future__ import annotations

import argparse
import time
import warnings

import matplotlib

matplotlib.use("Agg")  # sin ventanas: las figuras se guardan en archivos

import pandas as pd  # noqa: E402

from . import m0_datos, m1_tiempo, m2_actores, m3_alerta, m4_portafolio, m5_dependencia, m6_serie
from .base import cargar_config, escribir_excel, escribir_texto  # noqa: E402
from .m0_datos import cargar_e_integrar  # noqa: E402

warnings.filterwarnings("ignore")

MODULOS = ["m0", "m1", "m2", "m3", "m4", "m5", "m6"]


def columnas_integradas(p: pd.DataFrame) -> list[str]:
    base = ["origen", "sede_final", "codigo_hermes", "codigo_quipu", "empresa", "tipo_cruce",
            "nombre_proyecto", "facultad", "uab", "modalidad", "submodalidad", "estado_hermes", "q_estado",
            "origen_propuesta", "orden_entidad", "entidad_documento", "entidad_nombre", "valor",
            "fecha_inicio", "fecha_fin_ejecucion", "fecha_liquidacion_quipu", "fecha_liquidacion",
            "q_fecha_inicio", "q_fecha_fin", "q_n_fuentes"]
    return [c for c in base if c in p.columns]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Análisis de proyectos de extensión Hermes-Quipu")
    ap.add_argument("--config", default="config.toml", help="ruta del archivo de configuración")
    ap.add_argument("--modulos", nargs="+", default=MODULOS, choices=MODULOS, help="módulos a ejecutar")
    args = ap.parse_args(argv)

    t0 = time.time()
    cfg = cargar_config(args.config)
    print(f"Análisis: {cfg.etiqueta}")
    datos = cargar_e_integrar(cfg)
    carpeta = cfg.salidas / f"{datos.fecha_corte:%Y%m%d}_{cfg.etiqueta}"
    carpeta.mkdir(parents=True, exist_ok=True)
    datos.proyectos[columnas_integradas(datos.proyectos)].to_csv(
        carpeta / "datos_integrados.csv", index=False, encoding="utf-8-sig")
    titulo = f"{cfg.etiqueta} - corte {datos.fecha_corte.date()}"

    pasos = [
        ("m0", "M0 datos e integración", "M0_datos", m0_datos),
        ("m1", "M1 tiempo hasta la liquidación", "M1_tiempo", m1_tiempo),
        ("m2", "M2 actores", "M2_actores", m2_actores),
        ("m3", "M3 alerta temprana", "M3_alerta", m3_alerta),
        ("m4", "M4 portafolio, concentración y puente", "M4_portafolio", m4_portafolio),
        ("m5", "M5 dependencia de pocos directores", "M5_dependencia", m5_dependencia),
        ("m6", "M6 evolución mensual", "M6_serie", m6_serie),
    ]
    for clave, nombre, carpeta_mod, mod in pasos:
        if clave not in args.modulos:
            continue
        print(f"{nombre}...")
        sub = carpeta / carpeta_mod
        r = mod.ejecutar(datos, sub)
        escribir_excel(r.tablas, sub / f"{carpeta_mod}.xlsx", f"{nombre} - {titulo}", mod.DESCRIPCIONES)
        escribir_texto(r.lectura, sub / f"{carpeta_mod[:2]}_lectura.txt")
        if clave == "m3" and getattr(r, "vigentes", None) is not None:
            r.vigentes.to_csv(sub / "M3_pronostico_proyectos_vigentes.csv", index=False, encoding="utf-8-sig")
        print(f"  -> {sub}")

    print(f"Listo en {time.time() - t0:.0f} s. Resultados en {carpeta}")


if __name__ == "__main__":
    main()
