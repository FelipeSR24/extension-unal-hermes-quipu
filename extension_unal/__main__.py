"""Punto de entrada.

Uso (desde la carpeta del proyecto):
    python -m extension_unal                       # toda la universidad, todos los módulos
    python -m extension_unal --sede MANIZALES      # una sede
    python -m extension_unal --modulos m6          # solo un módulo
"""

from __future__ import annotations

import argparse
import time
import warnings

import matplotlib

matplotlib.use("Agg")  # sin ventanas: las figuras se guardan en archivos

import pandas as pd  # noqa: E402

from . import m0_datos as m0_calidad, m1_capacidades, m2_redes, m3_supervivencia, m4_indicadores, m5_alerta, m6_series
from .base import cargar_config  # noqa: E402
from .m0_datos import cargar_e_integrar
from .base import escribir_excel, escribir_texto

warnings.filterwarnings("ignore")

MODULOS = ["m0", "m1", "m2", "m3", "m4", "m5", "m6"]


def columnas_integradas(p: pd.DataFrame) -> list[str]:
    base = ["origen", "sede_final", "codigo_hermes", "codigo_quipu", "empresa", "tipo_cruce",
            "nombre_proyecto", "facultad", "uab", "modalidad", "submodalidad", "estado_hermes", "q_estado",
            "origen_propuesta", "orden_entidad", "entidad_documento", "entidad_nombre", "valor",
            "fecha_inicio", "fecha_fin_ejecucion", "fecha_liquidacion_quipu", "fecha_liquidacion",
            "q_fecha_inicio", "q_fecha_fin", "q_n_fuentes", "rup_n_contratos", "rup_segmentos"]
    return [c for c in base if c in p.columns]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Análisis de proyectos de extensión Hermes-Quipu")
    ap.add_argument("--config", default="config.toml", help="ruta del archivo de configuración")
    ap.add_argument("--sede", default=None, help="sede a analizar (vacío = nacional)")
    ap.add_argument("--modulos", nargs="+", default=MODULOS, choices=MODULOS, help="módulos a ejecutar")
    args = ap.parse_args(argv)

    t0 = time.time()
    cfg = cargar_config(args.config, sede=args.sede)
    print(f"Análisis: {cfg.etiqueta}")
    datos = cargar_e_integrar(cfg)
    carpeta = cfg.salidas / f"{datos.fecha_corte:%Y%m%d}_{cfg.etiqueta}"
    carpeta.mkdir(parents=True, exist_ok=True)
    datos.proyectos[columnas_integradas(datos.proyectos)].to_csv(
        carpeta / "datos_integrados.csv", index=False, encoding="utf-8-sig")
    titulo = f"{cfg.etiqueta} - corte {datos.fecha_corte.date()}"

    if "m0" in args.modulos:
        print("M0 integración y calidad...")
        cal = cfg.calidad
        sub = carpeta / "M0_calidad"
        tablas, texto = m0_calidad.ejecutar(datos, confianza=cal.get("confianza", 0.95),
                                            margen=cal.get("margen_error", 0.05), semilla=cfg.semilla, carpeta=sub)
        escribir_excel(tablas, sub / "M0_calidad.xlsx", "M0 Integración y calidad - " + titulo,
                       m0_calidad.DESCRIPCIONES)
        escribir_texto(texto, sub / "M0_lectura.txt")
        print(f"  -> {sub}")

    if "m1" in args.modulos:
        print("M1 capacidades...")
        sub = carpeta / "M1_capacidades"
        r = m1_capacidades.ejecutar(datos, sub)
        escribir_excel(r.tablas, sub / "M1_capacidades.xlsx", "M1 Capacidades - " + titulo,
                       m1_capacidades.DESCRIPCIONES)
        escribir_texto(r.lectura, sub / "M1_lectura.txt")
        print(f"  -> {sub}")

    if "m2" in args.modulos:
        print("M2 redes...")
        sub = carpeta / "M2_redes"
        r = m2_redes.ejecutar(datos, sub)
        escribir_excel(r.tablas, sub / "M2_redes.xlsx", "M2 Redes - " + titulo, m2_redes.DESCRIPCIONES)
        escribir_texto(r.lectura, sub / "M2_lectura.txt")
        print(f"  -> {sub}")

    if "m3" in args.modulos:
        print("M3 supervivencia...")
        sub = carpeta / "M3_supervivencia"
        r = m3_supervivencia.ejecutar(datos, sub)
        escribir_excel(r.tablas, sub / "M3_supervivencia.xlsx", "M3 Supervivencia - " + titulo,
                       m3_supervivencia.DESCRIPCIONES)
        escribir_texto(r.lectura, sub / "M3_lectura.txt")
        print(f"  -> {sub}")

    if "m4" in args.modulos:
        print("M4 indicadores por actor...")
        sub = carpeta / "M4_indicadores"
        r = m4_indicadores.ejecutar(datos, sub)
        escribir_excel(r.tablas, sub / "M4_indicadores.xlsx", "M4 Indicadores por actor - " + titulo,
                       m4_indicadores.DESCRIPCIONES)
        escribir_texto(r.lectura, sub / "M4_lectura.txt")
        # Llave código-nombre de directores: confidencial, solo para uso interno
        r.llave_directores.to_csv(sub / "CONFIDENCIAL_llave_directores.csv", index=False, encoding="utf-8-sig")
        print(f"  -> {sub}")

    if "m5" in args.modulos:
        print("M5 alerta temprana: pronóstico del semáforo...")
        sub = carpeta / "M5_alerta"
        datos_modelo = None
        if cfg.sede:  # el modelo se entrena con todos los datos disponibles y se aplica a la sede
            print("  (cargando todos los datos para entrenar el modelo)")
            datos_modelo = cargar_e_integrar(cargar_config(args.config, sede=""))
        r = m5_alerta.ejecutar(datos, sub, datos_modelo)
        escribir_excel(r.tablas, sub / "M5_alerta.xlsx", "M5 Alerta temprana - " + titulo, m5_alerta.DESCRIPCIONES)
        escribir_texto(r.lectura, sub / "M5_lectura.txt")
        if r.vigentes is not None:
            r.vigentes.to_csv(sub / "M5_pronostico_proyectos_vigentes.csv", index=False, encoding="utf-8-sig")
        print(f"  -> {sub}")

    if "m6" in args.modulos:
        print("M6 series de tiempo...")
        sub = carpeta / "M6_series"
        r = m6_series.ejecutar(datos, sub)
        escribir_excel(r.tablas, sub / "M6_series.xlsx", "M6 Series de tiempo - " + titulo,
                       m6_series.DESCRIPCIONES)
        escribir_texto(r.lectura, sub / "M6_lectura.txt")
        print(f"  -> {sub}")

    print(f"Listo en {time.time() - t0:.0f} s. Resultados en {carpeta}")


if __name__ == "__main__":
    main()
