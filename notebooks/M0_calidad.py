# %% [markdown]
# # M0. Integración y calidad de los datos
# Pregunta: ¿qué tan completos y coherentes son Hermes y Quipu entre sí?
# Ejecute las celdas en orden (botón **Run Cell** o `Shift + Enter`).
# La última celda guarda el Excel y la lectura en outputs/, igual que `python -m extension_unal`.

# %% Configuración e integración
# Configuración e integración
# Para qué: leer config.toml e integrar los archivos (tarda unos segundos).
# SEDE = "" analiza toda la universidad; por ejemplo SEDE = "MANIZALES" analiza una sede.
from pathlib import Path
import warnings

import pandas as pd
from IPython.display import display

from extension_unal import m0_calidad as m0
from extension_unal.config import cargar_config
from extension_unal.integracion import cargar_e_integrar
from extension_unal.reporte import escribir_excel, escribir_texto

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 90)

SEDE = ""
RAIZ = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.toml").exists())
cfg = cargar_config(RAIZ / "config.toml", sede=SEDE)
CONFIANZA = cfg.calidad.get("confianza", 0.95)
MARGEN = cfg.calidad.get("margen_error", 0.05)
d = cargar_e_integrar(cfg)

# %% Paso 1. Preparar: estado resumido y concordancia de cada proyecto
# Paso 1. Preparar: estado resumido y concordancia de cada proyecto
# Para qué: resumir el estado de Hermes y clasificar si coincide con el de Quipu.
# Solo los proyectos establecidos tienen una regla de concordancia.
p = m0.preparar(d)
cruzados = p[p["origen"] == "Hermes y Quipu"]
display(cruzados["concordancia"].value_counts().rename("proyectos").to_frame())

# %% Paso 2. Cobertura del cruce (IC de Wilson)
# Paso 2. Cobertura del cruce (IC de Wilson)
# Para qué: medir qué porcentaje de proyectos de cada sistema encuentra su pareja en el otro.
cob = m0.cobertura(p, CONFIANZA)
display(m0.tabla_cobertura(cob))

# %% Paso 3. Concordancia de estados (kappa de Cohen)
# Paso 3. Concordancia de estados (kappa de Cohen)
# Para qué: medir el acuerdo entre sistemas sobre si el proyecto está liquidado, descontando el azar.
conc = m0.concordancia(p, CONFIANZA)
display(conc["estados_cruzados"])
display(m0.tabla_concordancia(conc))

# %% Paso 4. Discrepancias por sede (IC de Wilson y chi-cuadrado)
# Paso 4. Discrepancias por sede (IC de Wilson y chi-cuadrado)
# Para qué: comparar entre sedes el porcentaje de estado inconsistente, fecha de inicio distinta
# y director distinto, y probar si la sede se asocia con cada discrepancia.
disc = m0.discrepancias(p, CONFIANZA)
display(m0.tabla_discrepancias(disc))

# %% Paso 5. Problemas de registro
# Paso 5. Problemas de registro
# Para qué: contar errores de digitación o de configuración en cada sistema.
display(m0.problemas_registro(d, p))

# %% Paso 6. Muestra de auditoría (asignación de Neyman)
# Paso 6. Muestra de auditoría (asignación de Neyman)
# Para qué: calcular cuántos expedientes revisar por sede para estimar la tasa real de
# inconsistencia con el margen de error y la confianza de config.toml.
aud = m0.muestra_auditoria(p, MARGEN, CONFIANZA, cfg.semilla)
display(aud["plan_muestra_auditoria"])

# %% Paso 7. Diccionario de variables y análisis descriptivo (pauta 8 del Trabajo Final)
# Paso 7. Diccionario de variables y análisis descriptivo (pauta 8 del Trabajo Final)
# Para qué: documentar cada variable de análisis (origen, cálculo, escala, unidad, categorías) y
# describir la población de M3 a M5: medidas de resumen, asimetría, atípicos (Tukey), frecuencias,
# faltantes y correlaciones de Spearman. Se usa la mediana porque el valor es muy asimétrico.
from extension_unal import descriptivo
from extension_unal.m5_alerta import paso_datos
display(descriptivo.tabla_diccionario())
desc = descriptivo.describir(paso_datos(d)[0])
for k in ("numericas", "categoricas", "faltantes", "correlaciones"):
    display(desc[k])

# %% Guardar resultados
# Guardar resultados
# Para qué: escribir el Excel y la lectura en outputs/ (los mismos archivos que la ejecución completa).
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M0_calidad"
tablas, texto = m0.ejecutar(d, confianza=CONFIANZA, margen=MARGEN, semilla=cfg.semilla, carpeta=carpeta)
escribir_excel(tablas, carpeta / "M0_calidad.xlsx",
               f"M0 Integración y calidad - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m0.DESCRIPCIONES)
escribir_texto(texto, carpeta / "M0_lectura.txt")
print("Guardado en", carpeta, "\n")
print(texto)
