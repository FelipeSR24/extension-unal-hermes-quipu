# %% [markdown]
# # M5. Alerta temprana: pronóstico del semáforo PIMRE de liquidación
# Para cada proyecto se pronostica el tiempo hasta la liquidación (modelo de supervivencia) y se
# traduce a las categorías de la Matriz de Seguimiento PIMRE, contando desde el plazo normativo
# (FECHA LIQUIDACION QUIPU). Ejecute las celdas en orden (**Run Cell** o `Shift + Enter`).
# La última celda guarda el Excel, las figuras, la lectura y la lista completa en outputs/.

# %% Configuración e integración
# Configuración e integración
# Para qué: leer config.toml e integrar los archivos. Con una sede, el modelo se entrena con todos
# los datos disponibles (más ejemplos) y se evalúa y aplica en los proyectos de la sede.
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from extension_unal import m5_alerta as m5
from extension_unal.config import cargar_config
from extension_unal.integracion import cargar_e_integrar
from extension_unal.reporte import escribir_excel, escribir_texto

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 90)

SEDE = ""
RAIZ = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.toml").exists())
cfg = cargar_config(RAIZ / "config.toml", sede=SEDE)
d = cargar_e_integrar(cfg)
dm = cargar_e_integrar(cargar_config(RAIZ / "config.toml", sede="")) if SEDE else d

# %% Paso 1. Datos: tiempo hasta liquidar, censura y partición temporal
# Paso 1. Datos: tiempo hasta liquidar, censura y partición temporal
# Para qué: tiempo = FECHA FIN PROCESO LIQUIDACION - FECHA FIN EJECUCION (los no liquidados quedan
# censurados). Entrenamiento: lo que se sabía el 1-ene-2023; prueba: proyectos que terminaron después.
b, datos = m5.paso_datos(dm)
display(datos)

# %% Paso 2. Selección de variables con validación interna (sin tocar la prueba)
# Paso 2. Selección de variables con validación interna (sin tocar la prueba)
# Para qué: elegir el conjunto de variables que mejor pronostica años posteriores (índice C).
seleccion, conjunto = m5.paso_seleccion(b)
display(seleccion)
print("Conjunto elegido:", conjunto)

# %% Paso 3. Modelos y desempeño en la prueba
# Paso 3. Modelos y desempeño en la prueba
# Para qué: comparar referencia (solo tipo de proyecto), AFT (distribución por AIC) y Cox con el
# índice C (IC bootstrap).
ev = m5.paso_modelos(b, conjunto, dm.fecha_corte)
display(ev.desempeno)
print("Elegido:", ev.elegido)

# %% Paso 4. ¿Acierta el pronóstico? Momentos y categorías del semáforo
# Paso 4. ¿Acierta el pronóstico? Momentos y categorías del semáforo
# Para qué: comparar lo pronosticado con lo observado al vencer el plazo, a los 6 y a los 15 meses
# de vencido, y la distribución por categoría del semáforo.
display(ev.momentos)
display(ev.categorias)
m5.fig_categorias(ev)
plt.show()
m5.fig_momentos(ev)
plt.show()

# %% Paso 5. Qué hace tardar más
# Paso 5. Qué hace tardar más
# Para qué: razones de tiempo del modelo final (TR > 1 = tarda más) e importancia por permutación.
imp = m5.paso_importancia(b, ev)
display(imp)
m5.fig_importancia(imp)
plt.show()

# %% Paso 6. Sensibilidad: ¿aportan las alertas de Hermes?
# Paso 6. Sensibilidad: ¿aportan las alertas de Hermes?
# Para qué: comparar el índice C del modelo al inicio con el mismo modelo más el número de alertas
# durante la ejecución (proyectos que terminaron desde julio de 2022).
display(m5.paso_alertas(dm, b, conjunto))

# %% Paso 7. Pronóstico de los proyectos vigentes
# Paso 7. Pronóstico de los proyectos vigentes
# Para qué: para cada proyecto sin liquidar, su semáforo hoy y la probabilidad de liquidarse en
# cada categoría (condicionada a lo que ya pasó).
lista, resumen, final = m5.paso_vigentes(dm, b, ev)
if SEDE:
    lista = lista[lista["sede"] == cfg.sede]
display(resumen)
display(lista.head(20))
coef = m5.coeficientes(final)
display(coef)
m5.fig_coeficientes(coef, final.familia)
plt.show()

# %% Guardar resultados
# Guardar resultados
# Para qué: escribir el Excel, las figuras, la lectura y la lista completa en outputs/.
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M5_alerta"
res = m5.ejecutar(d, carpeta, dm if SEDE else None)
escribir_excel(res.tablas, carpeta / "M5_alerta.xlsx",
               f"M5 Alerta temprana - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m5.DESCRIPCIONES)
escribir_texto(res.lectura, carpeta / "M5_lectura.txt")
res.vigentes.to_csv(carpeta / "M5_pronostico_proyectos_vigentes.csv", index=False, encoding="utf-8-sig")
print("Guardado en", carpeta, "\n")
print(res.lectura)
