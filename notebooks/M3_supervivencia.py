# %% [markdown]
# # M3. Análisis de supervivencia: tiempo hasta la liquidación
# Pregunta: ¿cuánto tarda un proyecto en liquidarse después de terminar su ejecución, y qué lo
# hace más lento? Ejecute las celdas en orden (botón **Run Cell** o `Shift + Enter`).
# La última celda guarda el Excel, las figuras y la lectura en outputs/.

# %% Configuración e integración
# Configuración e integración
# Para qué: leer config.toml e integrar los archivos (tarda unos segundos).
# SEDE = "" compara sedes; con una sede (por ejemplo "MANIZALES") se comparan sus facultades.
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from extension_unal import m3_supervivencia as m3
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
d = cargar_e_integrar(cfg)

# %% Paso 1. Población, tiempo y censura
# Paso 1. Población, tiempo y censura
# Para qué: elegir los proyectos establecidos que terminaron ejecución desde 2018 y calcular
# los días hasta la liquidación. Los no liquidados al corte son censurados (evento = 0):
# se sabe que llevan al menos esos días abiertos.
df, pob = m3.construir_poblacion(d)
display(pob)
display(df.groupby("evento")["dias"].describe().rename(index={0: "censurado", 1: "liquidado"}))

# %% Paso 2. Curva de Kaplan-Meier total
# Paso 2. Curva de Kaplan-Meier total
# Para qué: estimar el porcentaje liquidado en cada momento usando también a los censurados.
curvas = m3.paso_curvas(df)
display(curvas[curvas["variable"] == "Total"])
m3.fig_curvas(df, None, "Liquidación acumulada (Kaplan-Meier)")
plt.show()

# %% Paso 3. Cumplimiento del plazo normativo (IC de Wilson)
# Paso 3. Cumplimiento del plazo normativo (IC de Wilson)
# Para qué: proporción liquidada dentro del plazo (60 o 180 días según modalidad), solo entre
# proyectos cuyo plazo ya venció.
display(m3.paso_plazo(df, d.fecha_corte))

# %% Paso 4. Comparación entre grupos (log-rank)
# Paso 4. Comparación entre grupos (log-rank)
# Para qué: ver si las curvas difieren por modalidad, sede o facultad, valor, duración y origen.
display(curvas[curvas["variable"] != "Total"])
for grupo, titulo in m3.GRAFICOS_KM[1:]:
    if df[grupo].nunique() > 1:
        m3.fig_curvas(df, grupo, titulo)
        plt.show()
display(m3.logrank(df, m3.VARIABLES_LOGRANK))

# %% Paso 5. Modelo multivariable: Cox y, si no cumple su supuesto, AFT
# Paso 5. Modelo multivariable: Cox y, si no cumple su supuesto, AFT
# Para qué: medir el efecto de cada factor manteniendo los demás constantes.
# Primero se prueba el supuesto de riesgos proporcionales de Cox (residuos de Schoenfeld);
# si no se cumple, se usa un modelo de tiempo de falla acelerado (AFT), elegido por AIC.
modelo = m3.paso_modelo(df)
display(modelo.supuestos)
print(f"Modelo usado: {modelo.tipo}. Índice de concordancia C = {modelo.concordancia:.2f}")

# %% Paso 6. Efecto de cada factor
# Paso 6. Efecto de cada factor
# Para qué: leer las razones de tiempo (TR): TR > 1 tarda más que la referencia; TR < 1 tarda menos.
display(modelo.tabla)
m3.fig_modelo(modelo.tabla, modelo.tipo)
plt.show()

# %% Guardar resultados
# Guardar resultados
# Para qué: escribir el Excel, las 4 figuras y la lectura en outputs/ (los mismos archivos que la
# ejecución completa; vuelve a calcular todo, por eso tarda unos segundos).
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M3_supervivencia"
r = m3.ejecutar(d, carpeta)
escribir_excel(r.tablas, carpeta / "M3_supervivencia.xlsx",
               f"M3 Supervivencia - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m3.DESCRIPCIONES)
escribir_texto(r.lectura, carpeta / "M3_lectura.txt")
print("Guardado en", carpeta, "\n")
print(r.lectura)
