# %% [markdown]
# # M5. Alerta temprana: ¿se puede anticipar al inicio que un proyecto no se liquidará a tiempo?
# Resultado: rezago = no liquidado en los 12 meses siguientes al fin de la ejecución.
# Ejecute las celdas en orden (**Run Cell** o `Shift + Enter`). Algunas tardan alrededor de un minuto.
# La última celda guarda el Excel, las figuras, la lectura y la lista de riesgo en outputs/.

# %% Configuración e integración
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
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 90)

SEDE = ""
RAIZ = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.toml").exists())
cfg = cargar_config(RAIZ / "config.toml", sede=SEDE)
d = cargar_e_integrar(cfg)
dm = cargar_e_integrar(cargar_config(RAIZ / "config.toml", sede="")) if SEDE else d

# %% Paso 1. Datos, variables al inicio y partición temporal
# Para qué: construir solo variables conocidas al iniciar cada proyecto (sin información del
# futuro) y separar entrenamiento (fin 2018-2022) y prueba (fin desde 2023).
b, datos = m5.paso_datos(dm)
display(datos)

# %% Paso 2. Selección de variables con validación interna (sin tocar la prueba)
# Para qué: dentro del entrenamiento, ajustar con 2018-2020 y validar con 2021-2022 cada conjunto
# de variables; cada modelo usa el que mejor predice años posteriores.
seleccion, elegidos = m5.paso_seleccion(b)
display(seleccion)
print(elegidos)

# %% Paso 3. Modelos y desempeño en la prueba
# Para qué: comparar referencia, logística, LASSO y bosque aleatorio con AUC (IC bootstrap),
# Brier y calibración en los proyectos de prueba.
ev = m5.paso_modelos(b, elegidos)
display(ev.desempeno)
print("Elegido:", ev.elegido)
m5.fig_roc(b, ev)
plt.show()

# %% Paso 4. ¿Sirve como alerta? Niveles de riesgo
# Para qué: asignar riesgo bajo, medio o alto con los terciles del entrenamiento y ver el rezago
# real de cada nivel en la prueba.
niveles, cortes = m5.paso_niveles(b, ev)
display(niveles)
m5.fig_calibracion(b, ev, niveles)
plt.show()

# %% Paso 5. Qué pesa más
# Para qué: importancia por permutación (cuánto baja el AUC al desordenar cada variable).
imp = m5.paso_importancia(b, ev)
display(imp)
m5.fig_importancia(imp)
plt.show()

# %% Paso 6. Sensibilidad: ¿aportan las alertas de Hermes?
# Para qué: comparar el modelo al inicio con el mismo modelo más el número de alertas durante la
# ejecución (proyectos que terminaron desde julio de 2022).
alertas = m5.paso_alertas(dm, b, ev)
display(alertas)

# %% Paso 7. Riesgo de los proyectos vigentes
# Para qué: aplicar el modelo (reentrenado con todos los datos) a los proyectos sin liquidar que
# están en ejecución o terminaron hace menos de 12 meses.
lista, resumen, coef = m5.paso_vigentes(dm, b, ev)
if SEDE:
    lista = lista[lista["sede"] == cfg.sede]
display(resumen)
display(lista.head(20))
display(coef)

# %% Guardar resultados
# Para qué: escribir el Excel, las figuras, la lectura y la lista completa de riesgo en outputs/.
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M5_alerta"
res = m5.ejecutar(d, carpeta, dm if SEDE else None)
escribir_excel(res.tablas, carpeta / "M5_alerta.xlsx",
               f"M5 Alerta temprana - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m5.DESCRIPCIONES)
escribir_texto(res.lectura, carpeta / "M5_lectura.txt")
res.vigentes.to_csv(carpeta / "M5_riesgo_proyectos_vigentes.csv", index=False, encoding="utf-8-sig")
print("Guardado en", carpeta, "\n")
print(res.lectura)
