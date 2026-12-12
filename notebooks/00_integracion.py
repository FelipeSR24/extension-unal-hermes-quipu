# %% [markdown]
# # 00. Lectura e integración de Hermes y Quipu
# Cuaderno por celdas: cada bloque que empieza con `# %%` se ejecuta por separado
# (botón **Run Cell** encima del bloque, o `Shift + Enter`). Los resultados salen en la
# ventana interactiva, a la derecha. Ejecute las celdas en orden, de arriba hacia abajo.
#
# Este cuaderno muestra cómo se leen e integran los archivos. Los módulos M0, M3 y M6
# repiten esta integración en su primera celda, así que cada uno se puede ejecutar solo.

# %% Configuración
# Configuración
# Para qué: cargar las librerías, ubicar la carpeta del proyecto y leer config.toml.
# SEDE = "" analiza toda la universidad; por ejemplo SEDE = "MANIZALES" analiza una sede.
from pathlib import Path
import warnings

import pandas as pd
from IPython.display import display

from extension_unal import lectura
from extension_unal.config import cargar_config
from extension_unal.integracion import cargar_e_integrar

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 90)

SEDE = ""
RAIZ = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.toml").exists())
cfg = cargar_config(RAIZ / "config.toml", sede=SEDE)
print("Carpeta del proyecto:", RAIZ)
print("Análisis:", cfg.etiqueta)

# %% Archivos encontrados
# Archivos encontrados
# Para qué: verificar que en data/raw están los archivos esperados antes de leerlos.
for clave in ["quipu", "hermes_proyectos", "hermes_rup", "alertas"]:
    archivos = cfg.buscar(clave)
    print(f"{clave}: {len(archivos)} archivo(s)")
    for a in archivos:
        print("   ", a.name)

# %% Lectura de Hermes y etapa del ciclo de vida
# Lectura de Hermes y etapa del ciclo de vida
# Para qué: ver cómo cada estado de Hermes se clasifica en una etapa. Solo los proyectos
# 'Establecido' (ejecución, liquidación o liquidado) entran en los análisis.
hermes = lectura.leer_hermes(cfg.buscar("hermes_proyectos"))
etapas = (hermes.groupby(["etapa", "estado_hermes"], dropna=False).size()
          .rename("proyectos").reset_index().sort_values(["etapa", "estado_hermes"]))
display(etapas)
display(hermes["etapa"].value_counts().rename("proyectos").to_frame())

# %% Integración completa
# Integración completa
# Para qué: unir Hermes, Quipu, RUP y alertas en una sola tabla (un proyecto por fila).
# Llave: empresa + código Quipu. El valor del proyecto se toma de Hermes.
d = cargar_e_integrar(cfg)
print()
for nota in d.notas:
    print("-", nota)

# %% Resultado del cruce
# Resultado del cruce
# Para qué: ver cuántos proyectos quedaron en ambos sistemas y cómo se enlazaron.
display(d.proyectos["origen"].value_counts().rename("proyectos").to_frame())
display(d.enlaces["tipo_cruce"].value_counts().rename("enlaces").to_frame())
display(pd.crosstab(d.proyectos["sede_final"], d.proyectos["origen"], margins=True, margins_name="Total"))

# %% Vista de la tabla integrada (sin nombres de personas)
# Vista de la tabla integrada (sin nombres de personas)
# Para qué: revisar algunas filas y columnas clave de la tabla con la que trabajan los módulos.
columnas = ["origen", "sede_final", "codigo_hermes", "codigo_quipu", "etapa", "estado_hermes", "q_estado",
            "modalidad", "valor", "fecha_inicio", "fecha_fin_ejecucion", "fecha_liquidacion"]
display(d.proyectos[[c for c in columnas if c in d.proyectos]].sample(8, random_state=cfg.semilla))
