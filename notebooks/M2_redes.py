# %% [markdown]
# # M2. Redes: quién trabaja con quién
# Red bipartita director - entidad contratante (proyectos desde 2018 con director y entidad).
# Ejecute las celdas en orden (**Run Cell** o `Shift + Enter`).
# La última celda guarda el Excel, las figuras y la lectura en outputs/.

# %% Configuración e integración
# Configuración e integración
# Para qué: leer config.toml e integrar los archivos (tarda unos segundos).
# SEDE = "" analiza toda la universidad; por ejemplo SEDE = "MANIZALES" analiza una sede.
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from extension_unal import m2_redes as m2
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

# %% Paso 1. Construcción de la red y estructura
# Paso 1. Construcción de la red y estructura
# Para qué: unir cada director con las entidades con las que ha trabajado (peso = proyectos y
# valor) y describir el tamaño, la densidad, los componentes y los grados.
h, e, G = m2.paso_red(d)
gc = m2.componente_principal(G)
display(pd.DataFrame(m2.paso_estructura(G, gc), columns=["medida", "valor"]))
m2.fig_grados(G)
plt.show()

# %% Paso 2. Centralidad (intermediación)
# Paso 2. Centralidad (intermediación)
# Para qué: encontrar a los actores que conectan grupos que de otro modo quedarían separados.
cen = m2.paso_centralidad(G, gc)
display(cen[cen["tipo"] == "entidad"].head(10))
display(cen[cen["tipo"] == "director"].head(10))

# %% Paso 3. Comunidades (Louvain) y prueba frente a redes al azar
# Paso 3. Comunidades (Louvain) y prueba frente a redes al azar
# Para qué: agrupar directores y entidades que trabajan más entre sí, y comprobar que esa
# estructura no se explica solo por cuántas relaciones tiene cada actor (tarda unos segundos).
comunidades, com, q = m2.paso_comunidades(gc, e)
prueba = m2.prueba_modularidad(gc)
print(f"Q con pesos = {q:.3f}")
print({k: round(v, 3) for k, v in prueba.items()})
display(comunidades.head(10))
m2.fig_red(gc, com)
plt.show()

# %% Paso 4. Unidades que comparten clientes
# Paso 4. Unidades que comparten clientes
# Para qué: ver qué facultades contratan con las mismas entidades (Jaccard) y podrían coordinarse.
fac_t, F = m2.paso_facultades(h)
display(fac_t)
m2.fig_facultades(F)
plt.show()

# %% Paso 5. Fragilidad
# Paso 5. Fragilidad
# Para qué: medir cuánto valor queda en entidades sin ningún director conocido si se retiran los
# directores de mayor valor, frente a retiros al azar.
frag = m2.paso_fragilidad(e)
display(frag)
m2.fig_fragilidad(frag)
plt.show()

# %% Guardar resultados
# Guardar resultados
# Para qué: escribir el Excel, las figuras y la lectura en outputs/ (los mismos archivos que la
# ejecución completa).
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M2_redes"
res = m2.ejecutar(d, carpeta)
escribir_excel(res.tablas, carpeta / "M2_redes.xlsx",
               f"M2 Redes - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m2.DESCRIPCIONES)
escribir_texto(res.lectura, carpeta / "M2_lectura.txt")
print("Guardado en", carpeta, "\n")
print(res.lectura)
