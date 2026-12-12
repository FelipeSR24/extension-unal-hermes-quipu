# %% [markdown]
# # M1. Capacidades: qué se contrata, con quién, por cuánto y quién lo hace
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

from extension_unal import m1_capacidades as m1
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

# %% Paso 1. Bases
# Paso 1. Bases
# Para qué: proyectos Hermes establecidos desde 2018 con su valor en SMMLV del año de inicio,
# tipo de servicio y tipo de entidad; y contratos RUP con su segmento UNSPSC.
h, r = m1.paso_bases(d)
print(f"Hermes: {len(h)} proyectos. RUP: {r['id_contrato'].nunique()} contratos, {len(r)} pares contrato-segmento.")
display(h[["servicio", "tipo_entidad", "valor_smmlv"]].describe(include="all").T)

# %% Paso 2. Portafolio: qué se vende y cuánto vale
# Paso 2. Portafolio: qué se vende y cuánto vale
# Para qué: comparar la participación de cada tipo de servicio en número de proyectos y en valor.
port = m1.paso_portafolio(h)
display(port)
m1.fig_portafolio(port)
plt.show()

# %% Paso 3. Clientes: tipo de entidad
# Paso 3. Clientes: tipo de entidad
# Para qué: ver qué tipo de entidad aporta el valor y qué servicios le compra a la universidad.
display(m1.paso_clientes(h))

# %% Paso 4. Concentración del valor (Gini con bootstrap, HHI, curva de Lorenz)
# Paso 4. Concentración del valor (Gini con bootstrap, HHI, curva de Lorenz)
# Para qué: medir si el valor depende de pocas entidades o de pocos directores.
conc, ent, dire = m1.paso_concentracion(h)
display(conc)
m1.fig_lorenz(ent, dire, conc)
plt.show()

# %% Paso 5. Entidades y directores principales
# Paso 5. Entidades y directores principales
# Para qué: identificar los clientes de mayor valor y la capacidad de los directores (con código).
top_ent, info_ent = m1.paso_entidades(h)
print(info_ent)
display(top_ent)
top_dir, info_dir = m1.paso_directores(h)
print(info_dir)
display(top_dir)

# %% Paso 6. Especialización: chi-cuadrado y análisis de correspondencias
# Paso 6. Especialización: chi-cuadrado y análisis de correspondencias
# Para qué: probar si el tipo de servicio (segmento UNSPSC) depende de la facultad, ver qué
# combinaciones están por encima de lo esperado y resumir la tabla en un mapa de dos dimensiones.
minimo = m1.MIN_FILA_CA_SEDE if d.sede else m1.MIN_FILA_CA  # unidades que definen los ejes
t, prueba, espec, ca = m1.paso_especializacion(r, minimo)
display(t)
if ca is not None:
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in prueba.items()})
    display(espec)
    inercia, coordenadas = m1.tabla_correspondencias(ca)
    display(inercia)
    m1.fig_correspondencias(ca)
    plt.show()

# %% Guardar resultados
# Guardar resultados
# Para qué: escribir el Excel, las figuras y la lectura en outputs/ (los mismos archivos que la
# ejecución completa).
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M1_capacidades"
res = m1.ejecutar(d, carpeta)
escribir_excel(res.tablas, carpeta / "M1_capacidades.xlsx",
               f"M1 Capacidades - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m1.DESCRIPCIONES)
escribir_texto(res.lectura, carpeta / "M1_lectura.txt")
print("Guardado en", carpeta, "\n")
print(res.lectura)
