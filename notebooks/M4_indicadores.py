# %% [markdown]
# # M4. Indicadores por actor: sede, facultad, director y entidad contratante
# Pregunta: ¿qué actores liquidan sus proyectos a tiempo más o menos de lo que se esperaría,
# dado el tipo de proyectos que manejan? Ejecute las celdas en orden (**Run Cell** o `Shift + Enter`).
# La última celda guarda el Excel, las figuras, la lectura y la llave confidencial en outputs/.

# %% Configuración e integración
# Configuración e integración
# Para qué: leer config.toml e integrar los archivos (tarda unos segundos).
# SEDE = "" compara sedes, facultades, directores y entidades de toda la universidad;
# con una sede (por ejemplo "MANIZALES") se comparan sus facultades, directores y entidades.
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from extension_unal import m4_indicadores as m4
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

# %% Paso 1. Población, actores e indicadores
# Paso 1. Población, actores e indicadores
# Para qué: tomar la población de M3, asignar a cada proyecto su sede, facultad, director
# (con código) y entidad, y calcular los dos indicadores (1 = liquidado a tiempo).
df, conteo, llave = m4.paso_poblacion(d)
display(conteo)
print("Actores con al menos", m4.N_MIN, "proyectos en el indicador principal:")
base = df[df["base_liquidacion_plazo"]]
for nivel in m4.niveles_activos(d):
    n = base.groupby(nivel).size()
    print(f"  {m4.NIVELES[nivel]}: {(n >= m4.N_MIN).sum()} de {len(n)}")

# %% Paso 2. Ajuste por tipo de proyecto (regresión logística)
# Paso 2. Ajuste por tipo de proyecto (regresión logística)
# Para qué: calcular la probabilidad esperada de cada proyecto según modalidad, valor, duración,
# año (categórico) y plazo normativo, sin incluir a ningún actor. Razón de odds < 1: menos probable
# liquidar dentro del plazo. Se revisan los supuestos: AUC, Hosmer-Lemeshow, VIF y eventos por
# parámetro; los IC son robustos por director (proyectos de un mismo director no son independientes).
IND = "liquidacion_plazo"   # cambiar a "antes_alerta_alta" para el indicador secundario
p_esp, coef = m4.paso_ajuste(df, IND)
p_ent, coef_ent = m4.paso_ajuste(df, IND, "entidad")
display(coef.round(3))
display(pd.DataFrame([coef.attrs["diagnostico"]]))
display(coef.attrs["deciles"])

# %% Paso 3. Observado / esperado y gráfico de embudo por nivel
# Paso 3. Observado / esperado y gráfico de embudo por nivel
# Para qué: comparar a cada actor con lo esperado para sus proyectos y clasificarlo con los
# límites de 95 % y 99,8 %. La línea roja amplía los límites por sobredispersión.
resultados = {}
for nivel in m4.niveles_activos(d):
    t, info = m4.paso_embudo(df, IND, p_ent if nivel == "entidad" else p_esp, nivel)
    resultados[nivel] = (t, info)
    print(f"{info['nivel']}: {info['actores_evaluados']} evaluados, phi = {info['phi']:.2f}")
    if info["actores_evaluados"] > 0:
        etiq = "todos" if nivel == "sede" else ("ninguno" if nivel == "director" else "atipicos")
        m4.fig_embudo(t, info, etiq)
        plt.show()

# %% Paso 4. Tablas por nivel
# Paso 4. Tablas por nivel
# Para qué: ver, para cada actor clasificable, observado (IC de Wilson), esperado, O/E (IC 95 %),
# tasa ajustada y clase. Cambie NIVEL para ver otro: "sede", "facultad", "director" o "entidad".
NIVEL = "facultad"
display(m4.tabla_salida(resultados[NIVEL][0]))

# %% Paso 5. Semáforo PIMRE por actor
# Paso 5. Semáforo PIMRE por actor
# Para qué: ver en qué categoría del semáforo terminan liquidándose los proyectos de cada sede y facultad.
display(m4.paso_semaforo_actor(df, d))

# %% Guardar resultados
# Guardar resultados
# Para qué: escribir el Excel (ambos indicadores), las figuras, la lectura y la llave de directores
# en outputs/ (los mismos archivos que la ejecución completa). La llave es confidencial.
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M4_indicadores"
r = m4.ejecutar(d, carpeta)
escribir_excel(r.tablas, carpeta / "M4_indicadores.xlsx",
               f"M4 Indicadores por actor - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m4.DESCRIPCIONES)
escribir_texto(r.lectura, carpeta / "M4_lectura.txt")
r.llave_directores.to_csv(carpeta / "CONFIDENCIAL_llave_directores.csv", index=False, encoding="utf-8-sig")
print("Guardado en", carpeta, "\n")
print(r.lectura)
