# %% [markdown]
# # M6. Series de tiempo: valor ejecutado mensual de los proyectos (pesos constantes)
# Metodología Box-Jenkins con análisis de intervención (aislamiento de 2020).
# Ejecute las celdas en orden (botón **Run Cell** o `Shift + Enter`).
# La última celda guarda el Excel, las figuras y la lectura en outputs/.

# %% Configuración e integración
# Configuración e integración
# Para qué: leer config.toml e integrar los archivos (tarda unos segundos).
# SEDE = "" analiza toda la universidad (y grafica cada sede); con una sede se modela esa sede.
# Requiere en data/raw el archivo del IPC del DANE (anex-IPC-Indices-<mes><año>.xlsx).
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from extension_unal import m6_series as m6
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

# %% Paso 1. Construcción de la serie
# Paso 1. Construcción de la serie
# Para qué: repartir el valor de cada proyecto establecido por días entre su inicio y su fin de
# ejecución, sumar por mes, deflactar con el IPC (pesos constantes del último mes) y marcar la
# intervención. Empieza en enero de 2017: el registro en Hermes es obligatorio desde 2015
# (Resolución 09 de 2014), pero los proyectos anteriores podían no registrarse y su valor faltaría
# en 2015 y 2016. Se quitan los últimos meses, todavía incompletos.
sr = m6.paso_serie(d)
print(f"Frecuencia: {sr.frecuencia}. Periodo: {sr.y.index[0]} a {sr.y.index[-1]} ({len(sr.y)} observaciones).")
print(f"Unidad: millones de {sr.info['unidad_valor']}. Promedio: {sr.y.mean():,.0f} millones por periodo.")
print(f"Proyectos usados: {sr.info['proyectos']}; excluidos por valor o fechas: {sr.info['excluidos']}.")
m6.fig_serie(sr.y, sr.x, sr.info["unidad_valor"])
plt.show()
if sr.info["por_sede"] is not None:
    m6.fig_sedes(sr.info["por_sede"], sr.info["unidad_valor"])
    plt.show()

# %% Paso 2. Transformación, tendencia y estacionalidad
# Paso 2. Transformación, tendencia y estacionalidad
# Para qué: estabilizar la varianza (Box-Cox, respaldado con la gráfica de proporcionalidad
# media-varianza del curso), ver el nivel de cada mes (subseries), separar tendencia y
# estacionalidad (STL) y probar si los meses del año difieren (Kruskal-Wallis).
desc = m6.paso_descripcion(sr)
print(f"Lambda de Box-Cox: {desc.lam_mv:.3f} -> se usa {desc.lam:g}")
print(f"Fuerza de la tendencia: {desc.f_tend:.2f}. Fuerza de la estacionalidad: {desc.f_est:.2f}")
print(f"Kruskal-Wallis entre periodos del año: p = {desc.kw_p:.4f}")
m6.fig_media_varianza(sr.y, desc.lam)
plt.show()
m6.fig_subseries(desc.z, sr.s)
plt.show()
m6.fig_stl(desc, sr.y)
plt.show()

# %% Paso 3. Identificación Box-Jenkins
# Paso 3. Identificación Box-Jenkins
# Para qué: decidir las diferencias (D por fuerza estacional; d por raíz unitaria con ADF y
# Phillips-Perron al 1 %) y elegir el modelo. Candidatos: rejilla de órdenes y ARMA por
# subconjuntos (como armasubsets). Se exige residuos sin autocorrelación, coeficientes AR y MA
# significativos y raíces lejos del círculo unitario; luego AICc y parsimonia. Los modelos se
# estiman en paralelo (todos los núcleos menos uno). La primera vez tarda 1-2 minutos; después,
# si los datos y el código no cambian, se lee de outputs/.cache en un segundo.
ident = m6.paso_identificacion(sr, desc, cache=cfg.salidas / ".cache")
display(ident.raiz)
display(ident.ruta)
print("Mejores candidatos del último paso (ordenados por AICc):")
display(ident.cand.drop(columns=["orden", "estacional"], errors="ignore").head(10))
m6.fig_fac(ident, sr.s)
plt.show()

# %% Paso 4. Validación fuera de muestra
# Paso 4. Validación fuera de muestra
# Para qué: estimar sin el último año, pronosticarlo y comparar el error con dos referencias
# (ingenuo estacional y Holt-Winters).
val = m6.paso_validacion(sr, desc, ident)
display(val.comparacion)

# %% Paso 5. Modelo final y validación de supuestos
# Paso 5. Modelo final y validación de supuestos
# Para qué: estimar con toda la serie (errores estándar robustos), revisar la significancia de
# cada coeficiente y validar los supuestos de los residuos como en el curso: no autocorrelación
# (Ljung-Box, rachas), estacionariedad (ADF, Phillips-Perron), normalidad (Jarque-Bera,
# Shapiro-Wilk) y homocedasticidad (F de Harvey, CUSUMSQ, ARCH). La CUSUMSQ vuelve a estimar el
# modelo en cada mes, por eso tarda unos segundos.
final = m6.paso_modelo_final(sr, desc, ident)
display(final.coef)
display(final.diagnostico)
e = final.efecto
print(f"Efecto del aislamiento de 2020: {e['estimacion']:,.0f} millones por periodo "
      f"(IC 95 %: {e['ic95_inf']:,.0f} a {e['ic95_sup']:,.0f})")
m6.fig_residuos(final, sr.s)
plt.show()
m6.fig_supuestos(sr, desc, final)
plt.show()

# %% Paso 6. Año típico y pronóstico
# Paso 6. Año típico y pronóstico
# Para qué: valor esperado en cada mes de un año sin pandemia, y pronóstico del próximo año
# con intervalos de 80 % y 95 %.
perfil = m6.paso_perfil_anual(sr, desc, ident, final)
if perfil is not None:
    display(perfil)
pron = m6.paso_pronostico(sr, desc, ident, final)
display(pron.round(1))
m6.fig_pronostico(sr.y, val, pron)
plt.show()

# %% Guardar resultados
# Guardar resultados
# Para qué: escribir el Excel, las figuras y la lectura en outputs/ (los mismos archivos que la
# ejecución completa), con los pasos ya calculados arriba.
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M6_series"
r = m6.ejecutar(d, carpeta, sr, desc, ident, val, final)   # reutiliza los pasos ya calculados
escribir_excel(r.tablas, carpeta / "M6_series.xlsx",
               f"M6 Series de tiempo - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m6.DESCRIPCIONES)
escribir_texto(r.lectura, carpeta / "M6_lectura.txt")
print("Guardado en", carpeta, "\n")
print(r.lectura)
