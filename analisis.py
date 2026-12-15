# %% [markdown]
# # Análisis completo del Trabajo Final (Especialización en Estadística, UNAL Manizales)
# Un solo cuaderno por celdas, en el orden del documento (sección 6, Aplicación). Cada bloque que
# empieza con `# %%` se ejecuta por separado (botón **Run Cell** o `Shift + Enter`) y su resultado
# sale en la ventana interactiva. Ejecute las celdas de arriba hacia abajo: cada sección parte de
# lo que dejó la anterior (los datos integrados `d`).
# La celda "Guardar resultados" de cada módulo escribe el Excel, las figuras y la lectura en
# outputs/. Al final, la última celda exporta todo al documento en LaTeX (carpeta documento/).

# %% Configuración
# Configuración
# Para qué: cargar las librerías y los módulos, ubicar la carpeta del proyecto y leer config.toml.
from pathlib import Path
import warnings

import pandas as pd
from IPython.display import display

from extension_unal import base as lectura
from extension_unal import latex
from extension_unal import m0_datos as m0
from extension_unal import m1_tiempo as m1
from extension_unal import m2_actores as m2
from extension_unal import m3_alerta as m3
from extension_unal import m4_portafolio as m4
from extension_unal import m5_dependencia as m5
from extension_unal import m6_serie as m6
from extension_unal.base import cargar_config, escribir_excel, escribir_texto
from extension_unal.m0_datos import cargar_e_integrar

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 90)

RAIZ = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.toml").exists())
cfg = cargar_config(RAIZ / "config.toml")
print("Carpeta del proyecto:", RAIZ)
print("Análisis:", cfg.etiqueta)

# %% [markdown]
# ## 6.1 M0. Datos e integración

# %% Archivos encontrados
# Archivos encontrados
# Para qué: verificar que en data/raw están los archivos esperados antes de leerlos.
for clave in ["quipu", "hermes_proyectos", "alertas", "ipc"]:
    archivos = cfg.buscar(clave)
    print(f"{clave}: {len(archivos)} archivo(s)")
    for a in archivos:
        print("   ", a.name)

# %% Integración completa
# Integración completa
# Para qué: unir Hermes, Quipu y alertas en una sola tabla (un proyecto por fila).
# Llave: empresa + código Quipu. El valor del proyecto se toma de Hermes.
d = cargar_e_integrar(cfg)
print(d.proyectos["origen"].value_counts())

# %% Carpeta de salidas
# Carpeta de salidas
# Para qué: todas las celdas "Guardar resultados" escriben en outputs/<fecha>_<alcance>/.
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}"
carpeta.mkdir(parents=True, exist_ok=True)
print("Salidas en:", carpeta)

# %% M0 Paso 1: cobertura del cruce
# Para qué: medir qué parte de cada sistema encuentra su pareja en el otro (IC de Wilson).
p0 = m0.preparar(d)
cob = m0.cobertura(p0, 0.95)
display(m0.tabla_cobertura(cob))

# %% M0 Paso 2: concordancia de estados y evento según Quipu
# Para qué: verificar la regla de negocio (liquidado en Hermes = LIQUIDADO en Quipu) con kappa,
# y dimensionar la discrepancia del evento (base de la limitación que se declara en M1).
conc = m0.concordancia(p0, 0.95)
display(m0.tabla_concordancia(conc))

# %% M0 Paso 3: diccionario y descriptivo
# Para qué: describir la población de análisis (la de M1 a M3) y documentar cada variable.
base_desc, _ = m3.paso_datos(d)
desc = m0.describir(base_desc)
display(desc["numericas"])

# %% M0 Guardar resultados
r0 = m0.ejecutar(d, carpeta / "M0_datos")
escribir_excel(r0.tablas, carpeta / "M0_datos" / "M0_datos.xlsx",
               f"M0 Datos e integración - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m0.DESCRIPCIONES)
escribir_texto(r0.lectura, carpeta / "M0_datos" / "M0_lectura.txt")
print("M0 listo")

# %% [markdown]
# ## 6.2.1 M1. Tiempo hasta la liquidación

# %% M1 Paso 1: población, evento y censura
# Para qué: construir la cohorte (fin de ejecución desde 2018), el evento (liquidación en Hermes)
# y los días; registrar exclusiones y la discrepancia del evento con Quipu.
df1, pob = m1.construir_poblacion(d)
display(pob)
display(m1.paso_evento(df1))

# %% M1 Paso 2: Kaplan-Meier y plazo
# Para qué: cuánto tarda la liquidación (mediana, % a 6/12/24 meses) y % a tiempo (Wilson).
display(m1.paso_curvas(df1))
display(m1.paso_plazo(df1, d.fecha_corte))

# %% M1 Paso 3: log-rank simple y estratificada
# Para qué: comparar curvas entre grupos; la estratificada ajusta por la composición de modalidades.
display(m1.logrank(df1, m1.VARIABLES_LOGRANK))
display(m1.paso_logrank_estratificado(df1))

# %% M1 Paso 4: modelo (Cox solo para el supuesto; AFT por AIC)
# Para qué: riesgos proporcionales (Grambsch-Therneau); como no se cumplen, AFT elegido por AIC,
# con diagnóstico de Cox-Snell y diagnóstico log-logístico por plazo y modalidad.
mod1 = m1.paso_modelo(df1)
display(mod1.supuestos)
display(mod1.tabla)
display(m1.diag_loglogistica(df1))

# %% M1 Paso 5: IC robustos por director y sensibilidad sin valor
# Para qué: los proyectos de un director no son independientes (bootstrap por conglomerados);
# y comprobar que excluir los proyectos sin valor no cambia las conclusiones.
display(m1.robustez_director(df1, mod1.X, mod1.mapa, mod1.tabla, mod1.tipo))
sin_valor, sens_valor = m1.paso_sin_valor(df1, mod1.tabla, mod1.tipo)
display(sens_valor)

# %% M1 Guardar resultados
r1 = m1.ejecutar(d, carpeta / "M1_tiempo")
escribir_excel(r1.tablas, carpeta / "M1_tiempo" / "M1_tiempo.xlsx",
               f"M1 Tiempo hasta la liquidación - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m1.DESCRIPCIONES)
escribir_texto(r1.lectura, carpeta / "M1_tiempo" / "M1_lectura.txt")
print("M1 listo")

# %% [markdown]
# ## 6.2.2 M2. Actores

# %% M2 Paso 1: indicador y ajuste por tipo de proyecto
# Para qué: probabilidad esperada de liquidar a tiempo según el tipo de proyecto (sin actores),
# con su diagnóstico (AUC, Hosmer-Lemeshow, VIF, eventos por parámetro).
df2, conteo2, llave2 = m2.paso_poblacion(d)
p_esp, diag2 = m2.paso_ajuste(df2, m2.PRINCIPAL)
display(conteo2)
display(diag2)

# %% M2 Paso 2: O/E, phi y clasificación por sede y facultad
# Para qué: comparar observados con esperados (colas exactas Poisson-binomial) y clasificar con
# límites ampliados por la sobredispersión phi.
t_sede, info_sede = m2.paso_embudo(df2, m2.PRINCIPAL, p_esp, "sede")
display(m2.tabla_salida(t_sede))

# %% M2 Guardar resultados
r2 = m2.ejecutar(d, carpeta / "M2_actores")
escribir_excel(r2.tablas, carpeta / "M2_actores" / "M2_actores.xlsx",
               f"M2 Actores - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m2.DESCRIPCIONES)
escribir_texto(r2.lectura, carpeta / "M2_actores" / "M2_lectura.txt")
print("M2 listo")

# %% [markdown]
# ## 6.2.3 M3. Alerta temprana

# %% M3 Paso 1: partición temporal y selección en la validación interna
# Para qué: elegir variables y modelo sin tocar la prueba (entrena < 2021, valida 2021-2022).
b3, datos3 = m3.paso_datos(d)
sel3, conjunto3 = m3.paso_seleccion(b3)
display(sel3)
display(sel3.attrs["eleccion"])

# %% M3 Paso 2: evaluación única en la prueba
# Para qué: desempeño honesto con proyectos posteriores (fin desde 2023): índice C, y AUC, Brier
# y calibración en tres momentos del semáforo.
ev3 = m3.paso_modelos(b3, conjunto3, d.fecha_corte, sel3.attrs["elegido_tipo"])
display(ev3.desempeno)
display(ev3.momentos)

# %% M3 Paso 3: fuga por prórrogas y vigentes
# Para qué: comprobar la fuga (duración vigente, no original) y pronosticar los proyectos vigentes.
display(m3.paso_fuga(d, b3, ev3))
lista3, resumen3, final3 = m3.paso_vigentes(d, b3, ev3)
display(resumen3)

# %% M3 Guardar resultados
r3 = m3.ejecutar(d, carpeta / "M3_alerta")
escribir_excel(r3.tablas, carpeta / "M3_alerta" / "M3_alerta.xlsx",
               f"M3 Alerta temprana - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m3.DESCRIPCIONES)
escribir_texto(r3.lectura, carpeta / "M3_alerta" / "M3_lectura.txt")
if r3.vigentes is not None:
    r3.vigentes.to_csv(carpeta / "M3_alerta" / "M3_pronostico_proyectos_vigentes.csv",
                       index=False, encoding="utf-8-sig")
print("M3 listo")

# %% [markdown]
# ## 6.3.1 M4. Portafolio, concentración y puente

# %% M4 Paso 1: portafolio y ANOVA del valor
# Para qué: qué se contrata y a qué valor; ANOVA del log del valor con supuestos (normalidad,
# Levene), Welch, Games-Howell, Kruskal-Wallis y Wald robusto por director.
h4 = m4.paso_bases(d)
display(m4.paso_portafolio(h4))
anova4, comp4 = m4.paso_anova_valor(h4)
display(anova4)

# %% M4 Paso 2: concentración y puente
# Para qué: Gini con IC bootstrap y curva de Lorenz; y el puente con la Parte I: ¿el valor
# pendiente de liquidar está en los mismos actores de los que depende la actividad?
conc4, ent4, dir4 = m4.paso_concentracion(h4)
display(conc4)
display(m4.paso_puente(d, h4))

# %% M4 Guardar resultados
r4 = m4.ejecutar(d, carpeta / "M4_portafolio")
escribir_excel(r4.tablas, carpeta / "M4_portafolio" / "M4_portafolio.xlsx",
               f"M4 Portafolio, concentración y puente - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m4.DESCRIPCIONES)
escribir_texto(r4.lectura, carpeta / "M4_portafolio" / "M4_lectura.txt")
print("M4 listo")

# %% [markdown]
# ## 6.3.2 M5. Dependencia de pocos directores

# %% M5 Paso 1: red y estructura
# Para qué: la red bipartita director-entidad y sus medidas básicas (densidad, grados).
h5, e5, G5 = m5.paso_red(d)
gc5 = m5.componente_principal(G5)
display(pd.DataFrame(m5.paso_estructura(G5, gc5), columns=["medida", "valor"]))

# %% M5 Paso 2: fragilidad
# Para qué: retiro dirigido (directores de mayor valor) frente a retiros al azar con IC.
display(m5.paso_fragilidad(e5))

# %% M5 Guardar resultados
r5 = m5.ejecutar(d, carpeta / "M5_dependencia")
escribir_excel(r5.tablas, carpeta / "M5_dependencia" / "M5_dependencia.xlsx",
               f"M5 Dependencia de pocos directores - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m5.DESCRIPCIONES)
escribir_texto(r5.lectura, carpeta / "M5_dependencia" / "M5_lectura.txt")
print("M5 listo")

# %% [markdown]
# ## 6.3.3 M6. Evolución mensual

# %% M6 Paso 1: serie, transformación y estacionariedad
# Para qué: construir la serie deflactada, elegir lambda (Box-Cox), medir la fuerza estacional
# y decidir las diferencias con ADF, Phillips-Perron y KPSS.
sr6 = m6.paso_serie(d)
desc6 = m6.paso_descripcion(sr6)
print(f"lambda = {desc6.lam}; fuerza de tendencia = {desc6.f_tend:.2f}; estacional = {desc6.f_est:.2f}")

# %% M6 Paso 2: identificación Box-Jenkins (la parte lenta)
# Para qué: la ruta de identificación con la intervención de 2020; guarda caché en .cache/.
ident6 = m6.paso_identificacion(sr6, desc6, cache=RAIZ / ".cache")
display(ident6.raiz)
display(ident6.ruta)

# %% M6 Paso 3: validación, modelo final y pronóstico
# Para qué: error del último año frente a referencias, coeficientes con errores robustos,
# supuestos de los residuos y pronóstico a 12 meses.
val6 = m6.paso_validacion(sr6, desc6, ident6)
final6 = m6.paso_modelo_final(sr6, desc6, ident6)
display(val6.comparacion)
display(final6.coef)
display(final6.diagnostico)

# %% M6 Paso 4: efecto de 2020 por candidato, origen móvil y atípicos
# Para qué: robustez del efecto de la pandemia entre candidatos válidos; Diebold-Mariano con
# origen móvil; meses atípicos aditivos y su efecto en los supuestos.
display(m6.paso_candidatos_intervencion(sr6, desc6, ident6))
porh6, dm6 = m6.paso_origen_movil(sr6, desc6, ident6)
display(dm6)
ao6, ao_diag6, ao_info6 = m6.paso_atipicos(sr6, desc6, ident6, final6)
display(ao6)

# %% M6 Guardar resultados
r6 = m6.ejecutar(d, carpeta / "M6_serie", sr6, desc6, ident6, val6, final6)
escribir_excel(r6.tablas, carpeta / "M6_serie" / "M6_serie.xlsx",
               f"M6 Evolución mensual - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m6.DESCRIPCIONES)
escribir_texto(r6.lectura, carpeta / "M6_serie" / "M6_lectura.txt")
print("M6 listo")

# %% [markdown]
# ## Exportar las tablas, figuras y cifras al documento LaTeX

# %% Exportar al documento
# Para qué: generar documento/generado/ (cifras.tex, tab_*.tex, fig_*.tex) y documento/figuras/
# desde la salida archivada más reciente. Luego compile documento/main.tex (o súbalo a Overleaf).
latex.main([])
print("Exportado a documento/generado/")
