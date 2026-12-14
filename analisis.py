# %% [markdown]
# # Análisis completo del Trabajo Final (Especialización en Estadística, UNAL Manizales)
# Un solo cuaderno por celdas, en el orden del documento (sección 8, Aplicación). Cada bloque que
# empieza con `# %%` se ejecuta por separado (botón **Run Cell** o `Shift + Enter`) y su resultado
# sale en la ventana interactiva. Ejecute las celdas de arriba hacia abajo: cada sección parte de
# lo que dejó la anterior (los datos integrados `d`).
# La celda "Guardar resultados" de cada sección escribe el Excel, las figuras y la lectura en
# outputs/. Al final, la última celda exporta todo al documento en LaTeX (carpeta documento/).

# %% Configuración
# Configuración
# Para qué: cargar las librerías y los módulos, ubicar la carpeta del proyecto y leer config.toml.
# SEDE = "" analiza toda la universidad; por ejemplo SEDE = "MANIZALES" analiza una sede.
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from extension_unal import base as lectura
from extension_unal import latex
from extension_unal import m0_datos as m0
from extension_unal import m1_capacidades as m1
from extension_unal import m2_redes as m2
from extension_unal import m3_supervivencia as m3
from extension_unal import m4_indicadores as m4
from extension_unal import m5_alerta as m5
from extension_unal import m6_series as m6
from extension_unal.base import cargar_config, escribir_excel, escribir_texto
from extension_unal.m0_datos import cargar_e_integrar

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 90)

SEDE = ""
RAIZ = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.toml").exists())
cfg = cargar_config(RAIZ / "config.toml", sede=SEDE)
print("Carpeta del proyecto:", RAIZ)
print("Análisis:", cfg.etiqueta)

# %% [markdown]
# ## 8.1 Datos: lectura e integración de Hermes, Quipu, RUP y alertas
#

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

# %% Datos nacionales para M5
# Datos nacionales para M5
# Para qué: con una sede, el modelo de M5 se entrena con todos los proyectos del país (más ejemplos)
# y se evalúa y aplica en los de la sede. Sin sede, son los mismos datos.
dm = cargar_e_integrar(cargar_config(RAIZ / "config.toml", sede="")) if SEDE else d

# %% [markdown]
# ## 8.2 a 8.4 Diccionario, análisis descriptivo y calidad de los datos (M0)
# Pregunta: ¿qué tan completos y coherentes son Hermes y Quipu entre sí?

# %% M0 · Paso 1. Preparar: estado resumido y concordancia de cada proyecto
# M0 · Paso 1. Preparar: estado resumido y concordancia de cada proyecto
# Para qué: resumir el estado de Hermes y clasificar si coincide con el de Quipu.
# Solo los proyectos establecidos tienen una regla de concordancia.
p = m0.preparar(d)
cruzados = p[p["origen"] == "Hermes y Quipu"]
display(cruzados["concordancia"].value_counts().rename("proyectos").to_frame())

# %% M0 · Paso 2. Cobertura del cruce (IC de Wilson)
# M0 · Paso 2. Cobertura del cruce (IC de Wilson)
# Para qué: medir qué porcentaje de proyectos de cada sistema encuentra su pareja en el otro.
cob = m0.cobertura(p, CONFIANZA)
display(m0.tabla_cobertura(cob))

# %% M0 · Paso 3. Concordancia de estados (kappa de Cohen)
# M0 · Paso 3. Concordancia de estados (kappa de Cohen)
# Para qué: medir el acuerdo entre sistemas sobre si el proyecto está liquidado, descontando el azar.
conc = m0.concordancia(p, CONFIANZA)
display(conc["estados_cruzados"])
display(m0.tabla_concordancia(conc))

# %% M0 · Paso 4. Discrepancias por sede (IC de Wilson y chi-cuadrado)
# M0 · Paso 4. Discrepancias por sede (IC de Wilson y chi-cuadrado)
# Para qué: comparar entre sedes el porcentaje de estado inconsistente, fecha de inicio distinta
# y director distinto, y probar si la sede se asocia con cada discrepancia.
disc = m0.discrepancias(p, CONFIANZA)
display(m0.tabla_discrepancias(disc))

# %% M0 · Paso 5. Problemas de registro
# M0 · Paso 5. Problemas de registro
# Para qué: contar errores de digitación o de configuración en cada sistema.
display(m0.problemas_registro(d, p))

# %% M0 · Paso 6. Muestra de auditoría (asignación de Neyman)
# M0 · Paso 6. Muestra de auditoría (asignación de Neyman)
# Para qué: calcular cuántos expedientes revisar por sede para estimar la tasa real de
# inconsistencia con el margen de error y la confianza de config.toml.
aud = m0.muestra_auditoria(p, MARGEN, CONFIANZA, cfg.semilla)
display(aud["plan_muestra_auditoria"])

# %% M0 · Paso 7. Diccionario de variables y análisis descriptivo (pauta 8 del Trabajo Final)
# M0 · Paso 7. Diccionario de variables y análisis descriptivo (pauta 8 del Trabajo Final)
# Para qué: documentar cada variable de análisis (origen, cálculo, escala, unidad, categorías) y
# describir la población de M3 a M5: medidas de resumen, asimetría, atípicos (Tukey), frecuencias,
# faltantes y correlaciones de Spearman. Se usa la mediana porque el valor es muy asimétrico.
display(m0.tabla_diccionario())
desc = m0.describir(m5.paso_datos(d)[0])
for k in ("numericas", "categoricas", "faltantes", "correlaciones"):
    display(desc[k])

# %% M0 · Guardar resultados
# M0 · Guardar resultados
# Para qué: escribir el Excel y la lectura en outputs/ (los mismos archivos que la ejecución completa).
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M0_calidad"
tablas, texto = m0.ejecutar(d, confianza=CONFIANZA, margen=MARGEN, semilla=cfg.semilla, carpeta=carpeta)
escribir_excel(tablas, carpeta / "M0_calidad.xlsx",
               f"M0 Integración y calidad - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m0.DESCRIPCIONES)
escribir_texto(texto, carpeta / "M0_lectura.txt")
print("Guardado en", carpeta, "\n")
print(texto)

# %% [markdown]
# ## 8.5 Capacidades: portafolio, clientes y especialización (M1)


# %% M1 · Paso 1. Bases
# M1 · Paso 1. Bases
# Para qué: proyectos Hermes establecidos desde 2018 con su valor en SMMLV del año de inicio,
# tipo de servicio y tipo de entidad; y contratos RUP con su segmento UNSPSC.
h, r = m1.paso_bases(d)
print(f"Hermes: {len(h)} proyectos. RUP: {r['id_contrato'].nunique()} contratos, {len(r)} pares contrato-segmento.")
display(h[["servicio", "tipo_entidad", "valor_smmlv"]].describe(include="all").T)

# %% M1 · Paso 2. Portafolio: qué se vende y cuánto vale
# M1 · Paso 2. Portafolio: qué se vende y cuánto vale
# Para qué: comparar la participación de cada tipo de servicio en número de proyectos y en valor.
port = m1.paso_portafolio(h)
display(port)
m1.fig_portafolio(port)
plt.show()

# %% M1 · Paso 2b. ANOVA del valor por tipo de servicio
# M1 · Paso 2b. ANOVA del valor por tipo de servicio
# Para qué: probar si el valor típico de un proyecto cambia con el tipo de servicio (Diseño de
# Experimentos). Se validan los supuestos; si las varianzas difieren se usan Welch y Games-Howell.
anova, comparaciones = m1.paso_anova_valor(h)
display(anova)
display(comparaciones.head(15))

# %% M1 · Paso 3. Clientes: tipo de entidad
# M1 · Paso 3. Clientes: tipo de entidad
# Para qué: ver qué tipo de entidad aporta el valor y qué servicios le compra a la universidad.
display(m1.paso_clientes(h))

# %% M1 · Paso 4. Concentración del valor (Gini con bootstrap, HHI, curva de Lorenz)
# M1 · Paso 4. Concentración del valor (Gini con bootstrap, HHI, curva de Lorenz)
# Para qué: medir si el valor depende de pocas entidades o de pocos directores.
conc, ent, dire = m1.paso_concentracion(h)
display(conc)
m1.fig_lorenz(ent, dire, conc)
plt.show()

# %% M1 · Paso 5. Entidades y directores principales
# M1 · Paso 5. Entidades y directores principales
# Para qué: identificar los clientes de mayor valor y la capacidad de los directores (con código).
top_ent, info_ent = m1.paso_entidades(h)
print(info_ent)
display(top_ent)
top_dir, info_dir = m1.paso_directores(h)
print(info_dir)
display(top_dir)

# %% M1 · Paso 6. Especialización: chi-cuadrado y análisis de correspondencias
# M1 · Paso 6. Especialización: chi-cuadrado y análisis de correspondencias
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

# %% M1 · Paso 6b. Grupos de facultades por su perfil (k-medias)
# M1 · Paso 6b. Grupos de facultades por su perfil (k-medias)
# Para qué: agrupar las facultades que venden servicios parecidos (Aprendizaje Automático), con la
# métrica chi-cuadrado del análisis de correspondencias; el número de grupos se elige por silueta.
if ca is not None and len(t) >= 5:
    grupos = m1.grupos_facultades(t)
    print(grupos.attrs)
    display(grupos)

# %% M1 · Guardar resultados
# M1 · Guardar resultados
# Para qué: escribir el Excel, las figuras y la lectura en outputs/ (los mismos archivos que la
# ejecución completa).
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M1_capacidades"
res = m1.ejecutar(d, carpeta)
escribir_excel(res.tablas, carpeta / "M1_capacidades.xlsx",
               f"M1 Capacidades - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m1.DESCRIPCIONES)
escribir_texto(res.lectura, carpeta / "M1_lectura.txt")
print("Guardado en", carpeta, "\n")
print(res.lectura)

# %% [markdown]
# ## 8.6 Redes de colaboración (M2)
# Red bipartita director - entidad contratante (proyectos desde 2018 con director y entidad).

# %% M2 · Paso 1. Construcción de la red y estructura
# M2 · Paso 1. Construcción de la red y estructura
# Para qué: unir cada director con las entidades con las que ha trabajado (peso = proyectos y
# valor) y describir el tamaño, la densidad, los componentes y los grados.
h, e, G = m2.paso_red(d)
gc = m2.componente_principal(G)
display(pd.DataFrame(m2.paso_estructura(G, gc), columns=["medida", "valor"]))
m2.fig_grados(G)
plt.show()

# %% M2 · Paso 2. Centralidad (intermediación)
# M2 · Paso 2. Centralidad (intermediación)
# Para qué: encontrar a los actores que conectan grupos que de otro modo quedarían separados.
cen = m2.paso_centralidad(G, gc)
display(cen[cen["tipo"] == "entidad"].head(10))
display(cen[cen["tipo"] == "director"].head(10))

# %% M2 · Paso 3. Comunidades (Louvain) y prueba frente a redes al azar
# M2 · Paso 3. Comunidades (Louvain) y prueba frente a redes al azar
# Para qué: agrupar directores y entidades que trabajan más entre sí, y comprobar que esa
# estructura no se explica solo por cuántas relaciones tiene cada actor (tarda unos segundos).
comunidades, com, q = m2.paso_comunidades(gc, e)
prueba = m2.prueba_modularidad(gc)
print(f"Q con pesos = {q:.3f}")
print({k: round(v, 3) for k, v in prueba.items()})
display(comunidades.head(10))
m2.fig_red(gc, com)
plt.show()

# %% M2 · Paso 4. Unidades que comparten clientes
# M2 · Paso 4. Unidades que comparten clientes
# Para qué: ver qué facultades contratan con las mismas entidades (Jaccard) y podrían coordinarse.
fac_t, F = m2.paso_facultades(h)
display(fac_t)
m2.fig_facultades(F)
plt.show()

# %% M2 · Paso 4b. Grupos de facultades por clientes compartidos (jerárquico)
# M2 · Paso 4b. Grupos de facultades por clientes compartidos (jerárquico)
# Para qué: contrastar las comunidades de Louvain con un método del curso de Aprendizaje Automático:
# agrupamiento aglomerativo con distancia 1 - Jaccard; el número de grupos se elige por silueta.
grupos_cli, arbol = m2.grupos_por_clientes(h)
if grupos_cli is not None:
    print(grupos_cli.attrs)
    display(grupos_cli)
    m2.fig_dendrograma(arbol, grupos_cli.attrs["k"])
    plt.show()

# %% M2 · Paso 5. Fragilidad
# M2 · Paso 5. Fragilidad
# Para qué: medir cuánto valor queda en entidades sin ningún director conocido si se retiran los
# directores de mayor valor, frente a retiros al azar.
frag = m2.paso_fragilidad(e)
display(frag)
m2.fig_fragilidad(frag)
plt.show()

# %% M2 · Guardar resultados
# M2 · Guardar resultados
# Para qué: escribir el Excel, las figuras y la lectura en outputs/ (los mismos archivos que la
# ejecución completa).
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M2_redes"
res = m2.ejecutar(d, carpeta)
escribir_excel(res.tablas, carpeta / "M2_redes.xlsx",
               f"M2 Redes - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m2.DESCRIPCIONES)
escribir_texto(res.lectura, carpeta / "M2_lectura.txt")
print("Guardado en", carpeta, "\n")
print(res.lectura)

# %% [markdown]
# ## 8.7 Tiempo hasta la liquidación: análisis de supervivencia (M3)
# Pregunta: ¿cuánto tarda un proyecto en liquidarse después de terminar su ejecución, y qué lo

# %% M3 · Paso 1. Población, tiempo y censura
# M3 · Paso 1. Población, tiempo y censura
# Para qué: elegir los proyectos establecidos que terminaron ejecución desde 2018 y calcular
# los días hasta la liquidación. Los no liquidados al corte son censurados (evento = 0):
# se sabe que llevan al menos esos días abiertos.
df, pob = m3.construir_poblacion(d)
display(pob)
display(df.groupby("evento")["dias"].describe().rename(index={0: "censurado", 1: "liquidado"}))

# %% M3 · Paso 2. Curva de Kaplan-Meier total
# M3 · Paso 2. Curva de Kaplan-Meier total
# Para qué: estimar el porcentaje liquidado en cada momento usando también a los censurados.
curvas = m3.paso_curvas(df)
display(curvas[curvas["variable"] == "Total"])
m3.fig_curvas(df, None, "Liquidación acumulada (Kaplan-Meier)")
plt.show()

# %% M3 · Paso 3. Cumplimiento del plazo normativo (IC de Wilson)
# M3 · Paso 3. Cumplimiento del plazo normativo (IC de Wilson)
# Para qué: proporción liquidada dentro del plazo (60 o 180 días según modalidad), solo entre
# proyectos cuyo plazo ya venció.
display(m3.paso_plazo(df, d.fecha_corte))

# %% M3 · Paso 4. Comparación entre grupos (log-rank)
# M3 · Paso 4. Comparación entre grupos (log-rank)
# Para qué: ver si las curvas difieren por modalidad, sede o facultad, valor, duración y origen.
display(curvas[curvas["variable"] != "Total"])
for grupo, titulo in m3.GRAFICOS_KM[1:]:
    if df[grupo].nunique() > 1:
        m3.fig_curvas(df, grupo, titulo)
        plt.show()
display(m3.logrank(df, m3.VARIABLES_LOGRANK))

# %% M3 · Paso 4b. Tiempo medio restringido y log-rank estratificada
# M3 · Paso 4b. Tiempo medio restringido y log-rank estratificada
# Para qué: cuando las curvas se cruzan, el RMST (días promedio sin liquidar a 12 y 24 meses)
# resume mejor las diferencias; la log-rank estratificada por modalidad dice si una diferencia
# se explica por la mezcla de modalidades.
display(m3.paso_rmst(df))
display(m3.paso_logrank_estratificado(df))
display(m3.cruce_modalidad_plazo(df))

# %% M3 · Paso 5. Modelo multivariable: Cox y, si no cumple su supuesto, AFT
# M3 · Paso 5. Modelo multivariable: Cox y, si no cumple su supuesto, AFT
# Para qué: medir el efecto de cada factor manteniendo los demás constantes.
# Primero se prueba el supuesto de riesgos proporcionales de Cox (residuos de Schoenfeld);
# si no se cumple, se usa un modelo de tiempo de falla acelerado (AFT), elegido por AIC.
modelo = m3.paso_modelo(df)
display(modelo.supuestos)
print(f"Modelo usado: {modelo.tipo}. Índice de concordancia C = {modelo.concordancia:.2f}")

# %% M3 · Paso 6. Efecto de cada factor
# M3 · Paso 6. Efecto de cada factor
# Para qué: leer las razones de tiempo (TR): TR > 1 tarda más que la referencia; TR < 1 tarda menos.
display(modelo.tabla)
m3.fig_modelo(modelo.tabla, modelo.tipo)
plt.show()

# %% M3 · Paso 7. Robustez y sensibilidad
# M3 · Paso 7. Robustez y sensibilidad
# Para qué: (a) IC que reconocen que los proyectos de un director no son independientes
# (Cox robusto y bootstrap por director del AFT); (b) el modelo sin los proyectos sin valor;
# (c) diagnóstico de la log-logística; (d) evento de Hermes frente a Quipu y exclusiones.
display(m3.robustez_director(df, modelo.X, modelo.mapa, modelo.tabla, modelo.tipo))
sin_valor, sens_valor = m3.paso_sin_valor(df, modelo.tabla, modelo.tipo)
display(sin_valor); display(sens_valor)
m3.fig_loglogistica(df)
plt.show()
display(m3.paso_evento(df))
for t in m3.paso_exclusiones(df, pob):
    display(t)

# %% M3 · Guardar resultados
# M3 · Guardar resultados
# Para qué: escribir el Excel, las 4 figuras y la lectura en outputs/ (los mismos archivos que la
# ejecución completa; vuelve a calcular todo, por eso tarda unos segundos).
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M3_supervivencia"
r = m3.ejecutar(d, carpeta)
escribir_excel(r.tablas, carpeta / "M3_supervivencia.xlsx",
               f"M3 Supervivencia - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m3.DESCRIPCIONES)
escribir_texto(r.lectura, carpeta / "M3_lectura.txt")
print("Guardado en", carpeta, "\n")
print(r.lectura)

# %% [markdown]
# ## 8.8 Indicadores por actor ajustados por tipo de proyecto (M4)
# Pregunta: ¿qué actores liquidan sus proyectos a tiempo más o menos de lo que se esperaría,

# %% M4 · Paso 1. Población, actores e indicadores
# M4 · Paso 1. Población, actores e indicadores
# Para qué: tomar la población de M3, asignar a cada proyecto su sede, facultad, director
# (con código) y entidad, y calcular los dos indicadores (1 = liquidado a tiempo).
df, conteo, llave = m4.paso_poblacion(d)
display(conteo)
print("Actores con al menos", m4.N_MIN, "proyectos en el indicador principal:")
base = df[df["base_liquidacion_plazo"]]
for nivel in m4.niveles_activos(d):
    n = base.groupby(nivel).size()
    print(f"  {m4.NIVELES[nivel]}: {(n >= m4.N_MIN).sum()} de {len(n)}")

# %% M4 · Paso 2. Ajuste por tipo de proyecto (regresión logística)
# M4 · Paso 2. Ajuste por tipo de proyecto (regresión logística)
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

# %% M4 · Paso 3. Observado / esperado y gráfico de embudo por nivel
# M4 · Paso 3. Observado / esperado y gráfico de embudo por nivel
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

# %% M4 · Paso 4. Tablas por nivel
# M4 · Paso 4. Tablas por nivel
# Para qué: ver, para cada actor clasificable, observado (IC de Wilson), esperado, O/E (IC 95 %),
# tasa ajustada y clase. Cambie NIVEL para ver otro: "sede", "facultad", "director" o "entidad".
NIVEL = "facultad"
display(m4.tabla_salida(resultados[NIVEL][0]))

# %% M4 · Paso 5. Semáforo de liquidación por actor
# M4 · Paso 5. Semáforo de liquidación por actor
# Para qué: ver en qué categoría del semáforo terminan liquidándose los proyectos de cada sede y facultad.
display(m4.paso_semaforo_actor(df, d))

# %% M4 · Guardar resultados
# M4 · Guardar resultados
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

# %% [markdown]
# ## 8.9 Alerta temprana del semáforo de liquidación (M5)
# Para cada proyecto se pronostica el tiempo hasta la liquidación (modelo de supervivencia) y se
# traduce a las categorías de la Matriz de Seguimiento (instrumento propio), contando desde el plazo normativo

# %% M5 · Paso 1. Datos: tiempo hasta liquidar, censura y partición temporal
# M5 · Paso 1. Datos: tiempo hasta liquidar, censura y partición temporal
# Para qué: tiempo = FECHA FIN PROCESO LIQUIDACION - FECHA FIN EJECUCION (los no liquidados quedan
# censurados). Entrenamiento: lo que se sabía el 1-ene-2023; prueba: proyectos que terminaron después.
b, datos = m5.paso_datos(dm)
display(datos)

# %% M5 · Paso 2. Selección de variables con validación interna (sin tocar la prueba)
# M5 · Paso 2. Selección de variables con validación interna (sin tocar la prueba)
# Para qué: elegir el conjunto de variables que mejor pronostica años posteriores (índice C).
seleccion, conjunto = m5.paso_seleccion(b)
display(seleccion)
print("Conjunto elegido:", conjunto)
display(seleccion.attrs["eleccion"])      # modelo final elegido aquí, sin mirar la prueba
print("Modelo final:", seleccion.attrs["elegido_tipo"])

# %% M5 · Paso 3. Modelos y desempeño en la prueba
# M5 · Paso 3. Modelos y desempeño en la prueba
# Para qué: medir una sola vez en la prueba el desempeño del modelo ya elegido (índice C con IC
# bootstrap) y de la referencia; la prueba no cambia la elección. Luego, la posible fuga de
# información de prórrogas y adiciones.
ev = m5.paso_modelos(b, conjunto, dm.fecha_corte, seleccion.attrs["elegido_tipo"])
display(ev.desempeno)
print("Final:", ev.elegido)
display(m5.paso_fuga(dm, b, ev))

# %% M5 · Paso 4. ¿Acierta el pronóstico? Momentos y categorías del semáforo
# M5 · Paso 4. ¿Acierta el pronóstico? Momentos y categorías del semáforo
# Para qué: comparar lo pronosticado con lo observado al vencer el plazo, a los 6 y a los 15 meses
# de vencido, y la distribución por categoría del semáforo.
display(ev.momentos)
display(ev.categorias)
m5.fig_categorias(ev)
plt.show()
m5.fig_momentos(ev)
plt.show()

# %% M5 · Paso 5. Qué hace tardar más
# M5 · Paso 5. Qué hace tardar más
# Para qué: razones de tiempo del modelo final (TR > 1 = tarda más) e importancia por permutación.
imp = m5.paso_importancia(b, ev)
display(imp)
m5.fig_importancia(imp)
plt.show()

# %% M5 · Paso 6. Sensibilidad: ¿aportan las alertas de Hermes?
# M5 · Paso 6. Sensibilidad: ¿aportan las alertas de Hermes?
# Para qué: comparar el índice C del modelo al inicio con el mismo modelo más el número de alertas
# durante la ejecución (proyectos que terminaron desde julio de 2022).
display(m5.paso_alertas(dm, b, conjunto))

# %% M5 · Paso 7. Pronóstico de los proyectos vigentes
# M5 · Paso 7. Pronóstico de los proyectos vigentes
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

# %% M5 · Guardar resultados
# M5 · Guardar resultados
# Para qué: escribir el Excel, las figuras, la lectura y la lista completa en outputs/.
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M5_alerta"
res = m5.ejecutar(d, carpeta, dm if SEDE else None)
escribir_excel(res.tablas, carpeta / "M5_alerta.xlsx",
               f"M5 Alerta temprana - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m5.DESCRIPCIONES)
escribir_texto(res.lectura, carpeta / "M5_lectura.txt")
res.vigentes.to_csv(carpeta / "M5_pronostico_proyectos_vigentes.csv", index=False, encoding="utf-8-sig")
print("Guardado en", carpeta, "\n")
print(res.lectura)

# %% [markdown]
# ## 8.10 Serie de tiempo del valor ejecutado mensual (M6)
# Metodología Box-Jenkins con análisis de intervención (aislamiento de 2020).

# %% M6 · Paso 1. Construcción de la serie
# M6 · Paso 1. Construcción de la serie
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

# %% M6 · Paso 2. Transformación, tendencia y estacionalidad
# M6 · Paso 2. Transformación, tendencia y estacionalidad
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

# %% M6 · Paso 3. Identificación Box-Jenkins
# M6 · Paso 3. Identificación Box-Jenkins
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

# %% M6 · Paso 4. Validación fuera de muestra
# M6 · Paso 4. Validación fuera de muestra
# Para qué: estimar sin el último año, pronosticarlo y comparar el error con dos referencias
# (ingenuo estacional y Holt-Winters).
val = m6.paso_validacion(sr, desc, ident)
display(val.comparacion)

# %% M6 · Paso 5. Modelo final y validación de supuestos
# M6 · Paso 5. Modelo final y validación de supuestos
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

# %% M6 · Paso 6. Año típico y pronóstico
# M6 · Paso 6. Año típico y pronóstico
# Para qué: valor esperado en cada mes de un año sin pandemia, y pronóstico del próximo año
# con intervalos de 80 % y 95 %.
perfil = m6.paso_perfil_anual(sr, desc, ident, final)
if perfil is not None:
    display(perfil)
pron = m6.paso_pronostico(sr, desc, ident, final)
display(pron.round(1))
m6.fig_pronostico(sr.y, val, pron)
plt.show()

# %% M6 · Paso 7. Robustez de la intervención y del pronóstico
# M6 · Paso 7. Robustez de la intervención y del pronóstico
# Para qué: (a) efecto de la intervención en todos los candidatos válidos; (b) función de
# transferencia con decaimiento frente al escalón; (c) origen móvil y Diebold-Mariano frente a
# Holt-Winters; (d) meses atípicos; (e) intervalos de pronóstico por bootstrap.
display(m6.paso_candidatos_intervencion(sr, desc, ident))
tf, tf_info = m6.paso_transferencia(sr, desc, ident); display(tf); print(tf_info)
porh, dm6 = m6.paso_origen_movil(sr, desc, ident); display(porh); display(dm6)
ao, ao_diag, ao_info = m6.paso_atipicos(sr, desc, ident, final); display(ao); display(ao_diag); print(ao_info)
display(m6.pronostico_bootstrap(sr, desc, ident, final).round(1))

# %% M6 · Guardar resultados
# M6 · Guardar resultados
# Para qué: escribir el Excel, las figuras y la lectura en outputs/ (los mismos archivos que la
# ejecución completa), con los pasos ya calculados arriba.
carpeta = cfg.salidas / f"{d.fecha_corte:%Y%m%d}_{cfg.etiqueta}" / "M6_series"
r = m6.ejecutar(d, carpeta, sr, desc, ident, val, final)   # reutiliza los pasos ya calculados
escribir_excel(r.tablas, carpeta / "M6_series.xlsx",
               f"M6 Series de tiempo - {cfg.etiqueta} - corte {d.fecha_corte.date()}", m6.DESCRIPCIONES)
escribir_texto(r.lectura, carpeta / "M6_lectura.txt")
print("Guardado en", carpeta, "\n")
print(r.lectura)

# %% [markdown]
# ## Documento en LaTeX
# Para qué: copiar las figuras (300 ppp), las tablas editadas y las cifras del último análisis a la
# carpeta documento/, que main.tex incluye. Después: subir la carpeta documento/ a Overleaf, o
# compilar con latexmk (pdfLaTeX + biber).

# %% Exportar al documento
# Exportar al documento
latex.main([])      # nacional más reciente y, si existe, Manizales para el anexo
print("Listo: documento/generado y documento/figuras actualizados.")
