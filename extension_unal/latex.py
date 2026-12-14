"""Exporta los resultados al documento en LaTeX (carpeta documento/).

Uso (después de python -m extension_unal):
    python -m extension_unal.latex                   # usa la carpeta de resultados más reciente
    python -m extension_unal.latex --resultados outputs/20261104_NACIONAL

Para qué: que el documento (documento/main.tex) tome las cifras, tablas y figuras del último
análisis sin copiarlas a mano. Escribe:
  documento/figuras/<módulo>_<n>_<nombre>.png    figuras a 300 ppp, con nombre claro
  documento/generado/cifras.tex                   \\cifra{clave}: cifras clave para el texto
  documento/generado/datos.tex                    proyectos por sistema, diccionario y descriptivo
  documento/generado/M0.tex ... M6.tex            por módulo: lectura (interpretación), tablas
                                                  editadas (booktabs, formato colombiano) y figuras
                                                  con \\label{fig:M3_1}, \\label{tab:M3_curvas}, ...
main.tex los incluye con \\input. Las carpetas figuras/ y generado/ tienen datos institucionales
agregados: no se versionan (.gitignore); se suben a Overleaf junto con main.tex y referencias.bib.
Compila con pdfLaTeX o LuaLaTeX y biber (Overleaf: Menú > Compiler).
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


RAIZ = Path(__file__).resolve().parents[1]          # carpeta del proyecto
DESTINO = RAIZ / "documento"

# ----------------------------------------------------------------------------
# Catálogo: qué figura y qué tabla va en cada sección, con su título y su nota
# ----------------------------------------------------------------------------

MODULOS = [
    ("M0_calidad", "M0", "Integración y calidad de los datos"),
    ("M1_capacidades", "M1", "Capacidades: portafolio, clientes y especialización"),
    ("M2_redes", "M2", "Redes de colaboración entre directores y entidades"),
    ("M3_supervivencia", "M3", "Tiempo hasta la liquidación (análisis de supervivencia)"),
    ("M4_indicadores", "M4", "Indicadores por actor ajustados por tipo de proyecto"),
    ("M5_alerta", "M5", "Alerta temprana: pronóstico del semáforo de liquidación"),
    ("M6_series", "M6", "Serie de tiempo del valor ejecutado mensual"),
]

FIGURAS = {
    "M0_calidad/1_valor_y_duracion.png": ("Distribución del valor y de la duración de los proyectos establecidos",
        "Histogramas en escala logarítmica: el valor es muy asimétrico, por eso se resume con la mediana."),
    "M0_calidad/2_tiempo_hasta_liquidar.png": ("Tiempo hasta la liquidación de los proyectos liquidados",
        "Solo liquidados: subestima el tiempo real porque omite los que siguen abiertos (ver M3)."),
    "M1_capacidades/1_portafolio.png": ("Portafolio de servicios: participación en proyectos y en valor",
        "Valor en salarios mínimos del año de inicio (SMMLV)."),
    "M1_capacidades/2_lorenz.png": ("Curvas de Lorenz del valor entre entidades y entre directores",
        "Cuanto más se aleja la curva de la diagonal, mayor la concentración (índice de Gini)."),
    "M1_capacidades/3_correspondencias.png": ("Análisis de correspondencias: facultades y segmentos UNSPSC",
        "Facultades cercanas a un segmento lo contratan más de lo esperado por su tamaño."),
    "M2_redes/1_red_director_entidad.png": ("Red bipartita director-entidad y sus comunidades (Louvain)",
        "Cada color es una comunidad; el tamaño del nodo es su número de relaciones."),
    "M2_redes/2_grados.png": ("Distribución de grados de directores y entidades",
        "Cola larga: pocos actores concentran muchas relaciones."),
    "M2_redes/3_facultades_comparten.png": ("Facultades que comparten entidades contratantes (Jaccard)",
        "Índice de Jaccard entre los conjuntos de entidades de cada par de facultades."),
    "M2_redes/5_dendrograma_facultades.png": ("Agrupamiento jerárquico de las facultades por clientes compartidos",
        "Distancia 1 - Jaccard y enlace promedio; la línea roja marca el corte elegido por silueta."),
    "M2_redes/4_fragilidad.png": ("Fragilidad: valor que se conserva al retirar directores",
        "Retiro dirigido (de mayor valor) frente a retiro al azar con su intervalo."),
    "M3_supervivencia/1_liquidacion_total.png": ("Curva de Kaplan-Meier del tiempo hasta la liquidación",
        "Proporción liquidada según los días desde el fin de la ejecución; incluye censurados."),
    "M3_supervivencia/2_liquidacion_modalidad_g.png": ("Tiempo hasta la liquidación por modalidad",
        "Curvas de Kaplan-Meier; la prueba log-rank compara las modalidades."),
    "M3_supervivencia/3_liquidacion_unidad.png": ("Tiempo hasta la liquidación por sede o facultad",
        "Curvas de Kaplan-Meier por unidad."),
    "M3_supervivencia/4_modelo_factores.png": ("Razones de tiempo del modelo de tiempo de falla acelerado",
        "TR > 1: el factor alarga el tiempo hasta la liquidación; IC 95 %."),
    "M3_supervivencia/5_diagnostico_cox_snell.png": ("Diagnóstico del modelo: residuos de Cox-Snell",
        "Si el modelo ajusta, el riesgo acumulado de los residuos sigue la recta de 45 grados."),
    "M4_indicadores/1_embudo_sede.png": ("Gráfico de embudo por sede", "Razón observado/esperado con límites exactos del 95 % y 99,8 %."),
    "M4_indicadores/2_embudo_facultad.png": ("Gráfico de embudo por facultad", "Razón observado/esperado con límites exactos."),
    "M4_indicadores/3_embudo_director.png": ("Gráfico de embudo por director (código)", "Razón observado/esperado con límites exactos."),
    "M4_indicadores/4_embudo_entidad.png": ("Gráfico de embudo por entidad contratante", "Razón observado/esperado con límites exactos."),
    "M5_alerta/1_categorias_pronostico_vs_observado.png": ("Categoría del semáforo al liquidar: pronóstico frente a lo observado",
        "Proyectos de la muestra de prueba (validación temporal)."),
    "M5_alerta/2_aciertos_por_momento.png": ("Discriminación y calibración en tres momentos del semáforo",
        "AUC, Brier y pendiente de calibración en la muestra de prueba."),
    "M5_alerta/3_factores.png": ("Razones de tiempo del modelo de pronóstico", "TR > 1: tarda más en liquidarse; IC 95 %."),
    "M5_alerta/4_importancia.png": ("Importancia de las variables por permutación", "Pérdida de índice C al permutar cada variable."),
    "M6_series/1_serie.png": ("Valor ejecutado mensual en pesos constantes", "Sombreado: aislamiento obligatorio de 2020 (intervención)."),
    "M6_series/7_media_varianza.png": ("Proporcionalidad entre media y dispersión",
        "Media y desviación estándar acumuladas en ventanas crecientes, en la serie original y en logaritmos."),
    "M6_series/8_subseries_por_periodo.png": ("Subseries por mes del año", "Línea roja: media de cada mes."),
    "M6_series/2_descomposicion.png": ("Descomposición STL de la serie en logaritmos", "Tendencia, estacionalidad y residuo."),
    "M6_series/3_fac_facp.png": ("Funciones de autocorrelación simple y parcial", "Serie que se modela, hasta el rezago 48."),
    "M6_series/4_diagnostico_residuos.png": ("Residuos del modelo final", "Serie de residuos, FAC y gráfico cuantil-cuantil normal."),
    "M6_series/9_validacion_supuestos.png": ("Validación de supuestos de los residuos",
        "Histograma con curva normal, residuo contra residuo rezagado, carta CUSUMSQ y observado contra ajustado."),
    "M6_series/5_pronostico.png": ("Validación y pronóstico a 12 meses", "Intervalos de predicción de 80 % y 95 %."),
    "M6_series/6_valor_por_sede.png": ("Valor ejecutado mensual por sede", "Escala propia por sede."),
}

# (archivo, hoja, título, nota, filas máximas, columnas o None)
TABLAS = {
    "M0": [("M0_calidad.xlsx", "cobertura", "Cobertura del cruce Hermes-Quipu por sede",
            "Porcentaje con IC 95 % de Wilson.", 15, None),
           ("M0_calidad.xlsx", "concordancia", "Concordancia de estados entre Hermes y Quipu por sede",
            "Kappa de Cohen con IC 95 %.", 15, None),
           ("M0_calidad.xlsx", "discrepancias", "Discrepancias entre sistemas por sede",
            "Porcentaje con IC 95 %; la última fila es la prueba chi-cuadrado de asociación con la sede.", 15, None)],
    "M1": [("M1_capacidades.xlsx", "portafolio", "Portafolio de servicios de extensión", "Valor en SMMLV del año de inicio.", 12, None),
           ("M1_capacidades.xlsx", "anova_valor", "ANOVA del logaritmo del valor por tipo de servicio y validación de supuestos",
            "Si Levene rechaza varianzas iguales, la decisión se toma con el ANOVA de Welch; Kruskal-Wallis la confirma sin suponer normalidad.",
            6, ["prueba", "estadistico", "p_valor", "lectura"]),
           ("M1_capacidades.xlsx", "grupos_facultades", "Grupos de facultades por su perfil de contratos (k-medias)",
            "Perfiles con la métrica chi-cuadrado; número de grupos por el coeficiente de silueta.", 20,
            ["unidad", "grupo", "contratos"]),
           ("M1_capacidades.xlsx", "concentracion", "Concentración del valor (Gini y HHI)",
            "Gini con IC 95 % por bootstrap; HHI > 1.800 es altamente concentrado (Merger Guidelines de 2023, guía 1).", 6, None)],
    "M2": [("M2_redes.xlsx", "estructura", "Estructura de la red director-entidad", "", 25, None),
           ("M2_redes.xlsx", "grupos_por_clientes", "Grupos de facultades por clientes compartidos (jerárquico)",
            "Distancia 1 - Jaccard, enlace promedio; facultades con al menos 10 entidades.", 25, None),
           ("M2_redes.xlsx", "fragilidad", "Fragilidad de la red al retirar directores", "Retiro dirigido frente a retiro al azar.", 12, None)],
    "M3": [("M3_supervivencia.xlsx", "poblacion", "Población del análisis de supervivencia", "", 12, None),
           ("M3_supervivencia.xlsx", "curvas", "Tiempo hasta la liquidación por grupo (Kaplan-Meier)",
            "Mediana en días con IC 95 % y proporción liquidada a 6, 12 y 24 meses.", 25, None),
           ("M3_supervivencia.xlsx", "plazo", "Liquidación dentro del plazo normativo", "IC 95 % de Wilson.", 25, None),
           ("M3_supervivencia.xlsx", "logrank", "Pruebas log-rank entre grupos", "", 10, None),
           ("M3_supervivencia.xlsx", "modelo", "Modelo de tiempo de falla acelerado: razones de tiempo", "", 25,
            ["variable", "categoria", "razon_de_tiempo", "ic95_inf", "ic95_sup", "p_valor"])],
    "M4": [("M4_indicadores.xlsx", "sedes", "Indicadores por sede ajustados por tipo de proyecto",
            "O/E con IC 95 %; clasificación con la distribución exacta (Poisson-binomial).", 20,
            ["indicador", "actor", "proyectos", "observado_IC95", "esperado_%", "O/E_IC95", "clasificacion"])],
    "M5": [("M5_alerta.xlsx", "seleccion_variables", "Selección de variables (validación interna)", "Índice C.", 8, None),
           ("M5_alerta.xlsx", "desempeno", "Desempeño en la muestra de prueba", "Índice C con IC 95 % por bootstrap.", 6, None),
           ("M5_alerta.xlsx", "momentos", "Discriminación y calibración en tres momentos del semáforo", "", 12, None)],
    "M6": [("M6_series.xlsx", "raiz_unitaria", "Pruebas de raíz unitaria y de estacionariedad",
            "ADF y Phillips-Perron al 1 % (H0: raíz unitaria); KPSS al 5 % (H0: estacionaria).", 15,
            ["serie", "prueba", "estadistico", "p_valor", "conclusion"]),
           ("M6_series.xlsx", "identificacion", "Ruta de identificación Box-Jenkins", "", 6, None),
           ("M6_series.xlsx", "coeficientes", "Coeficientes del modelo final",
            "Escala logarítmica; errores estándar robustos.", 25,
            ["parametro", "estimacion", "error_estandar", "p_valor", "ic95_inf", "ic95_sup"]),
           ("M6_series.xlsx", "diagnostico", "Validación de supuestos de los residuos", "", 12,
            ["supuesto", "prueba", "estadistico", "p_valor", "cumple_supuesto"]),
           ("M6_series.xlsx", "validacion", "Error de pronóstico del último año frente a modelos de referencia", "", 5, None),
           ("M6_series.xlsx", "pronostico", "Pronóstico de los próximos 12 meses", "Millones de pesos constantes.", 13, None)],
}


# ----------------------------------------------------------------------------
# Números en formato colombiano
# ----------------------------------------------------------------------------

def num(x, dec: int | None = None) -> str:
    """Número con punto de miles y coma decimal (24.394; 0,79)."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    if isinstance(x, str):
        return x
    if dec is None:
        ax = abs(float(x))
        dec = 0 if float(x).is_integer() or ax >= 100 else (1 if ax >= 10 else (3 if ax < 1 else 2))
    s = f"{float(x):,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


_NUM = re.compile(r"(?<![\w.,])(-?\d+(?:[.,]\d+)+)(?![\w])")


def a_espanol(texto: str) -> str:
    """Convierte números escritos en inglés (14,466; 0.79) al formato colombiano (14.466; 0,79).
    Ya en español se dejan: coma con 1-2 decimales (1,20) y punto seguido de 3 cifras con parte
    entera distinta de cero (24.394, como lo escribe M6)."""
    def cambiar(m):
        t = m.group(1)
        if re.fullmatch(r"-?[1-9]\d{0,2}(,\d{3})+(\.\d+)?", t):              # 14,466 o 1,886,379.5 (no 0,639)
            return t.replace(",", "§").replace(".", ",").replace("§", ".")
        if re.fullmatch(r"-?[1-9]\d{0,2}(\.\d{3})+", t):                     # 24.394: ya en español
            return t
        if re.fullmatch(r"-?\d+\.\d+", t):                                   # 0.79, 9.5
            return t.replace(".", ",")
        return t
    return _NUM.sub(cambiar, texto)


# ----------------------------------------------------------------------------
# Cifras para los textos del autor
# ----------------------------------------------------------------------------

def _hoja(carpeta: Path, modulo: str, archivo: str, hoja: str) -> pd.DataFrame | None:
    ruta = carpeta / modulo / archivo
    try:
        return pd.read_excel(ruta, sheet_name=hoja)
    except Exception:
        return None


def cifras(carpeta: Path) -> dict[str, str]:
    """Cifras clave del último análisis, para escribir {{clave}} en los textos."""
    c: dict[str, str] = {"corte": carpeta.name.split("_")[0]}
    c["corte"] = f"{c['corte'][6:8]}/{c['corte'][4:6]}/{c['corte'][:4]}" if len(c["corte"]) == 8 else c["corte"]
    ind = _hoja(carpeta, "M0_calidad", "M0_calidad.xlsx", "indicadores_clave")
    if ind is not None:
        v = dict(zip(ind.iloc[:, 0].astype(str), ind.iloc[:, 1].astype(str), strict=False))
        claves = {"n_hermes": "Proyectos en Hermes", "n_establecidos": "... establecidos", "n_formulacion": "... en formulación",
                  "n_no_vigentes": "... no vigentes", "n_quipu": "Proyectos en Quipu", "n_ambos": "Proyectos en ambos",
                  "cobertura_quipu": "Quipu de extensión con pareja", "cobertura_hermes": "Hermes establecidos con código",
                  "kappa": "Kappa de Cohen"}
        for k, empieza in claves.items():
            m = next((val for nom, val in v.items() if nom.strip().startswith(empieza.strip(". ")) or nom.strip().startswith(empieza)), None)
            if m is not None:
                c[k] = a_espanol(m)
    pob = _hoja(carpeta, "M3_supervivencia", "M3_supervivencia.xlsx", "poblacion")
    if pob is not None:
        p = dict(zip(pob["paso"], pob["proyectos"], strict=False))
        c["m3_n"] = num(p.get("Sin fechas inconsistentes (liquidación antes del fin)"))
        c["m3_liquidados"] = num(p.get("Liquidados (evento)"))
        c["m3_censurados"] = num(p.get("No liquidados al corte (censurados)"))
    cur = _hoja(carpeta, "M3_supervivencia", "M3_supervivencia.xlsx", "curvas")
    if cur is not None:
        t = cur.iloc[0]
        c["m3_mediana"] = f"{num(t['mediana_dias'])} días (IC 95 %: {t['mediana_ic95']})"
        c["m3_liq_12m"] = f"{num(t['liquidado_12m_%'], 0)} %"
        c["m3_liq_24m"] = f"{num(t['liquidado_24m_%'], 0)} %"
    pl = _hoja(carpeta, "M3_supervivencia", "M3_supervivencia.xlsx", "plazo")
    if pl is not None:
        c["cumplimiento"] = a_espanol(str(pl.iloc[0]["a_tiempo_IC95"]))
        c["n_plazo"] = num(pl.iloc[0]["proyectos_con_plazo_vencido"])
    res = _hoja(carpeta, "M4_indicadores", "M4_indicadores.xlsx", "resumen")
    if res is not None and len(res) > 1:
        c["antes_alerta_alta"] = a_espanol(str(res.iloc[1, 3]))
    con = _hoja(carpeta, "M1_capacidades", "M1_capacidades.xlsx", "concentracion")
    if con is not None:
        c["gini_entidades"] = num(con.iloc[0]["gini"], 2)
        c["hhi_entidades"] = num(con.iloc[0]["HHI"], 0)
        c["gini_directores"] = num(con.iloc[1]["gini"], 2)
    fr = _hoja(carpeta, "M2_redes", "M2_redes.xlsx", "fragilidad")
    if fr is not None:
        f10 = fr[fr.iloc[:, 0] == 10]
        if len(f10):
            c["fragilidad_10_dirigido"] = f"{num(100 - f10.iloc[0, 2], 1)} %"
            c["fragilidad_10_azar"] = f"{num(100 - f10.iloc[0, 3], 1)} %"
    de = _hoja(carpeta, "M5_alerta", "M5_alerta.xlsx", "desempeno")
    if de is not None:
        el = de[de["elegido"].astype(str) == "Sí"]
        el = el.iloc[0] if len(el) else de.iloc[0]
        c["m5_modelo"] = str(el["modelo"])
        c["m5_C"] = f"{num(el['indice_C'], 2)} (IC 95 %: {a_espanol(str(el['C_IC95']))})"
    mo = _hoja(carpeta, "M5_alerta", "M5_alerta.xlsx", "momentos")
    if mo is not None and de is not None:
        aft = mo[mo["modelo"] == c.get("m5_modelo")]
        if len(aft):
            c["m5_auc"] = " / ".join(num(a, 2) for a in aft["AUC"])
            c["m5_pendientes"] = " / ".join(num(a, 2) for a in aft["pendiente_calibracion"])
    prep = _hoja(carpeta, "M6_series", "M6_series.xlsx", "preparacion")
    if prep is not None:
        v = dict(zip(prep["elemento"], prep["valor"], strict=False))
        c["m6_modelo"] = str(v.get("Modelo final", ""))
        c["m6_periodo"] = str(v.get("Periodo", ""))
    val = _hoja(carpeta, "M6_series", "M6_series.xlsx", "validacion")
    if val is not None:
        c["m6_mape"] = f"{num(val.iloc[0]['MAPE_%'], 1)} %"
        c["m6_mape_ingenuo"] = f"{num(val.iloc[1]['MAPE_%'], 1)} %"
        c["m6_mape_hw"] = f"{num(val.iloc[2]['MAPE_%'], 1)} %"
    co = _hoja(carpeta, "M6_series", "M6_series.xlsx", "coeficientes")
    if co is not None:
        pa = co[co["parametro"] == "pandemia (intervención)"]
        if len(pa):
            import math
            b, p = float(pa.iloc[0]["estimacion"]), float(pa.iloc[0]["p_valor"])
            c["m6_pandemia"] = f"{num((math.exp(b) - 1) * 100, 0)} % (p = {num(p, 3)})"
    pr = _hoja(carpeta, "M6_series", "M6_series.xlsx", "pronostico")
    serie = _hoja(carpeta, "M6_series", "M6_series.xlsx", "serie")
    if pr is not None and serie is not None:
        c["m6_pronostico_12"] = num(pr["pronostico"].sum(), 0)
        c["m6_ultimos_12"] = num(serie["valor_constante_millones"].iloc[-12:].sum(), 0)
    return c



def _carpeta_reciente(salidas: Path) -> Path:
    candidatas = sorted([p for p in salidas.glob("*_NACIONAL") if p.is_dir()]) or \
        sorted([p for p in salidas.glob("*_*") if p.is_dir() and not p.name.startswith(".")])
    if not candidatas:
        raise SystemExit(f"No hay resultados en {salidas}. Ejecute antes: python -m extension_unal")
    return candidatas[-1]


def _tabla_df(carpeta: Path, modulo: str, archivo: str, hoja: str, filas: int, columnas) -> pd.DataFrame | None:
    df = _hoja(carpeta, modulo, archivo, hoja)
    if df is None:
        return None
    vacias = df.index[df.isna().all(axis=1)]
    if len(vacias):                       # hoja con varias tablas apiladas: solo la primera
        df = df.loc[: vacias[0] - 1]
    if columnas:
        df = df[[c for c in columnas if c in df.columns]]
    df = df.dropna(how="all").head(filas)
    return df.dropna(axis=1, how="all")



# ----------------------------------------------------------------------------
# LaTeX
# ----------------------------------------------------------------------------

# Caracteres que LaTeX interpreta y símbolos que pdfLaTeX no trae por defecto
_ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
_UNICODE = {"≤": r"$\leq$", "≥": r"$\geq$", "×": r"$\times$", "→": r"$\rightarrow$", "−": "-",
            "±": r"$\pm$", "²": r"\textsuperscript{2}", "χ": r"$\chi$", "κ": r"$\kappa$",
            "≈": r"$\approx$", "…": "...", "–": "--", "—": "---", "“": "``", "”": "''", "’": "'",
            "·": r"$\cdot$", "λ": r"$\lambda$", "θ": r"$\theta$", "φ": r"$\phi$", "μ": r"$\mu$",
            "σ": r"$\sigma$", "ρ": r"$\rho$", "α": r"$\alpha$", "β": r"$\beta$", "√": r"$\surd$",
            "\u00a0": "~", "\u2009": r"\,", "\u202f": r"\,"}


def tex(texto) -> str:
    """Texto con los caracteres especiales de LaTeX escapados y los números en formato colombiano."""
    s = a_espanol(str(texto)) if not isinstance(texto, (int, float)) else num(texto)
    s = "".join(_ESCAPE.get(c, c) for c in s)
    return "".join(_UNICODE.get(c, c) for c in s)


def _celda(v) -> str:
    return tex(v) if isinstance(v, str) else (num(v) if pd.notna(v) else "")


def _ancho_columnas(df: pd.DataFrame) -> tuple[str, list[int]]:
    """Columnas cortas alineadas (r si son números, l si son texto) y columnas de texto largo con
    ancho proporcional (X, sin justificar). El ancho de una columna lo fijan sus valores y la palabra
    más larga del encabezado: así el encabezado se parte en líneas y no ensancha la tabla."""
    specs, anchos = [], []
    for c in df.columns:
        valores = max([len(_celda(v)) for v in df[c]] + [1])
        palabra = max(len(w) for w in str(c).replace("_", " ").split() or [""])
        ancho = max(valores, palabra, 4)
        numerica = pd.api.types.is_numeric_dtype(df[c])
        if ancho <= 24:
            specs.append("r" if numerica else "l")
        else:
            specs.append(r">{\raggedright\arraybackslash}X")
        anchos.append(min(ancho, 24))
    if not any("X" in sp for sp in specs):   # que la tabla ocupe el ancho de la página
        k = int(np.argmax(anchos))
        specs[k] = r">{\raggedright\arraybackslash}X"
    return "".join(specs), anchos


def _encabezado(nombre: str, ancho: int) -> str:
    """Encabezado partido en líneas de hasta `ancho` caracteres (tabular anidado)."""
    palabras, lineas, actual = tex(str(nombre).replace("_", " ")).split(), [], ""
    for w in palabras:
        if actual and len(actual) + 1 + len(w) > max(ancho, 6):
            lineas.append(actual); actual = w
        else:
            actual = f"{actual} {w}".strip()
    lineas.append(actual)
    if len(lineas) == 1:
        return r"\textbf{" + lineas[0] + "}"
    return r"\textbf{\begin{tabular}[b]{@{}l@{}}" + r" \\ ".join(lineas) + r"\end{tabular}}"


def tabla_tex(df: pd.DataFrame, titulo: str, nota: str, etiqueta: str, fuente: str) -> str:
    """Tabla con título arriba, nota abajo y salto de página si es larga (xltabular + booktabs).
    Si las columnas no caben con letra pequeña, se usa una letra menor."""
    spec, anchos = _ancho_columnas(df)
    total = sum(anchos) + 2 * len(anchos)
    letra = r"\footnotesize" if total <= 105 else (r"\scriptsize" if total <= 130 else r"\tiny")
    cab = " & ".join(_encabezado(c, a) for c, a in zip(df.columns, anchos, strict=True)) + r" \\"
    es_p = [("p_valor" in str(c)) or str(c).lower() in {"p", "p valor"} for c in df.columns]
    def celda(v, p):
        if p and isinstance(v, (int, float)) and pd.notna(v) and v < 0.001:
            return r"$<$ 0,001"
        return _celda(v)
    filas = "\n".join(" & ".join(celda(v, p) for v, p in zip(fila, es_p, strict=True)) + r" \\"
                       for fila in df.itertuples(index=False))
    return (f"\\begingroup{letra}\\setlength{{\\tabcolsep}}{{4pt}}\n"
            f"\\begin{{xltabular}}{{\\linewidth}}{{{spec}}}\n"
            f"\\caption{{{tex(titulo)}}}\\label{{{etiqueta}}}\\\\\n\\toprule\n{cab}\n\\midrule\n\\endfirsthead\n"
            f"\\toprule\n{cab}\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n{filas}\n\\end{{xltabular}}\n"
            f"\\vspace{{-1.5ex}}\\par\\textit{{Nota.}} {tex(nota)} {tex(fuente)}\\par\\endgroup\n\\bigskip\n")


def figura_tex(archivo: str, titulo: str, nota: str, etiqueta: str, fuente: str) -> str:
    return (f"\\begin{{figure}}[htbp]\n\\centering\n\\caption{{{tex(titulo)}}}\\label{{{etiqueta}}}\n"
            f"\\includegraphics[width=\\linewidth,height=0.42\\textheight,keepaspectratio]{{figuras/{archivo}}}\n"
            f"\\par\\footnotesize\\textit{{Nota.}} {tex(nota)} {tex(fuente)}\n\\end{{figure}}\n")


_SIGLAS = {"ANOVA", "UNSPSC", "HHI", "RUP", "IPC", "AFT", "KPSS", "ADF", "STL", "ARIMA", "SARIMA", "AUC",
           "CUSUMSQ", "ARCH", "AIC", "AICC", "BIC", "DANE", "SMMLV", "O/E", "IC", "MAPE", "Q", "C", "KM",
           "M0", "M1", "M2", "M3", "M4", "M5", "M6", "PP", "FAC", "FACP", "HERMES", "QUIPU", "UNAL"}


def _titulo_oracion(titulo: str) -> str:
    """Título en mayúsculas a tipo oración, sin tocar siglas ni etiquetas de \\ref."""
    def palabra(m):
        w = m.group(0)
        if w.upper() in _SIGLAS:
            return {"AICC": "AICc", "HERMES": "Hermes", "QUIPU": "Quipu"}.get(w.upper(), w)
        return w.lower()
    partes = re.split(r"(\\ref\{[^}]*\})", titulo)
    out = "".join(p if p.startswith("\\ref") else re.sub(r"[A-Za-zÁÉÍÓÚÑÜáéíóúñü/0-9]+", palabra, p) for p in partes)
    i = next((k for k, ch in enumerate(out) if ch.isalpha()), None)
    return out if i is None else out[:i] + out[i].upper() + out[i + 1:]


def lectura_tex(texto: str, modulo: str) -> str:
    """La lectura de un módulo en LaTeX: sus secciones como \\paragraph, las viñetas como itemize y
    las figuras citadas con \\ref (figura 3 -> figura~\\ref{fig:M3_3})."""
    def ref(m):
        nums = re.findall(r"\d+", m.group(2))
        refs = [f"\\ref{{fig:{modulo}_{n}}}" for n in nums]
        palabra = "figura" if len(refs) == 1 else "figuras"
        return f"{palabra}~" + (refs[0] if len(refs) == 1 else ", ".join(refs[:-1]) + " y " + refs[-1])
    # La llave de directores es confidencial: en el documento no se nombra el archivo
    texto = re.sub(r"La llave código-nombre está en\s+CONFIDENCIAL_\S+ es solo para uso interno y no debe ir en informes\.",
                   "La llave código-nombre es confidencial y no forma parte de este documento.", texto)
    salida, bloque, en_lista = [], [], False

    def volcar():
        nonlocal en_lista
        if bloque:
            txt = " ".join(bloque)
            salida.append(("  \\item " + txt) if en_lista else txt + "\n")
            bloque.clear()

    for linea in texto.splitlines()[3:]:
        linea = linea.rstrip()
        marcadores = []

        def guardar(m):
            marcadores.append(ref(m))
            return f"@@REF{len(marcadores) - 1}@@"
        linea = re.sub(r"\b(figuras?) (\d+(?:, \d+)*(?: y \d+)?)", guardar, linea)
        linea = tex(linea)
        for i, r in enumerate(marcadores):
            linea = linea.replace(f"@@REF{i}@@", r)
        if not linea.strip():
            volcar()
            if en_lista:
                salida.append("\\end{itemize}\n")
                en_lista = False
        elif re.match(r"^\d+[a-z]?\. ", linea) and linea.split(". ", 1)[1][:3].isupper():
            volcar()
            if en_lista:
                salida.append("\\end{itemize}")
                en_lista = False
            titulo = linea.split(". ", 1)[1]
            salida.append(f"\\paragraph{{{_titulo_oracion(titulo)}}}")
        elif linea.lstrip().startswith("- "):
            volcar()
            if not en_lista:
                salida.append("\\begin{itemize}")
                en_lista = True
            bloque.append(linea.strip()[2:])
        elif linea.startswith(" ") and bloque:
            bloque.append(linea.strip())
        else:   # texto corrido: continúa el párrafo, salvo que venga de una lista
            if en_lista:
                volcar()
                salida.append("\\end{itemize}")
                en_lista = False
            bloque.append(linea.strip())
    volcar()
    if en_lista:
        salida.append("\\end{itemize}")
    return "\n".join(salida) + "\n"


def exportar(carpeta: Path, destino: Path = DESTINO, sufijo: str = "", modulos: list[str] | None = None,
             figuras: dict[str, list[str]] | None = None) -> Path:
    """Escribe en documento/generado/ las cifras, tablas y figuras de una carpeta de resultados.
    Con sufijo (p. ej. "MZL" para el anexo de Manizales) solo exporta los módulos pedidos, con
    archivos, figuras y etiquetas propias (M3MZL.tex, fig:M3MZL_1), sin lectura ni cifras."""
    gen, figs_dir = destino / "generado", destino / "figuras"
    gen.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)
    v = cifras(carpeta)
    fuente = f"Elaboración propia con datos de Hermes y Quipu, corte {v['corte']}."
    if sufijo:
        return _exportar_anexo(carpeta, gen, figs_dir, sufijo, modulos or [], figuras or {}, fuente)

    # Cifras para el texto: \cifra{clave}
    lineas = ["% Generado por python -m extension_unal.latex: no editar a mano.",
              r"\providecommand{\cifra}[1]{\ifcsname cifra@#1\endcsname\csname cifra@#1\endcsname"
              r"\else\textbf{[#1]}\fi}"]
    lineas += [f"\\expandafter\\def\\csname cifra@{k}\\endcsname{{{tex(val)}}}" for k, val in v.items()]
    (gen / "cifras.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")

    # Datos, diccionario y descriptivo (sección 8.1 a 8.3)
    partes = []
    for hoja, titulo, nota, etiqueta, cols, filas in [
            ("indicadores_clave", "Proyectos por sistema de información y etapa", "", "tab:datos", None, 20),
            ("diccionario_variables", "Diccionario de variables de análisis",
             "Tipo y escala de medición, unidad y categorías de cada variable.", "tab:diccionario",
             ["variable", "calculo", "tipo_y_escala", "unidad", "categorias_o_rango"], 60),
            ("descriptivo", "Estadísticas descriptivas de las variables cuantitativas",
             "Atípicos por la regla de Tukey.", "tab:descriptivo",
             ["variable", "n", "%_faltantes", "media", "desv_estandar", "Q1", "mediana", "Q3", "asimetria", "%_atipicos"], 12)]:
        df = _tabla_df(carpeta, "M0_calidad", "M0_calidad.xlsx", hoja, filas, cols)
        if df is not None:
            partes.append(tabla_tex(df, titulo, nota, etiqueta, fuente))
    for n, clave in ((1, "M0_calidad/1_valor_y_duracion.png"), (2, "M0_calidad/2_tiempo_hasta_liquidar.png")):
        if (carpeta / clave).exists():
            nombre = f"M0_{Path(clave).name}"
            shutil.copy(carpeta / clave, figs_dir / nombre)
            partes.append(figura_tex(nombre, *FIGURAS[clave], f"fig:M0_{n}", fuente))
    (gen / "datos.tex").write_text("\n".join(partes), encoding="utf-8")

    # Un archivo por módulo
    for modulo, codigo, _ in MODULOS:
        dir_mod = carpeta / modulo
        if not dir_mod.exists():
            continue
        partes = []
        lect = next(dir_mod.glob("*lectura*.txt"), None)
        if lect:
            partes.append(lectura_tex(lect.read_text(encoding="utf-8"), codigo))
        for archivo, hoja, titulo, nota, filas, cols in TABLAS.get(codigo, []):
            df = _tabla_df(carpeta, modulo, archivo, hoja, filas, cols)
            if df is not None and len(df):
                partes.append(tabla_tex(df, titulo, nota, f"tab:{codigo}_{hoja}", fuente))
        if codigo != "M0":
            for f in sorted(dir_mod.glob("*.png"), key=lambda p: int(p.name.split("_")[0])):
                nombre = f"{codigo}_{f.name}"
                shutil.copy(f, figs_dir / nombre)
                titulo, nota = FIGURAS.get(f"{modulo}/{f.name}", (f.stem.split("_", 1)[1].replace("_", " ").capitalize(), ""))
                partes.append(figura_tex(nombre, titulo, nota, f"fig:{codigo}_{f.name.split('_')[0]}", fuente))
        (gen / f"{codigo}.tex").write_text("\n".join(partes), encoding="utf-8")
    return destino


def _exportar_anexo(carpeta, gen, figs_dir, sufijo, modulos, figuras, fuente) -> Path:
    for modulo, codigo, _ in MODULOS:
        if codigo not in modulos or not (carpeta / modulo).exists():
            continue
        partes = []
        for archivo, hoja, titulo, nota, filas, cols in TABLAS.get(codigo, []):
            df = _tabla_df(carpeta, modulo, archivo, hoja, filas, cols)
            if df is not None and len(df):
                partes.append(tabla_tex(df, f"{titulo} (sede Manizales)", nota, f"tab:{codigo}{sufijo}_{hoja}", fuente))
        for nombre_png in figuras.get(codigo, []):
            f = carpeta / modulo / nombre_png
            if f.exists():
                nombre = f"{codigo}{sufijo}_{f.name}"
                shutil.copy(f, figs_dir / nombre)
                titulo, nota = FIGURAS.get(f"{modulo}/{f.name}", (f.stem, ""))
                partes.append(figura_tex(nombre, f"{titulo} (sede Manizales)", nota,
                                         f"fig:{codigo}{sufijo}_{f.name.split('_')[0]}", fuente))
        (gen / f"{codigo}{sufijo}.tex").write_text("\n".join(partes), encoding="utf-8")
    return gen.parent


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exporta los resultados al documento LaTeX")
    ap.add_argument("--resultados", default=None, help="carpeta de resultados (por defecto, la más reciente)")
    args = ap.parse_args(argv)
    salidas = RAIZ / "outputs"
    carpeta = Path(args.resultados) if args.resultados else _carpeta_reciente(salidas)
    print("Exportado a:", exportar(carpeta))
    # Anexo de Manizales: la carpeta más reciente de esa sede, si existe
    mzl = sorted(salidas.glob("*_MANIZALES"))
    if mzl:
        exportar(mzl[-1], sufijo="MZL", modulos=["M3", "M6"],
                 figuras={"M3": ["1_liquidacion_total.png"], "M6": ["1_serie.png", "5_pronostico.png"]})
        print("Anexo de Manizales:", mzl[-1].name)


if __name__ == "__main__":
    main()
