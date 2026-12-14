"""Exporta los resultados al documento en LaTeX (carpeta documento/).

Uso (después de python -m extension_unal y python -m extension_unal --sede MANIZALES):
    python -m extension_unal.latex
    python -m extension_unal.latex --resultados outputs/20261104_NACIONAL --sede outputs/20261104_MANIZALES

Para qué: que documento/main.tex tome las cifras, tablas y figuras del último análisis sin
copiarlas a mano. Escribe:
  documento/generado/cifras.tex       \\cifra{clave}: cada cifra que cita el texto
  documento/generado/tab_<clave>.tex  una tabla por archivo (encabezados en español con unidades,
                                      formato colombiano, p < 0,001), con \\label{tab:<clave>}
  documento/generado/fig_<clave>.tex  una figura por archivo, con \\label{fig:<clave>}
  documento/figuras/<clave>.png       las figuras a 300 ppp
main.tex las incluye con \\tabla{clave} y \\figura{clave}. generado/ y figuras/ tienen datos
institucionales agregados: no se versionan (.gitignore); se suben a Overleaf con main.tex y
referencias.bib. Compila con pdfLaTeX y Biber.
"""

from __future__ import annotations

import argparse
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Callable

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]          # carpeta del proyecto
DESTINO = RAIZ / "documento"
MODULOS = {"M0": "M0_calidad", "M1": "M1_capacidades", "M2": "M2_redes", "M3": "M3_supervivencia",
           "M4": "M4_indicadores", "M5": "M5_alerta", "M6": "M6_series"}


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


# ----------------------------------------------------------------------------
# Lectura de las salidas (hojas de Excel con una o varias tablas apiladas)
# ----------------------------------------------------------------------------

def _numerica(col: pd.Series) -> pd.Series:
    try:
        return pd.to_numeric(col)
    except (ValueError, TypeError):
        return col


def bloques(carpeta: Path, mod: str, hoja: str) -> list[pd.DataFrame]:
    """Tablas de una hoja. escribir_excel apila las tablas de una tupla dejando dos filas vacías;
    cada bloque empieza con su fila de encabezados."""
    ruta = carpeta / MODULOS[mod] / f"{MODULOS[mod]}.xlsx"
    try:
        crudo = pd.read_excel(ruta, sheet_name=hoja, header=None)
    except Exception:
        return []
    vacia = crudo.isna().all(axis=1).to_numpy()
    salida, ini = [], None
    for i in range(len(crudo) + 1):
        fin = i == len(crudo) or vacia[i]
        if not fin and ini is None:
            ini = i
        elif fin and ini is not None:
            b = crudo.iloc[ini:i]
            cab = [str(c) if pd.notna(c) else f"c{k}" for k, c in enumerate(b.iloc[0])]
            df = pd.DataFrame(b.iloc[1:].to_numpy(), columns=cab).dropna(axis=1, how="all")
            salida.append(df.apply(_numerica))
            ini = None
    return salida


def hoja(carpeta: Path | None, mod: str, nombre: str, bloque: int = 0) -> pd.DataFrame | None:
    if carpeta is None:
        return None
    b = bloques(carpeta, mod, nombre)
    return b[bloque] if len(b) > bloque else None


# ----------------------------------------------------------------------------
# Tablas y figuras del documento
# ----------------------------------------------------------------------------

@dataclass
class T:
    clave: str
    mod: str
    hoja: str
    titulo: str
    nota: str
    columnas: dict | None = None             # crudo -> encabezado (en ese orden); None = todas
    bloque: int = 0
    filtro: Callable | None = None           # df -> df
    filas: int = 200
    sede: bool = False                       # True: de la carpeta de la sede (anexo)


_PRIN = "Liquidado dentro del plazo normativo (60 días o 6 meses)"
_SEC = "Liquidado antes de Alerta alta (plazo + 15 meses)"


def _no_dentro(df):
    return df[(df["indicador"] == _PRIN) & (df["clase_con_sobredispersion"] != "Dentro de lo esperado")]


def _solo(col, valores):
    return lambda df: df[df[col].isin(valores)]


ACTOR = {"actor": "Actor", "proyectos": "Proyectos", "observado_IC95": "Liquidados a tiempo, % (IC 95 %)",
         "esperado_%": "Esperado (%)", "O/E_IC95": "O/E (IC 95 % exacto)",
         "clase_con_sobredispersion": "Clase con sobredispersión", "clase_solo_azar": "Clase solo por azar"}
DIAG = {"supuesto": "Supuesto", "prueba": "Prueba", "hipotesis_nula": "H0", "estadistico": "Estadístico",
        "p_valor": "p", "cumple_supuesto": "¿Se cumple?"}

TABLAS: list[T] = [
    # --- Datos y descriptivo ---------------------------------------------------------------
    T("poblacion", "M3", "poblacion", "Construcción de la población de análisis (M3, M4 y M5)",
      "La mediana sin censura usa solo los liquidados; se reporta para contrastarla con Kaplan-Meier.",
      {"paso": "Paso", "proyectos": "Proyectos"}),
    T("frecuencias", "M3", "descriptivo", "Distribución de la población por variable, con liquidados y censurados",
      "Censurado: proyecto no liquidado en Hermes a la fecha de corte.",
      {"variable": "Variable", "categoria": "Categoría", "proyectos": "Proyectos", "%": "%",
       "liquidados": "Liquidados", "censurados": "Censurados"}),
    T("censurados", "M3", "descriptivo", "Proyectos censurados por año de fin de la ejecución y sede",
      "Los censurados se concentran en los últimos años, como se espera de proyectos que aún están dentro de su plazo.",
      bloque=1),
    T("numericas", "M0", "descriptivo", "Variables cuantitativas: tendencia central, dispersión, forma y atípicos",
      "Atípicos por la regla de Tukey (fuera de Q1 - 1,5 RIC y Q3 + 1,5 RIC). La fila de Kaplan-Meier da cuartiles con censura.",
      {"variable": "Variable", "unidad": "Unidad", "n": "n", "faltantes": "Faltantes", "media": "Media",
       "desv_estandar": "DE", "Q1": "Q1", "mediana": "Mediana", "Q3": "Q3", "maximo": "Máximo",
       "asimetria": "Asimetría", "%_atipicos": "Atípicos (%)"}),
    T("modalidad_plazo", "M3", "modalidad_x_plazo", "Modalidad según el plazo registrado",
      "El plazo de 60 días corresponde a proyectos sin entidad contratante; la superposición con la modalidad es parcial.",
      {"modalidad": "Modalidad", "6 meses (con entidad)": "6 meses (con entidad)",
       "60 días (sin entidad contratante)": "60 días (sin entidad)", "Total": "Total"}),
    T("valor_faltante", "M3", "valor_faltante", "Proyectos sin valor registrado, por modalidad",
      "Se excluyen las modalidades sin faltantes.",
      {"modalidad": "Modalidad", "proyectos": "Proyectos", "sin_valor": "Sin valor", "%_sin_valor": "Sin valor (%)"}),
    # --- Calidad (M0) y evento -------------------------------------------------------------
    T("cobertura", "M0", "cobertura", "Cobertura del cruce entre Hermes y Quipu por sede",
      "IC de Wilson. Tumaco no tiene archivo de Quipu.",
      {"sede": "Sede", "proyectos_quipu_extension": "Quipu de extensión",
       "con_pareja_en_hermes_IC95": "Con pareja en Hermes, % (IC 95 %)",
       "proyectos_hermes_con_codigo": "Hermes con código Quipu",
       "encontrados_en_quipu_IC95": "Encontrados en Quipu, % (IC 95 %)"}),
    T("concordancia", "M0", "concordancia", "Concordancia del estado entre Hermes y Quipu por sede",
      "Kappa de Cohen del estado liquidado (sí o no) entre los dos sistemas, con IC 95 %.",
      {"sede": "Sede", "Concordante": "Concordantes", "Pendiente Hermes": "Pendiente en Hermes",
       "Pendiente Quipu": "Pendiente en Quipu", "No vigente en Hermes": "No vigente en Hermes",
       "kappa_IC95": "Kappa (IC 95 %)"}),
    T("evento_quipu", "M3", "evento_quipu", "Concordancia del evento (liquidación) de Hermes con el estado en Quipu",
      "Quipu se exportó el 11/03/2026 y Hermes el 04/11/2026: un liquidado en Hermes después de marzo puede figurar ACTIVO en Quipu.",
      {"sede": "Sede", "censurados": "Censurados en Hermes", "censurados_liquidados_en_quipu": "... LIQUIDADOS en Quipu",
       "liquidados": "Liquidados en Hermes", "liquidados_activos_en_quipu": "... ACTIVOS en Quipu",
       "de_ellos_liquidados_despues_del_11_03_2026": "... liquidados en Hermes después del 11/03/2026",
       "sin_registro_en_quipu": "Sin registro en Quipu"}),
    T("excluidos", "M3", "excluidos", "Proyectos excluidos por fecha de liquidación anterior al fin de la ejecución",
      "Por sede y modalidad.", None),
    T("inmediatas", "M3", "liquidacion_inmediata", "Liquidaciones registradas entre 0 y 7 días después del fin de la ejecución",
      "Porcentaje sobre los liquidados de cada sede, con IC de Wilson.",
      {"sede": "Sede", "liquidados": "Liquidados", "liquidados_0_a_7_dias": "Entre 0 y 7 días",
       "porcentaje_IC95": "% (IC 95 %)", "excluidos_por_fechas": "Excluidos por fechas"}),
    T("auditoria", "M0", "muestra_auditoria", "Muestra de auditoría de expedientes con asignación de Neyman, por sede",
      "Proporción observada de proyectos con estado inconsistente entre Hermes y Quipu; mínimo dos expedientes por sede.",
      {"sede": "Sede", "N_proyectos": "Proyectos", "p_observada": "Inconsistentes (proporción)", "n_muestra": "Expedientes a revisar"}),
    # --- Contexto (M1, M2) -----------------------------------------------------------------
    T("anova", "M1", "anova_valor", "Diferencias del valor (logaritmo, SMMLV) entre tipos de servicio: pruebas y supuestos",
      "Análisis observacional. Si Levene rechaza varianzas iguales, la decisión usa Welch; Kruskal-Wallis y la prueba con errores robustos por director la contrastan.",
      {"prueba": "Prueba", "estadistico": "Estadístico", "p_valor": "p", "lectura": "Lectura"}),
    T("concentracion", "M1", "concentracion", "Concentración del valor entre entidades y directores",
      "Gini con IC 95 % por bootstrap. HHI en escala de 0 a 10.000.",
      {"conjunto": "Conjunto", "cantidad": "Cantidad", "gini": "Gini", "gini_IC95": "Gini IC 95 %", "HHI": "HHI",
       "participacion_top10_%": "Diez mayores (%)", "%_que_suman_80%": "% que suma el 80 % del valor"}),
    # --- M3 ---------------------------------------------------------------------------------
    T("curvas", "M3", "curvas", "Tiempo hasta la liquidación (Kaplan-Meier): total, por modalidad y por sede",
      "Mediana en días desde el fin de la ejecución; porcentaje liquidado a 6, 12 y 24 meses (meses de 30 días).",
      {"variable": "Variable", "grupo": "Grupo", "proyectos": "Proyectos", "liquidados": "Liquidados",
       "mediana_dias": "Mediana (días)", "mediana_ic95": "IC 95 %", "liquidado_6m_%": "6 meses (%)",
       "liquidado_12m_%": "12 meses (%)", "liquidado_24m_%": "24 meses (%)"}),
    T("plazo", "M3", "plazo", "Proyectos liquidados dentro del plazo registrado, entre los que ya lo cumplieron",
      "Plazo registrado en FECHA LIQUIDACION QUIPU. IC de Wilson.",
      {"variable": "Variable", "grupo": "Grupo", "proyectos_con_plazo_vencido": "Plazo vencido",
       "liquidados_a_tiempo": "A tiempo", "a_tiempo_IC95": "% a tiempo (IC 95 %)"}),
    T("semaforo", "M3", "semaforo", "Categoría de la Matriz de Seguimiento en la que se liquidan los proyectos (Kaplan-Meier)",
      "Porcentaje de proyectos que se liquida en cada categoría, estimado con Kaplan-Meier sobre los meses después del plazo.",
      {"variable": "Variable", "grupo": "Grupo", "proyectos": "Proyectos", "Dentro del plazo_%": "Dentro del plazo",
       "Baja_%": "Baja", "Media_%": "Media", "Media alta_%": "Media alta", "Alta_%": "Alta",
       "Extemporaneidad_%": "Extemporaneidad"}),
    T("rmst", "M3", "rmst", "Tiempo medio restringido sin liquidar (RMST) a 12 y 24 meses",
      "RMST: días promedio sin liquidar dentro del horizonte. Diferencia frente a la categoría de referencia con IC 95 % (varianza de Greenwood).",
      {"variable": "Variable", "grupo": "Grupo", "horizonte_meses": "Horizonte (meses)", "rmst_dias": "RMST (días)",
       "rmst_ic95": "IC 95 %", "diferencia_vs_referencia_dias": "Diferencia (días)",
       "diferencia_ic95": "IC 95 % de la diferencia", "p_valor": "p"}),
    T("logrank", "M3", "logrank_estratificado", "Pruebas log-rank sin estratificar y estratificadas por modalidad",
      "La versión estratificada compara los grupos dentro de cada modalidad.",
      {"variable": "Variable", "chi2_sin_estratificar": "chi2 sin estratificar", "p_sin_estratificar": "p",
       "chi2_estratificada_por_modalidad": "chi2 estratificada", "gl": "gl", "p_estratificada": "p estratificada"}),
    T("supuestos_m3", "M3", "supuestos", "Supuesto de riesgos proporcionales del modelo de Cox y elección de la distribución AFT",
      "Schoenfeld: p mínimo entre las categorías de cada variable. AFT: menor AIC; pendiente de Cox-Snell cercana a 1 indica buen ajuste.",
      {"variable": "Variable o modelo", "prueba": "Prueba", "p_valor_min": "p", "cumple_5pct": "Resultado",
       "AIC": "AIC", "pendiente_cox_snell": "Pendiente Cox-Snell"}),
    T("aft", "M3", "_aft", "Modelo AFT log-logístico: razones de tiempo con IC 95 % del modelo y robusto por director",
      "Razón de tiempo > 1: se tarda más que la referencia. IC robusto: bootstrap de 200 réplicas remuestreando directores.", None),
    T("sens_valor", "M3", "sensibilidad_valor", "Sensibilidad del modelo AFT a excluir los proyectos sin valor registrado",
      "Razones de tiempo con todos los proyectos y sin los que no tienen valor.",
      {"variable": "Variable", "categoria": "Categoría", "razon_de_tiempo_todos": "RT (todos)",
       "razon_de_tiempo_sin_valor_faltante": "RT (sin faltantes)",
       "ic95_inf_sin_valor_faltante": "IC inf.", "ic95_sup_sin_valor_faltante": "IC sup."}),
    # --- M4 ---------------------------------------------------------------------------------
    T("ajuste_m4", "M4", "modelo_ajuste", "Modelo logístico de ajuste por tipo de proyecto: diagnóstico",
      "Hosmer-Lemeshow con 10 grupos; diferencia máxima entre lo observado y lo esperado por decil, en puntos porcentuales.",
      {"indicador": "Indicador", "modelo": "Modelo", "proyectos": "Proyectos", "eventos_por_parametro": "Eventos por parámetro",
       "AUC": "AUC", "hosmer_lemeshow_p": "p Hosmer-Lemeshow", "max_dif_deciles_puntos": "Dif. máx. por decil",
       "VIF_maximo": "VIF máximo"}, bloque=1),
    T("resumen_m4", "M4", "resumen", "Actores evaluados, sobredispersión y clasificación por nivel",
      "phi: sobredispersión entre actores (1 = solo azar). Las columnas de clases usan los límites ampliados por phi.",
      {"indicador": "Indicador", "nivel": "Nivel", "evaluados (n >= 10)": "Evaluados (10 o más)",
       "tasa_global_%": "Tasa global (%)", "sobredispersion_phi": "phi",
       "fuera de lo esperado solo por azar (sin phi)": "Fuera de lo esperado sin phi",
       "atipicos aun con sobredispersion": "Fuera de lo esperado con phi"}, bloque=1),
    T("sedes_m4", "M4", "sedes", "Sedes: liquidación dentro del plazo frente a lo esperado por su tipo de proyectos",
      "O/E: observados entre esperados; IC exacto por inversión de la prueba Poisson-binomial.", ACTOR,
      filtro=lambda df: df[df["indicador"] == _PRIN]),
    T("facultades_m4", "M4", "facultades", "Facultades fuera de lo esperado aun con sobredispersión (indicador principal)",
      "Solo las facultades con 10 o más proyectos que quedan fuera de los límites ampliados por phi.", ACTOR, filtro=_no_dentro),
    T("directores_m4", "M4", "directores", "Directores fuera de lo esperado aun con sobredispersión (indicador principal)",
      "Directores con código; la correspondencia con los nombres es confidencial y no forma parte de este documento.",
      ACTOR, filtro=_no_dentro),
    # --- M5 ---------------------------------------------------------------------------------
    T("seleccion_m5", "M5", "seleccion_variables", "Validación interna: índice C de cada conjunto de variables",
      "Ajuste con los proyectos que terminaron antes de 2021; validación con los de 2021 y 2022.",
      {"conjunto_de_variables": "Conjunto de variables", "indice_C_validacion": "Índice C"}),
    T("eleccion_m5", "M5", "eleccion_modelo", "Elección del modelo final en la validación interna",
      "Diferencia de índice C frente a la referencia con IC 95 % bootstrap. La muestra de prueba no interviene.",
      {"modelo": "Modelo", "indice_C_validacion_interna": "Índice C", "C_IC95": "IC 95 %",
       "diferencia_vs_referencia": "Diferencia frente a la referencia (IC 95 %)", "elegido": "Elegido"}),
    T("prueba_m5", "M5", "desempeno", "Desempeño en la muestra de prueba (terminados desde 2023), evaluado una sola vez",
      "Índice C con IC 95 % bootstrap.",
      {"modelo": "Modelo", "variables": "Variables", "indice_C": "Índice C", "C_IC95": "IC 95 %",
       "diferencia_vs_referencia": "Diferencia frente a la referencia (IC 95 %)", "elegido": "Final"}),
    T("momentos_m5", "M5", "momentos", "Discriminación y calibración en tres momentos del semáforo (muestra de prueba)",
      "Brier: 0 es perfecto. Pendiente de calibración 1 e intercepto 0: bien calibrado.",
      {"momento": "Momento", "modelo": "Modelo", "proyectos": "Proyectos", "liquidado_observado_%": "Observado (%)",
       "liquidado_pronosticado_%": "Pronosticado (%)", "AUC": "AUC", "Brier": "Brier",
       "pendiente_calibracion": "Pendiente", "intercepto_calibracion": "Intercepto"}),
    T("categorias_m5", "M5", "categorias", "Categorías del semáforo: pronóstico medio frente a lo observado (prueba)",
      "Observado por Kaplan-Meier.", {"categoria": "Categoría", "pronosticado_%": "Pronosticado (%)",
                                       "observado_KM_%": "Observado (%)"}),
    T("fuga_m5", "M5", "fuga_prorrogas", "Índice C del modelo final según la presencia de alertas de prórroga o adición",
      "Si la duración y el valor vigentes (que incluyen prórrogas y adiciones) filtraran información, el índice C sería mayor en los proyectos con esas alertas.",
      {"grupo": "Grupo", "proyectos": "Proyectos", "liquidados": "Liquidados", "indice_C": "Índice C", "C_IC95": "IC 95 %"}),
    T("alertas_m5", "M5", "alertas", "Aporte de las alertas de Hermes (validación cruzada de 5 partes, no temporal)",
      "Proyectos terminados desde julio de 2022. No es comparable con la muestra de prueba.",
      {"modelo": "Modelo", "proyectos": "Proyectos", "indice_C": "Índice C", "C_IC95": "IC 95 %",
       "diferencia_vs_modelo_al_inicio": "Diferencia (IC 95 %)"}),
    # --- M6 ---------------------------------------------------------------------------------
    T("preparacion_m6", "M6", "preparacion", "Preparación de la serie del valor contratado en ejecución",
      "Fuerza de la estacionalidad según Wang, Smith y Hyndman (2006).", {"elemento": "Elemento", "valor": "Valor"}),
    T("raiz_m6", "M6", "raiz_unitaria", "Pruebas de raíz unitaria y de estacionariedad",
      "ADF y Phillips-Perron al 1 % (H0: raíz unitaria); KPSS (H0: estacionaria).",
      {"serie": "Serie", "prueba": "Prueba", "estadistico": "Estadístico", "p_valor": "p", "conclusion": "Conclusión"}),
    T("candidatos_m6", "M6", "candidatos_intervencion", "Efecto de la intervención en los candidatos válidos",
      "Candidatos con residuos sin autocorrelación, coeficientes ARMA significativos y raíces fuera del círculo unitario. Efecto en millones de pesos constantes por mes, al nivel medio de la serie.",
      {"modelo": "Modelo", "AICc_entrenamiento": "AICc", "efecto_%": "Efecto (%)", "efecto_millones_mes": "Efecto (millones/mes)",
       "efecto_ic95": "IC 95 %", "p_valor": "p", "dentro_de_2_AICc": "A 2 AICc", "elegido": "Elegido"}),
    T("identificacion_m6", "M6", "identificacion", "Ruta de identificación Box-Jenkins",
      "Cada paso revisa la diferenciación con las pruebas de raíz unitaria y la cancelación de raíces MA (sobrediferenciación).",
      {"paso": "Paso", "especificacion": "Especificación", "criterio": "Criterio", "modelo_elegido": "Modelo elegido",
       "resultado": "Resultado"}),
    T("coef_m6", "M6", "coeficientes", "Coeficientes del modelo final (errores estándar robustos)",
      "Variable dependiente: logaritmo del valor mensual. Efectos mensuales frente a enero.",
      {"parametro": "Parámetro", "estimacion": "Estimación", "error_estandar": "EE", "p_valor": "p",
       "ic95_inf": "IC inf.", "ic95_sup": "IC sup."}),
    T("diag_m6", "M6", "diagnostico", "Validación de los supuestos de los residuos del modelo final", "", DIAG),
    T("transferencia_m6", "M6", "transferencia", "Intervención como escalón (delta = 0) y como función de transferencia con decaimiento",
      "omega / (1 - delta B) aplicado al indicador abril-agosto de 2020; delta por verosimilitud de perfil. AICc con un parámetro más cuando delta > 0.",
      {"delta": "delta", "log_verosimilitud": "Log-verosimilitud", "AICc": "AICc", "omega": "omega",
       "p_valor_omega": "p", "efecto_inicial_%": "Efecto inicial (%)"}),
    T("validacion_m6", "M6", "validacion", "Error en el año de validación (septiembre de 2025 a agosto de 2026)",
      "MAE y RMSE en millones de pesos constantes.", {"modelo": "Modelo", "MAE": "MAE", "RMSE": "RMSE", "MAPE_%": "MAPE (%)"}),
    T("origen_m6", "M6", "origen_movil", "Validación con origen móvil: prueba de Diebold-Mariano frente a Holt-Winters",
      "24 orígenes con ventana creciente. Estadístico con la corrección de Harvey, Leybourne y Newbold (1997); negativo: menor error del modelo.",
      {"horizonte_meses": "Horizonte (meses)", "RMSE_modelo": "RMSE modelo", "RMSE_holt_winters": "RMSE Holt-Winters",
       "estadistico_DM_HLN": "DM", "p_valor": "p"}, bloque=1),
    T("pronostico_m6", "M6", "_pronostico", "Pronóstico a 12 meses: intervalos del modelo y por bootstrap de residuos",
      "Millones de pesos constantes. Bootstrap: 1.000 trayectorias con residuos remuestreados.", None),
    T("sens_m6", "M6", "sensibilidad", "Sensibilidad del pronóstico a una tendencia lineal determinística", "",
      {"modelo": "Modelo", "AICc": "AICc", "MAPE_validacion_%": "MAPE validación (%)",
       "pronostico_12_millones": "Pronóstico 12 meses (millones)", "tendencia_anual_%": "Tendencia anual (%)",
       "p_valor_tendencia": "p"}),
    # --- Anexo: M1 y M2 ----------------------------------------------------------------------
    T("portafolio", "M1", "portafolio", "Portafolio de servicios de extensión desde 2018", "Valor en SMMLV del año de inicio.", None),
    T("comparaciones_m1", "M1", "anova_valor", "Comparaciones múltiples del valor entre tipos de servicio (Games-Howell)",
      "Razón de medias geométricas; p ajustado.", {"grupo_1": "Grupo 1", "grupo_2": "Grupo 2",
                                                    "razon_de_medianas_geom": "Razón", "p_ajustado": "p ajustado"}, bloque=1, filas=28),
    T("comunidades_m2", "M2", "comunidades", "Comunidades de Louvain de mayor valor en la red director-entidad",
      "Unidad principal: facultad con más proyectos en la comunidad y su porcentaje.",
      {"comunidad": "Comunidad", "directores": "Directores", "entidades": "Entidades", "%_valor": "Valor (%)",
       "unidad_principal": "Unidad principal", "unidades_distintas": "Unidades distintas"}, filas=10),
    T("estructura_m2", "M2", "estructura", "Estructura de la red director-entidad", "", {"medida": "Medida", "valor": "Valor"}),
    # --- Anexo: Manizales --------------------------------------------------------------------
    T("curvas_mzl", "M3", "curvas", "Manizales: tiempo hasta la liquidación (Kaplan-Meier)", "Por facultad.",
      {"variable": "Variable", "grupo": "Grupo", "proyectos": "Proyectos", "mediana_dias": "Mediana (días)",
       "mediana_ic95": "IC 95 %", "liquidado_12m_%": "12 meses (%)", "liquidado_24m_%": "24 meses (%)"}, sede=True),
    T("logrank_mzl", "M3", "logrank_estratificado", "Manizales: log-rank sin estratificar y estratificada por modalidad", "",
      {"variable": "Variable", "chi2_sin_estratificar": "chi2", "p_sin_estratificar": "p",
       "chi2_estratificada_por_modalidad": "chi2 estratificada", "p_estratificada": "p estratificada"}, sede=True),
    T("diag_mzl", "M6", "diagnostico", "Manizales: supuestos de los residuos del modelo de la serie", "", DIAG, sede=True),
    T("atipicos_mzl", "M6", "atipicos", "Manizales: supuestos con indicadores de los meses atípicos", "",
      DIAG, bloque=1, sede=True),
    T("candidatos_mzl", "M6", "candidatos_intervencion", "Manizales: efecto de la intervención en los candidatos válidos", "",
      {"modelo": "Modelo", "AICc_entrenamiento": "AICc", "efecto_%": "Efecto (%)", "efecto_ic95": "IC 95 % (millones)",
       "p_valor": "p", "elegido": "Elegido"}, sede=True),
    T("pronostico_mzl", "M6", "_pronostico", "Manizales: pronóstico a 12 meses con intervalos por bootstrap",
      "Millones de pesos constantes.", None, sede=True),
]


def _tabla_aft(carpeta: Path) -> pd.DataFrame | None:
    m = hoja(carpeta, "M3", "modelo")
    r = hoja(carpeta, "M3", "robustez_director")
    if m is None:
        return None
    m = m.copy()
    m["IC 95 % del modelo"] = [f"{num(a, 2)} a {num(b, 2)}" for a, b in zip(m["ic95_inf"], m["ic95_sup"])]
    if r is not None:
        rr = r[r["modelo"] != "Cox"].set_index(["variable", "categoria"])["ic95_robusto_director"]
        m["IC 95 % robusto por director"] = [rr.get((a, b), "") for a, b in zip(m["variable"], m["categoria"])]
    m = m.rename(columns={"variable": "Variable", "categoria": "Categoría", "razon_de_tiempo": "Razón de tiempo", "p_valor": "p"})
    return m[[c for c in ["Variable", "Categoría", "Razón de tiempo", "IC 95 % del modelo", "IC 95 % robusto por director", "p"]
              if c in m]]


def _tabla_pronostico(carpeta: Path) -> pd.DataFrame | None:
    p = hoja(carpeta, "M6", "pronostico")
    b = hoja(carpeta, "M6", "pronostico_bootstrap")
    if p is None:
        return None
    t = pd.DataFrame({"Mes": p["periodo"].astype(str), "Pronóstico": p["pronostico"],
                      "IC 95 % del modelo": [f"{num(a, 0)} a {num(c, 0)}" for a, c in zip(p["li_95"], p["ls_95"])]})
    if b is not None:
        t["IC 95 % bootstrap"] = [f"{num(a, 0)} a {num(c, 0)}" for a, c in zip(b["li_95_bootstrap"], b["ls_95_bootstrap"])]
    return t


ESPECIALES = {"_aft": _tabla_aft, "_pronostico": _tabla_pronostico}


@dataclass
class F:
    clave: str
    mod: str
    archivo: str
    titulo: str
    nota: str = ""
    sede: bool = False
    alto: float = 0.42                      # fracción de la altura del texto


FIGURAS: list[F] = [
    F("m0_valor", "M0", "1_valor_y_duracion.png", "Distribución del valor (logaritmo) y de la duración de la ejecución"),
    F("m3_total", "M3", "1_liquidacion_total.png", "Liquidación acumulada desde el fin de la ejecución (Kaplan-Meier)",
      "Bandas: IC 95 %. Líneas punteadas: plazos de 60 y 180 días."),
    F("m3_modalidad", "M3", "2_liquidacion_modalidad_g.png", "Liquidación acumulada por modalidad"),
    F("m3_sede", "M3", "3_liquidacion_unidad.png", "Liquidación acumulada por sede"),
    F("m3_bosque", "M3", "4_modelo_factores.png", "Razones de tiempo del modelo AFT con IC 95 %",
      "Gris: no significativo al 5 % con el IC del modelo.", alto=0.8),
    F("m3_coxsnell", "M3", "5_diagnostico_cox_snell.png", "Residuos de Cox-Snell de las tres distribuciones AFT"),
    F("m3_loglog", "M3", "6_diagnostico_loglogistica.png", "Diagnóstico de la distribución log-logística por plazo"),
    F("m4_sede", "M4", "1_embudo_sede.png", "Gráfico de embudo por sede (indicador principal)",
      "La posición de cada sede deja su misma cola exacta Poisson-binomial; color: clase con sobredispersión."),
    F("m4_facultad", "M4", "2_embudo_facultad.png", "Gráfico de embudo por facultad (indicador principal)"),
    F("m5_categorias", "M5", "1_categorias_pronostico_vs_observado.png", "Categorías del semáforo: pronóstico frente a observado"),
    F("m6_serie", "M6", "1_serie.png", "Valor contratado en ejecución por mes, en millones de pesos constantes",
      "Reparto diario uniforme del valor de cada contrato entre su inicio y su fin; área sombreada: abril a agosto de 2020."),
    F("m6_descomposicion", "M6", "2_descomposicion.png", "Descomposición STL del logaritmo de la serie"),
    F("m6_fac", "M6", "3_fac_facp.png", "Funciones de autocorrelación simple y parcial"),
    F("m6_supuestos", "M6", "9_validacion_supuestos.png", "Validación gráfica de los supuestos de los residuos"),
    F("m6_pronostico", "M6", "5_pronostico.png", "Validación en el último año y pronóstico a 12 meses",
      "Millones de pesos constantes; intervalos de predicción de 80 % y 95 %."),
    F("m1_portafolio", "M1", "1_portafolio.png", "Portafolio: proyectos y valor por tipo de servicio"),
    F("m2_red", "M2", "1_red_director_entidad.png", "Red bipartita director-entidad y sus comunidades"),
    F("m3_mzl", "M3", "1_liquidacion_total.png", "Manizales: liquidación acumulada (Kaplan-Meier)", sede=True),
    F("m6_mzl", "M6", "5_pronostico.png", "Manizales: validación y pronóstico de la serie", sede=True),
]


# ----------------------------------------------------------------------------
# Cifras que cita el texto (\cifra{clave})
# ----------------------------------------------------------------------------

def _pct(x, dec=1):
    return f"{num(float(x), dec)}~\\%"


def _p(p):
    p = float(p)
    return "$p < 0{,}001$" if p < 0.001 else f"$p = {num(p, 3).replace(',', '{,}')}$"


def _ic(a, b, dec=2):
    return f"{num(float(a), dec)} a {num(float(b), dec)}"


def _fila(df, col, valor):
    s = df[df[col].astype(str) == str(valor)]
    return s.iloc[0] if len(s) else None


def _rt(t, var, cat_empieza):
    s = t[(t["variable"] == var) & t["categoria"].astype(str).str.startswith(cat_empieza)]
    return s.iloc[0] if len(s) else None


def cifras(carpeta: Path, mzl: Path | None = None) -> dict[str, str]:
    c: dict[str, str] = {}
    def poner(k, f):
        try:
            v = f()
            if v is not None:
                c[k] = v
        except Exception:
            pass
    fc = carpeta.name.split("_")[0]
    c["corte"] = f"{fc[6:8]}/{fc[4:6]}/{fc[:4]}" if len(fc) == 8 else fc
    # --- M0
    ind = hoja(carpeta, "M0", "indicadores_clave")
    if ind is not None:
        v = dict(zip(ind.iloc[:, 0].astype(str).str.strip(), ind.iloc[:, 1].astype(str)))
        def busca(pref):
            return next((a_espanol(val) for k, val in v.items() if k.strip(". ").startswith(pref)), None)
        for k, pref in {"n_hermes": "Proyectos en Hermes", "n_establecidos": "establecidos", "n_formulacion": "en formulación",
                        "n_no_vigentes": "no vigentes", "n_quipu": "Proyectos en Quipu", "n_ambos": "Proyectos en ambos",
                        "cobertura_quipu": "Quipu de extensión con pareja", "cobertura_hermes": "Hermes establecidos con código",
                        "kappa": "Kappa de Cohen", "auditoria": "Muestra de auditoría"}.items():
            poner(k, lambda pref=pref: busca(pref))
    cob = hoja(carpeta, "M0", "cobertura")
    if cob is not None:
        def rango():
            x = cob[(cob["sede"] != "TOTAL") & (cob["proyectos_quipu_extension"] < 300) & (cob["proyectos_quipu_extension"] > 0)]
            v = x["con_pareja_en_hermes_IC95"].astype(str).str.extract(r"^([\d.]+)")[0].astype(float)
            return f"{num(v.min(), 0)}~\\% y {num(v.max(), 0)}~\\%"
        poner("cobertura_pequenas", rango)
    # --- M3
    pob = hoja(carpeta, "M3", "poblacion")
    if pob is not None:
        p = dict(zip(pob["paso"], pob["proyectos"]))
        for k, nombre in {"m3_n": "Sin fechas inconsistentes (liquidación antes del fin)", "m3_liquidados": "Liquidados (evento)",
                          "m3_censurados": "No liquidados al corte (censurados)", "m3_excluidos": "Excluidos por fechas inconsistentes",
                          "m3_mediana_liq": "Mediana de días entre los liquidados (sin censura)"}.items():
            poner(k, lambda nombre=nombre: num(p[nombre], 0))
    cur = hoja(carpeta, "M3", "curvas")
    if cur is not None:
        t = cur.iloc[0]
        c["m3_mediana"] = num(t["mediana_dias"], 0)
        c["m3_mediana_ic"] = a_espanol(str(t["mediana_ic95"]))
        for m in (6, 12, 24):
            c[f"m3_liq_{m}m"] = _pct(t[f"liquidado_{m}m_%"])
    pl = hoja(carpeta, "M3", "plazo")
    if pl is not None:
        t = pl.iloc[0]
        txt = str(t["a_tiempo_IC95"])
        c["cumplimiento"] = a_espanol(txt.split(" (")[0]).replace(" %", "~\\%")
        c["cumplimiento_ic"] = a_espanol(txt.split("(")[1].rstrip(")"))
        c["n_plazo"] = num(t["proyectos_con_plazo_vencido"], 0)
        c["n_a_tiempo"] = num(t["liquidados_a_tiempo"], 0)
    aj = hoja(carpeta, "M3", "ajuste")
    if aj is not None:
        c["m3_C"] = num(aj.iloc[0]["indice_C"], 3)
    mod = hoja(carpeta, "M3", "modelo")
    rob = hoja(carpeta, "M3", "robustez_director")
    if mod is not None:
        rr = rob[rob["modelo"] != "Cox"] if rob is not None else None
        for k, (var, cat) in {"sa": ("Modalidad", "Servicios académicos"), "q4": ("Valor del proyecto", "Q4"),
                              "q3": ("Valor del proyecto", "Q3"), "sindato": ("Valor del proyecto", "Sin dato"),
                              "palmira": ("Sede o facultad", "PALMIRA"), "manizales": ("Sede o facultad", "MANIZALES"),
                              "plazo60": ("Plazo normativo", "60 días"), "mas12": ("Duración de la ejecución", "Más de 12"),
                              "uab": ("Origen de la propuesta", "Iniciativa de la UAB"),
                              "propia": ("Origen de la propuesta", "Iniciativa propia")}.items():
            f = _rt(mod, var, cat)
            if f is None:
                continue
            c[f"rt_{k}"] = num(f["razon_de_tiempo"], 2)
            c[f"rt_{k}_ic"] = _ic(f["ic95_inf"], f["ic95_sup"])
            if rr is not None:
                g = _rt(rr, var, cat)
                if g is not None:
                    c[f"rt_{k}_icr"] = a_espanol(str(g["ic95_robusto_director"]))
    rm = hoja(carpeta, "M3", "rmst")
    if rm is not None:
        for k, (g, h) in {"rmst_sa_24": ("Servicios académicos", 24), "rmst_sa_12": ("Servicios académicos", 12),
                          "rmst_60_24": ("60 días (sin entidad contratante)", 24), "rmst_60_12": ("60 días (sin entidad contratante)", 12),
                          "rmst_palmira_24": ("PALMIRA", 24)}.items():
            f = rm[(rm["grupo"] == g) & (rm["horizonte_meses"] == h)]
            if len(f):
                c[k] = num(f.iloc[0]["diferencia_vs_referencia_dias"], 0)
                c[k + "_ic"] = a_espanol(str(f.iloc[0]["diferencia_ic95"]))
    ev = hoja(carpeta, "M3", "evento_quipu")
    if ev is not None:
        t = ev.iloc[0]
        c["ev_cen_liq"] = num(t["censurados_liquidados_en_quipu"], 0)
        c["ev_liq_act"] = num(t["liquidados_activos_en_quipu"], 0)
        c["ev_desfase"] = num(t["de_ellos_liquidados_despues_del_11_03_2026"], 0)
        c["ev_cen_liq_pct"] = _pct(t["censurados_liquidados_en_quipu"] / t["censurados"] * 100)
    inm = hoja(carpeta, "M3", "liquidacion_inmediata")
    if inm is not None:
        for sede, k in (("Total", "inm_total"), ("PALMIRA", "inm_palmira")):
            f = _fila(inm, "sede", sede)
            if f is not None:
                c[k] = a_espanol(str(f["porcentaje_IC95"])).replace(" %", "~\\%")
        for sede in ("BOGOTA", "MEDELLIN", "PALMIRA"):
            f = _fila(inm, "sede", sede)
            if f is not None:
                c[f"excl_{sede.lower()}"] = num(f["excluidos_por_fechas"], 0)
        f = _fila(inm, "sede", "PALMIRA")
        c["palmira_liquidados"] = num(f["liquidados"], 0) if f is not None else ""
    vf = hoja(carpeta, "M3", "valor_faltante")
    if vf is not None:
        c["sin_valor"] = num(vf["sin_valor"].sum(), 0)
        f = vf[vf["modalidad"].astype(str).str.startswith("Educación Continua")]
        if len(f):
            c["sin_valor_ec"] = _pct(f.iloc[0]["%_sin_valor"])
        f = vf[vf["modalidad"].astype(str).str.startswith("Extensión Solidaria")]
        if len(f):
            c["sin_valor_es"] = _pct(f.iloc[0]["%_sin_valor"])
    lr = hoja(carpeta, "M3", "logrank_estratificado")
    if lr is not None:
        f = _fila(lr, "variable", "Origen de la propuesta")
        if f is not None:
            c["lr_origen_p"] = _p(f["p_sin_estratificar"]); c["lr_origen_pe"] = _p(f["p_estratificada"])
    sup = hoja(carpeta, "M3", "supuestos")
    if sup is not None:
        s = sup[sup["prueba"].astype(str).str.startswith("Riesgos")]
        c["ph_no_cumplen"] = num(int((s["cumple_5pct"] == "No").sum()), 0)
        c["ph_total"] = num(len(s), 0)
        a = sup[sup["variable"].astype(str).str.startswith("AFT")].sort_values("AIC")
        if len(a):
            c["aft_cox_snell"] = num(a.iloc[0]["pendiente_cox_snell"], 3)
    # --- M1, M2
    an = hoja(carpeta, "M1", "anova_valor", 2)
    if an is not None:
        c["eta2"] = num(an.iloc[0]["eta2"], 3)
        c["eta2_pct"] = _pct(an.iloc[0]["eta2"] * 100, 0)
    an0 = hoja(carpeta, "M1", "anova_valor")
    if an0 is not None:
        for k, pref in (("welch", "ANOVA de Welch"), ("wald", "Wald"), ("levene", "Varianzas"), ("kw", "Kruskal")):
            f = an0[an0["prueba"].astype(str).str.startswith(pref)]
            if len(f):
                c[f"{k}_p"] = _p(f.iloc[0]["p_valor"])
    gh = hoja(carpeta, "M1", "anova_valor", 1)
    if gh is not None:
        col = gh.columns[-1]
        c["gh_sig"] = num(int(gh[col].astype(str).isin(["Sí", "True"]).sum()), 0)
        c["gh_total"] = num(len(gh), 0)
    con = hoja(carpeta, "M1", "concentracion")
    if con is not None:
        c["gini_entidades"] = num(con.iloc[0]["gini"], 2); c["gini_entidades_ic"] = a_espanol(str(con.iloc[0]["gini_IC95"]))
        c["gini_directores"] = num(con.iloc[1]["gini"], 2)
        c["top10_entidades"] = _pct(con.iloc[0]["participacion_top10_%"])
        c["hhi_entidades"] = num(con.iloc[0]["HHI"], 0)
    km = hoja(carpeta, "M1", "grupos_facultades", 1)
    if km is not None:
        c["km_k"] = num(km.iloc[0]["k"], 0); c["km_sil"] = num(km.iloc[0]["silueta"], 2)
    jq = hoja(carpeta, "M2", "grupos_por_clientes", 1)
    if jq is not None:
        c["jer_sil"] = num(jq.iloc[0]["silueta"], 2); c["jaccard"] = num(jq.iloc[0]["jaccard_medio"], 3)
    es = hoja(carpeta, "M2", "estructura")
    if es is not None:
        v = dict(zip(es["medida"].astype(str), es["valor"].astype(str)))
        def eb(pref):
            return next((a_espanol(val) for k, val in v.items() if k.startswith(pref)), None)
        poner("qb_obs", lambda: eb("Modularidad bipartita de Barber (sin pesos)"))
        poner("qb_nulo", lambda: eb("Modularidad bipartita de Barber: redes"))
        poner("qb_z", lambda: eb("Prueba frente al modelo nulo"))
    # --- M4
    res = hoja(carpeta, "M4", "resumen", 1)
    if res is not None:
        r = res[res["indicador"] == _PRIN]
        for nivel, k in (("Sede", "sede"), ("Facultad", "facultad"), ("Director", "director"), ("Entidad contratante", "entidad")):
            f = _fila(r, "nivel", nivel)
            if f is not None:
                c[f"phi_{k}"] = num(f["sobredispersion_phi"], 2)
                c[f"fuera_{k}"] = num(f["atipicos aun con sobredispersion"], 0)
                c[f"fuera_azar_{k}"] = num(f["fuera de lo esperado solo por azar (sin phi)"], 0)
                c[f"eval_{k}"] = num(f["evaluados (n >= 10)"], 0)
    dg = hoja(carpeta, "M4", "modelo_ajuste", 1)
    if dg is not None:
        f = dg[(dg["indicador"] == _PRIN)].iloc[0]
        c["m4_auc"] = num(f["AUC"], 3); c["m4_hl_p"] = _p(f["hosmer_lemeshow_p"])
        c["m4_dif_decil"] = num(f["max_dif_deciles_puntos"], 1)
    sd = hoja(carpeta, "M4", "sedes")
    if sd is not None:
        f = sd[(sd["indicador"] == _PRIN) & (sd["actor"] == "PALMIRA")]
        if len(f):
            c["palmira_oe"] = a_espanol(str(f.iloc[0]["O/E_IC95"]))
            c["palmira_clase"] = str(f.iloc[0]["clase_con_sobredispersion"]).lower()
        f = sd[(sd["indicador"] == _PRIN) & (sd["actor"] == "BOGOTA")]
        if len(f):
            c["bogota_oe"] = a_espanol(str(f.iloc[0]["O/E_IC95"]))
    # --- M5
    sel = hoja(carpeta, "M5", "eleccion_modelo")
    if sel is not None:
        f = sel[sel["elegido"].astype(str) == "Sí"].iloc[0]
        ref = sel.iloc[0]
        c["m5_C_int_ref"] = num(ref["indice_C_validacion_interna"], 3)
        c["m5_C_int_eleg"] = num(f["indice_C_validacion_interna"], 3)
        c["m5_dif_int"] = a_espanol(str(f["diferencia_vs_referencia"]))
        c["m5_tipo"] = "el AFT con tipo de proyecto y contrato" if str(f["modelo"]).startswith("AFT") else str(f["modelo"])
    de = hoja(carpeta, "M5", "desempeno")
    if de is not None:
        f = de[de["elegido"].astype(str) == "Sí"].iloc[0]
        c["m5_modelo"] = str(f["modelo"]); c["m5_variables"] = str(f["variables"])
        c["m5_C"] = num(f["indice_C"], 3); c["m5_C_ic"] = a_espanol(str(f["C_IC95"]))
        c["m5_C_ref"] = num(de.iloc[0]["indice_C"], 3)
        c["m5_dif_prueba"] = a_espanol(str(f["diferencia_vs_referencia"]))
    mo = hoja(carpeta, "M5", "momentos")
    if mo is not None and "m5_modelo" in c:
        f = mo[mo["modelo"] == c["m5_modelo"]]
        c["m5_auc"] = " , ".join(num(a, 2) for a in f["AUC"]).replace(" , ", "; ")
        c["m5_pend"] = "; ".join(num(a, 2) for a in f["pendiente_calibracion"])
    fu = hoja(carpeta, "M5", "fuga_prorrogas")
    if fu is not None:
        c["fuga_con"] = num(fu.iloc[0]["indice_C"], 3); c["fuga_sin"] = num(fu.iloc[1]["indice_C"], 3)
        c["fuga_con_n"] = num(fu.iloc[0]["proyectos"], 0)
    al = hoja(carpeta, "M5", "alertas")
    if al is not None:
        c["alertas_dif"] = a_espanol(str(al.iloc[1]["diferencia_vs_modelo_al_inicio"]))
        c["alertas_C"] = num(al.iloc[0]["indice_C"], 3)
    # --- M6
    _cifras_m6(c, carpeta, "")
    if mzl is not None:
        _cifras_m6(c, mzl, "mzl_")
        cm = hoja(mzl, "M3", "curvas")
        if cm is not None:
            c["mzl_mediana"] = num(cm.iloc[0]["mediana_dias"], 0); c["mzl_mediana_ic"] = a_espanol(str(cm.iloc[0]["mediana_ic95"]))
            c["mzl_n"] = num(cm.iloc[0]["proyectos"], 0)
        lm = hoja(mzl, "M3", "logrank_estratificado")
        if lm is not None:
            f = _fila(lm, "variable", "Origen de la propuesta")
            if f is not None:
                c["mzl_lr_origen_p"] = _p(f["p_sin_estratificar"]); c["mzl_lr_origen_pe"] = _p(f["p_estratificada"])
        mm = hoja(mzl, "M3", "modelo")
        if mm is not None:
            f = mm[mm["variable"] == "Origen de la propuesta"]
            c["mzl_origen_sig"] = num(int((f["p_valor"] < 0.05).sum()), 0)
            c["mzl_origen_cats"] = num(len(f), 0)
    return c


def _cifras_m6(c, carpeta, pre):
    prep = hoja(carpeta, "M6", "preparacion")
    if prep is not None:
        v = dict(zip(prep["elemento"], prep["valor"]))
        c[pre + "m6_modelo"] = str(v.get("Modelo final", "")).replace(" + intervención", "")
        c[pre + "m6_periodo"] = str(v.get("Periodo", ""))
        c[pre + "m6_fuerza_est"] = a_espanol(str(v.get("Fuerza de la estacionalidad (STL, 0 a 1)", "")))
        c[pre + "m6_lambda"] = num(float(v.get("Lambda de Box-Cox (máxima verosimilitud)")), 2)
        c[pre + "m6_transf"] = str(v.get("Transformación usada", ""))
    val = hoja(carpeta, "M6", "validacion")
    if val is not None:
        c[pre + "m6_mape"] = _pct(val.iloc[0]["MAPE_%"]); c[pre + "m6_mape_ingenuo"] = _pct(val.iloc[1]["MAPE_%"])
        c[pre + "m6_mape_hw"] = _pct(val.iloc[2]["MAPE_%"])
    co = hoja(carpeta, "M6", "coeficientes")
    if co is not None:
        f = _fila(co, "parametro", "pandemia (intervención)")
        if f is not None:
            c[pre + "m6_pandemia_pct"] = num((math.exp(f["estimacion"]) - 1) * 100, 1)
            c[pre + "m6_pandemia_pct_ic"] = _ic((math.exp(f["ic95_inf"]) - 1) * 100, (math.exp(f["ic95_sup"]) - 1) * 100, 1)
            c[pre + "m6_pandemia_p"] = _p(f["p_valor"])
            # la misma cifra como caída (sin doble negación: «una caída de 9,2 %»)
            c[pre + "m6_caida"] = num(abs((math.exp(f["estimacion"]) - 1) * 100), 1)
            c[pre + "m6_caida_ic"] = _ic(abs((math.exp(f["ic95_sup"]) - 1) * 100), abs((math.exp(f["ic95_inf"]) - 1) * 100), 1)
    re_ = hoja(carpeta, "M6", "resumen_efecto")
    if re_ is not None:
        f = re_.iloc[0]
        c[pre + "m6_pandemia_mill"] = num(abs(f["efecto_millones_mes"]), 0)
        c[pre + "m6_pandemia_mill_ic"] = _ic(abs(f["efecto_ic95_sup"]), abs(f["efecto_ic95_inf"]), 0)
        c[pre + "m6_pron12"] = num(f["suma_pronostico_12"], 0); c[pre + "m6_ult12"] = num(f["suma_ultimos_12"], 0)
        c[pre + "m6_cambio"] = num((f["suma_pronostico_12"] / f["suma_ultimos_12"] - 1) * 100, 1)
        c[pre + "m6_media_ult12"] = num(f["media_ultimos_12"], 0); c[pre + "m6_media_sinpand"] = num(f["media_sin_pandemia"], 0)
        c[pre + "m6_nivel"] = num(f["nivel_medio_millones"], 0)
    ci = hoja(carpeta, "M6", "candidatos_intervencion")
    if ci is not None and len(ci):
        c[pre + "m6_n_cand"] = num(len(ci), 0)
        c[pre + "m6_cand_rango"] = _ic(ci["efecto_%"].min(), ci["efecto_%"].max(), 1)
        c[pre + "m6_cand_caida"] = f"{num(abs(ci['efecto_%'].max()), 1)} y {num(abs(ci['efecto_%'].min()), 1)}"
        c[pre + "m6_cand_sig"] = num(int((ci["p_valor"] < 0.05).sum()), 0)
        c[pre + "m6_cand_p"] = _ic(ci["p_valor"].min(), ci["p_valor"].max(), 3)
    tf = hoja(carpeta, "M6", "transferencia", 1)
    if tf is not None:
        c[pre + "m6_delta"] = num(tf.iloc[0]["delta"], 1); c[pre + "m6_tf_p"] = _p(tf.iloc[0]["p_lr"])
    dm = hoja(carpeta, "M6", "origen_movil", 1)
    if dm is not None:
        for _, f in dm.iterrows():
            c[pre + f"m6_dm_p{int(f['horizonte_meses'])}"] = _p(f["p_valor"])
        c[pre + "m6_origen_ini"] = str(dm.iloc[0].get("primer_origen", "")); c[pre + "m6_origen_fin"] = str(dm.iloc[0].get("ultimo_origen", ""))
    ph = hoja(carpeta, "M6", "origen_movil")
    if ph is not None:
        f = ph[ph["horizonte_meses"] == 12].iloc[0]
        c[pre + "m6_om_mape12"] = _pct(f["MAPE_modelo_%"]); c[pre + "m6_om_hw12"] = _pct(f["MAPE_holt_winters_%"])
        f = ph[ph["horizonte_meses"] == 1].iloc[0]
        c[pre + "m6_om_mape1"] = _pct(f["MAPE_modelo_%"]); c[pre + "m6_om_hw1"] = _pct(f["MAPE_holt_winters_%"])
    dg = hoja(carpeta, "M6", "diagnostico")
    if dg is not None:
        for k, pref in (("lb12", "Ljung-Box, rezago 12"), ("lb24", "Ljung-Box, rezago 24"), ("rachas", "Rachas"),
                        ("jb", "Jarque-Bera"), ("sw", "Shapiro-Wilk"), ("harvey", "F de Harvey"), ("cusum", "CUSUMSQ"),
                        ("arch", "ARCH")):
            f = dg[dg["prueba"].astype(str).str.startswith(pref)]
            if len(f):
                c[pre + f"m6_{k}"] = _p(f.iloc[0]["p_valor"])
    ao = hoja(carpeta, "M6", "atipicos")
    if ao is not None:
        c[pre + "m6_ao_meses"] = ", ".join(ao["periodo"].astype(str))
        c[pre + "m6_ao_n"] = num(len(ao), 0)
        d2 = hoja(carpeta, "M6", "atipicos", 1)
        if d2 is not None:
            for k, pref in (("jb", "Jarque-Bera"), ("sw", "Shapiro-Wilk"), ("harvey", "F de Harvey")):
                f = d2[d2["prueba"].astype(str).str.startswith(pref)]
                if len(f):
                    c[pre + f"m6_ao_{k}"] = _p(f.iloc[0]["p_valor"])
        i3 = hoja(carpeta, "M6", "atipicos", 2)
        if i3 is not None:
            c[pre + "m6_ao_efecto"] = num(i3.iloc[0]["efecto_%"], 1); c[pre + "m6_ao_p"] = _p(i3.iloc[0]["p"])
    se = hoja(carpeta, "M6", "sensibilidad")
    if se is not None and len(se) > 1:
        c[pre + "m6_tend"] = num(se.iloc[1]["tendencia_anual_%"], 1); c[pre + "m6_tend_p"] = _p(se.iloc[1]["p_valor_tendencia"])
        c[pre + "m6_pron_tend"] = num(se.iloc[1]["pronostico_12_millones"], 0)


def _es_p(nombre: str) -> bool:
    n = str(nombre).strip().lower()
    return n == "p" or n.startswith("p ") or n.startswith("p-")


def tabla_tex(df: pd.DataFrame, titulo: str, nota: str, etiqueta: str, fuente: str) -> str:
    """Tabla con título arriba, nota abajo y salto de página si es larga (xltabular + booktabs).
    Las columnas de p-valores muestran < 0,001 en vez de 0,000."""
    spec, anchos = _ancho_columnas(df)
    total = sum(anchos) + 2 * len(anchos)
    letra = r"\footnotesize" if total <= 105 else (r"\scriptsize" if total <= 130 else r"\tiny")
    cab = " & ".join(_encabezado(c, a) for c, a in zip(df.columns, anchos, strict=True)) + r" \\"
    es_p = [_es_p(c) for c in df.columns]

    def decimales(col: pd.Series) -> int | None:
        """La misma precisión en toda la columna: 3 decimales si todo es menor que 1; 2 si el
        máximo es menor que 10; 1 si es menor que 1.000; 0 en otro caso o si son enteros."""
        x = pd.to_numeric(col, errors="coerce").dropna()
        if x.empty or (col.dtype == object and x.size < col.notna().sum()):
            return None
        if np.allclose(x, np.round(x)):
            return 0
        m = x.abs().max()
        return 3 if m < 1 else (2 if m < 10 else (1 if m < 1000 else 0))
    decs = [decimales(df[c]) for c in df.columns]

    def celda(v, p, d):
        if p and isinstance(v, (int, float, np.floating)) and pd.notna(v):
            return r"$<$ 0,001" if v < 0.001 else num(float(v), 3)
        if d is not None and isinstance(v, (int, float, np.floating)) and pd.notna(v):
            return num(float(v), d)
        return _celda(v)
    filas = "\n".join(" & ".join(celda(v, p, d) for v, p, d in zip(fila, es_p, decs, strict=True)) + r" \\"
                      for fila in df.itertuples(index=False))
    pie = f"\\textit{{Nota.}} {tex(nota)} " if nota else ""
    return (f"\\begingroup{letra}\\setlength{{\\tabcolsep}}{{4pt}}\n"
            f"\\begin{{xltabular}}{{\\linewidth}}{{{spec}}}\n"
            f"\\caption{{{tex(titulo)}}}\\label{{{etiqueta}}}\\\\\n\\toprule\n{cab}\n\\midrule\n\\endfirsthead\n"
            f"\\toprule\n{cab}\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n{filas}\n\\end{{xltabular}}\n"
            f"\\vspace{{-1.5ex}}\\par{pie}\\textit{{Fuente:}} {tex(fuente)}\\par\\endgroup\n\\bigskip\n")


def figura_tex(archivo: str, titulo: str, nota: str, etiqueta: str, fuente: str, alto: float = 0.42) -> str:
    pie = f"\\textit{{Nota.}} {tex(nota)} " if nota else ""
    return (f"\\begin{{figure}}[htbp]\n\\centering\n\\caption{{{tex(titulo)}}}\\label{{{etiqueta}}}\n"
            f"\\includegraphics[width=\\linewidth,height={alto}\\textheight,keepaspectratio]{{figuras/{archivo}}}\n"
            f"\\par\\footnotesize{pie}\\textit{{Fuente:}} {tex(fuente)}\n\\end{{figure}}\n")


def _df_tabla(t: T, carpeta: Path) -> pd.DataFrame | None:
    if t.hoja in ESPECIALES:
        df = ESPECIALES[t.hoja](carpeta)
    else:
        df = hoja(carpeta, t.mod, t.hoja, t.bloque)
    if df is None or not len(df):
        return None
    if t.filtro is not None:
        df = t.filtro(df)
    if t.columnas:
        df = df[[c for c in t.columnas if c in df.columns]].rename(columns=t.columnas)
    return df.head(t.filas).reset_index(drop=True)


def tabla_diccionario() -> pd.DataFrame:
    from .m0_datos import tabla_diccionario as dicc
    d = dicc()
    return d[["variable", "calculo", "tipo_y_escala", "unidad", "categorias_o_rango"]].rename(columns={
        "variable": "Variable", "calculo": "Definición", "tipo_y_escala": "Tipo y escala", "unidad": "Unidad",
        "categorias_o_rango": "Categorías o rango"})


def exportar(carpeta: Path, mzl: Path | None = None, destino: Path = DESTINO) -> Path:
    gen, figs = destino / "generado", destino / "figuras"
    for d in (gen, figs):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    c = cifras(carpeta, mzl)
    def valor(v: str) -> str:            # ya en LaTeX si trae \\ o $; si no, se escapa
        return v if ("\\" in v or "$" in v) else tex(v)
    lineas = [f"\\expandafter\\def\\csname cifra@{k}\\endcsname{{{valor(v)}}}" for k, v in c.items()]
    (gen / "cifras.tex").write_text("% Generado por python -m extension_unal.latex: no editar a mano\n"
                                    + "\n".join(lineas) + "\n", encoding="utf-8")
    fuente = f"elaboración propia con datos de Hermes y Quipu, corte {c['corte']}."
    for t in TABLAS:
        base = mzl if t.sede else carpeta
        if base is None:
            continue
        df = _df_tabla(t, base)
        if df is not None:
            (gen / f"tab_{t.clave}.tex").write_text(tabla_tex(df, t.titulo, t.nota, f"tab:{t.clave}", fuente), encoding="utf-8")
    (gen / "tab_diccionario.tex").write_text(tabla_tex(
        tabla_diccionario(), "Diccionario de las variables de análisis",
        "Columnas de origen en Hermes en mayúsculas. Meses de 30 días, como en la Matriz de Seguimiento.",
        "tab:diccionario", "elaboración propia."), encoding="utf-8")
    for f in FIGURAS:
        base = mzl if f.sede else carpeta
        if base is None:
            continue
        origen = base / MODULOS[f.mod] / f.archivo
        if origen.exists():
            shutil.copy(origen, figs / f"{f.clave}.png")
            (gen / f"fig_{f.clave}.tex").write_text(figura_tex(f"{f.clave}.png", f.titulo, f.nota, f"fig:{f.clave}", fuente, f.alto),
                                                    encoding="utf-8")
    return destino


def _carpeta_reciente(salidas: Path, patron: str) -> Path | None:
    c = sorted(p for p in salidas.glob(patron) if p.is_dir())
    return c[-1] if c else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exporta cifras, tablas y figuras a documento/ (LaTeX)")
    ap.add_argument("--resultados", help="carpeta de resultados nacionales (por defecto, la más reciente)")
    ap.add_argument("--sede", help="carpeta de resultados de Manizales para el anexo (por defecto, la más reciente)")
    args = ap.parse_args(argv)
    salidas = RAIZ / "outputs"
    carpeta = Path(args.resultados) if args.resultados else _carpeta_reciente(salidas, "*_NACIONAL")
    if carpeta is None:
        raise SystemExit(f"No hay resultados en {salidas}. Ejecute antes: python -m extension_unal")
    mzl = Path(args.sede) if args.sede else _carpeta_reciente(salidas, "*_MANIZALES")
    print("Exportado a:", exportar(carpeta, mzl), "| nacional:", carpeta.name, "| anexo:", mzl.name if mzl else "sin sede")


if __name__ == "__main__":
    main()
