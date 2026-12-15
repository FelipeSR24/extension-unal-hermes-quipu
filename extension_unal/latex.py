"""Exporta los resultados al documento en LaTeX (carpeta documento/).

Uso (después de python -m extension_unal):
    python -m extension_unal.latex
    python -m extension_unal.latex --resultados outputs/20261104_NACIONAL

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
MODULOS = {"M0": "M0_datos", "M1": "M1_tiempo", "M2": "M2_actores", "M3": "M3_alerta",
           "M4": "M4_portafolio", "M5": "M5_dependencia", "M6": "M6_serie"}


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


SEDES_TITULO = {"BOGOTA": "Bogotá", "MEDELLIN": "Medellín", "MANIZALES": "Manizales", "PALMIRA": "Palmira",
                "AMAZONIA": "Amazonia", "ORINOQUIA": "Orinoquia", "CARIBE": "Caribe", "LA_PAZ": "La Paz",
                "LA PAZ": "La Paz", "TUMACO": "Tumaco", "OTRAS SEDES": "Otras sedes"}
_SEDES_RE = re.compile("|".join(sorted(SEDES_TITULO, key=len, reverse=True)))


def _presentar(v: str) -> str:
    """Nombres propios en mayúscula/minúscula normal con tildes (Manizales, Bogotá)."""
    return _SEDES_RE.sub(lambda m: SEDES_TITULO[m.group(0)], v)


_NUMEROSA = re.compile(r"^\s*[<>]?\s*[+-]?[\d.,]+(\s*a\s*[+-]?[\d.,]+)?(\s*%)?\s*$")


def _parece_numerica(col: pd.Series) -> bool:
    """Columna de texto cuyos valores son números o intervalos ya formateados: se alinea a la derecha."""
    vals = [str(v).strip() for v in col if pd.notna(v) and str(v).strip() not in ("", "nan")]
    return bool(vals) and all(_NUMEROSA.match(v) for v in vals)


def _celda(v) -> str:
    if isinstance(v, str):
        return tex(_presentar(v)).replace(r"\_", r"\_\allowbreak{}")
    return num(v) if pd.notna(v) else ""


def _ancho_columnas(df: pd.DataFrame) -> tuple[str, list[int]]:
    """Columnas cortas alineadas (r si son números, l si son texto) y columnas de texto largo con
    ancho proporcional (X, sin justificar). El ancho de una columna lo fijan sus valores y la palabra
    más larga del encabezado: así el encabezado se parte en líneas y no ensancha la tabla."""
    specs, anchos = [], []
    for c in df.columns:
        valores = max([len(_celda(v)) for v in df[c]] + [1])
        palabra = max(len(w) for w in str(c).replace("_", " ").split() or [""])
        ancho = max(valores, palabra, 4)
        numerica = pd.api.types.is_numeric_dtype(df[c]) or _parece_numerica(df[c])
        if ancho <= 24:
            specs.append("r" if numerica else "l")
        else:
            specs.append(r">{\raggedright\arraybackslash}X")
        anchos.append(min(ancho, 24))
    if not any("X" in sp for sp in specs):   # que la tabla ocupe el ancho de la página
        k = int(np.argmax(anchos))
        specs[k] = r">{\raggedright\arraybackslash}X"
    return "".join(specs), anchos


def _tex_enc(nombre: str) -> str:
    """Escapa el encabezado conservando los tramos en modo matemático ($...$)."""
    partes = str(nombre).replace("_", " ").split("$")
    return "".join(f"${t}$" if i % 2 else tex(t) for i, t in enumerate(partes))


def _encabezado(nombre: str, ancho: int) -> str:
    """Encabezado partido en líneas de hasta `ancho` caracteres (tabular anidado)."""
    palabras, lineas, actual = _tex_enc(nombre).split(), [], ""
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


_PRIN = "Liquidado dentro del plazo registrado (60 días o 6 meses)"


def _no_dentro(df):
    return df[df["clase_con_sobredispersion"] != "Dentro de lo esperado"]


ACTOR = {"nivel": "Nivel", "actor": "Actor", "proyectos": "Proyectos",
         "observado_IC95": "Liquidados a tiempo, % (IC 95 %)",
         "esperado_%": "Esperado (%)", "O/E_IC95": "O/E (IC 95 % exacto)",
         "clase_con_sobredispersion": "Clase"}
_CLASES_CORTAS = {"Mejor de lo esperado (99,8 %)": "Mejor (99,8 %)", "Mejor de lo esperado (95 %)": "Mejor (95 %)",
                  "Dentro de lo esperado": "Dentro", "Peor de lo esperado (95 %)": "Peor (95 %)",
                  "Peor de lo esperado (99,8 %)": "Peor (99,8 %)"}
DIAG = {"supuesto": "Supuesto", "prueba": "Prueba", "hipotesis_nula": "H0", "estadistico": "Estadístico",
        "p_valor": "p", "cumple_supuesto": "¿Se cumple?"}


# Tablas en el orden del documento (la tabla 1, objetivo-módulo-método, está escrita en main.tex)
TABLAS: list[T] = [
    # --- 6.1 M0: datos e integración (tablas 2 a 5) ------------------------------------------
    T("calidad", "M0", "_calidad", "Calidad del cruce entre Hermes y Quipu y del evento de liquidación",
      "IC de Wilson para las proporciones; kappa de Cohen del estado liquidado (sí o no). "
      "Quipu se exportó el 3/11/2026, un día antes del corte de Hermes.", None),
    T("poblacion", "M1", "poblacion", "Construcción de la población de análisis (M1, M2 y M3)",
      "La mediana sin censura usa solo los liquidados; se reporta para contrastarla con Kaplan-Meier.",
      {"paso": "Paso", "proyectos": "Proyectos"}),
    T("numericas", "M0", "_numericas", "Variables cuantitativas: tendencia central, dispersión, forma y atípicos",
      "Atípicos por la regla de Tukey (fuera de Q1 - 1,5 RIC y Q3 + 1,5 RIC). La fila de Kaplan-Meier da cuartiles con censura.", None),
    # --- 6.2.1 M1: tiempo hasta la liquidación (tablas 6 a 9) --------------------------------
    T("km", "M1", "_km", "Tiempo hasta la liquidación (Kaplan-Meier) y proporción liquidada a tiempo",
      "Mediana en días desde el fin de la ejecución; porcentaje liquidado a 6, 12 y 24 meses (meses de 30 días). "
      "El porcentaje a tiempo es sobre los proyectos cuyo plazo ya venció (IC de Wilson).", None),
    T("logrank", "M1", "_logrank", "Pruebas log-rank sin estratificar y estratificadas por modalidad",
      "La versión estratificada compara los grupos dentro de cada modalidad.", None),
    T("supuestos_m1", "M1", "_supuestos", "Supuesto de riesgos proporcionales del modelo de Cox y elección de la distribución AFT",
      "Riesgos proporcionales: prueba de Grambsch-Therneau sobre los residuos de Schoenfeld (tiempo por rangos), "
      "p mínimo entre las categorías de cada variable. Distribución AFT: menor AIC; pendiente de Cox-Snell cercana a 1 "
      "indica buen ajuste.", None),
    T("aft", "M1", "_aft", "Modelo AFT log-logístico: razones de tiempo con IC 95 % del modelo y robusto por director",
      "Razón de tiempo > 1: se tarda más que la referencia. IC robusto: bootstrap de 200 réplicas remuestreando directores.", None),
    # --- 6.2.2 M2: actores (tablas 10 y 11) --------------------------------------------------
    T("ajuste_m2", "M2", "modelo_ajuste", "Modelo logístico de ajuste por tipo de proyecto: diagnóstico",
      "Hosmer-Lemeshow con 10 grupos; diferencia máxima entre lo observado y lo esperado por decil, en puntos "
      "porcentuales. El modelo solo aporta probabilidades esperadas; la dependencia entre proyectos la recoge phi.",
      {"modelo": "Modelo", "proyectos": "Proyectos", "eventos_por_parametro": "Eventos por parámetro",
       "AUC": "AUC", "hosmer_lemeshow_p": "p Hosmer-Lemeshow", "max_dif_deciles_puntos": "Dif. máx. por decil",
       "VIF_maximo": "VIF máximo"}),
    T("actores", "M2", "_actores", "Sedes y facultades frente a lo esperado por su tipo de proyectos",
      "O/E: observados entre esperados; IC exacto por inversión de la prueba Poisson-binomial. La clase usa los "
      "límites ampliados por la sobredispersión phi: «Mejor (99,8 %)» = mejor de lo esperado fuera del límite de "
      "99,8 %, «Dentro» = dentro de lo esperado. Todas las sedes evaluadas; de las facultades, solo las que quedan "
      "fuera de lo esperado.", None),
    # --- 6.2.3 M3: alerta temprana (tablas 12 y 13) ------------------------------------------
    T("eleccion_m3", "M3", "_eleccion", "Validación interna: selección de variables y del modelo final",
      "Ajuste con fin antes de 2021; validación con 2021-2022. El complejo reemplaza a la referencia solo si la "
      "diferencia de índice C tiene IC 95 % bootstrap que excluye 0. La muestra de prueba no interviene.", None),
    T("prueba_m3", "M3", "_prueba", "Desempeño en la muestra de prueba (terminados desde 2023), evaluado una sola vez",
      "Índice C con IC 95 % bootstrap. En cada momento del semáforo: solo proyectos que ya cumplieron esa fecha; "
      "Brier (0 = perfecto) y calibración (pendiente 1 e intercepto 0 = bien calibrado).", None),
    # --- 6.3.1 M4: portafolio, concentración y puente (tablas 14 a 16) -----------------------
    T("portafolio", "M4", "portafolio", "Portafolio de servicios de extensión desde 2018",
      "Valor en SMMLV del año de inicio.",
      {"servicio": "Tipo de servicio", "proyectos": "Proyectos", "%_proyectos": "Proyectos (%)",
       "valor_total_smmlv": "Valor total (SMMLV)", "%_valor": "Valor (%)",
       "valor_mediano_smmlv": "Valor mediano (SMMLV)", "valor_medio_smmlv": "Valor medio (SMMLV)"}),
    T("anova", "M4", "anova_valor", "Diferencias del valor (logaritmo, SMMLV) entre tipos de servicio: pruebas y supuestos",
      "Análisis observacional. Como Levene rechaza varianzas iguales, la decisión usa Welch; Kruskal-Wallis y la "
      "prueba de Wald con errores robustos por director la contrastan.",
      {"prueba": "Prueba", "estadistico": "Estadístico", "p_valor": "p", "lectura": "Lectura"}),
    T("puente", "M4", "puente", "Puente con la Parte I: valor pendiente de liquidar en los actores de mayor valor",
      "Población de M1 (cohorte de cierre); pendiente: plazo vencido y sin liquidar al corte. Top 10 %: actores de "
      "mayor valor total. El nivel de entidades usa solo los proyectos con entidad contratante registrada; por eso "
      "sus totales difieren de los del nivel de directores.",
      {"nivel": "Nivel", "actores": "Actores", "top_10%_actores": "Top 10 % (n)",
       "valor_total_smmlv": "Valor total (SMMLV)", "%_del_valor_total_en_top10": "% del valor total en el top 10 %",
       "proyectos_pendientes": "Proyectos pendientes", "valor_pendiente_smmlv": "Valor pendiente (SMMLV)",
       "%_del_valor_pendiente_en_top10": "% del pendiente en el top 10 %"}),
    # --- 6.3.2 M5: dependencia (tabla 17) -----------------------------------------------------
    T("estructura", "M5", "estructura", "Estructura de la red director-entidad", "",
      {"medida": "Medida", "valor": "Valor"}),
    # --- 6.3.3 M6: evolución mensual (tablas 18 a 22) ----------------------------------------
    T("identificacion_m6", "M6", "_identificacion", "Pruebas de raíz unitaria y estacionariedad de la serie",
      "ADF y Phillips-Perron al 1 % (H0: raíz unitaria); KPSS (H0: estacionaria), sobre el logaritmo de la serie "
      "sin los efectos mensuales. La ruta de identificación que sigue a estas pruebas se describe en el texto.", None),
    T("coef_m6", "M6", "_coef", "Coeficientes del modelo final (errores estándar robustos)",
      "Variable dependiente: logaritmo del valor mensual. Efectos mensuales frente a enero.", None),
    T("diag_m6", "M6", "diagnostico", "Validación de los supuestos de los residuos del modelo final", "", DIAG),
    T("candidatos_m6", "M6", "candidatos_intervencion", "Efecto de la intervención de 2020 en los candidatos válidos",
      "Candidatos con residuos sin autocorrelación, coeficientes ARMA significativos y raíces fuera del círculo "
      "unitario. Efecto en millones de pesos constantes por mes, al nivel medio de la serie.",
      {"modelo": "Modelo", "AICc_entrenamiento": "AICc", "efecto_%": "Efecto (%)", "efecto_millones_mes": "Efecto (millones/mes)",
       "efecto_ic95": "IC 95 %", "p_valor": "p", "dentro_de_2_AICc": "$\\Delta$AICc $\\le$ 2", "elegido": "Elegido"}),
    T("validacion_m6", "M6", "_validacion", "Validación del pronóstico: último año y origen móvil",
      "Año de validación: septiembre de 2025 a agosto de 2026, no usado para estimar (MAE y RMSE en millones). "
      "Origen móvil: 24 orígenes con ventana creciente; Diebold-Mariano con la corrección de Harvey, Leybourne y "
      "Newbold (1997) frente a Holt-Winters (negativo: menor error del modelo).", None),
]


def _tabla_calidad(carpeta: Path) -> pd.DataFrame | None:
    ind = hoja(carpeta, "M0", "indicadores_clave")
    ev = hoja(carpeta, "M1", "evento_quipu")
    if ind is None:
        return None
    v = dict(zip(ind.iloc[:, 0].astype(str).str.strip(), ind.iloc[:, 1].astype(str)))
    filas = []
    for k, nombre in (("Proyectos en Hermes (sin pruebas)", "Proyectos en Hermes (sin registros de prueba)"),
                      ("Proyectos en Quipu (empresa + código)", "Proyectos en Quipu (llave empresa + código)"),
                      ("Proyectos en ambos sistemas", "Proyectos en ambos sistemas"),
                      ("Quipu de extensión con pareja en Hermes", "Quipu de extensión con pareja en Hermes, % (IC 95 %)"),
                      ("Hermes establecidos con código Quipu encontrados en Quipu",
                       "Hermes establecidos con código, encontrados en Quipu, % (IC 95 %)"),
                      ("Kappa de Cohen, estado liquidado (IC 95 %)", "Kappa de Cohen del estado liquidado (IC 95 %)"),
                      ("Proyectos con estado inconsistente (IC 95 %)", "Proyectos cruzados con estado inconsistente, n y % (IC 95 %)")):
        val = next((a_espanol(val) for kk, val in v.items() if kk.startswith(k)), None)
        if val is not None:
            filas.append({"Medida": nombre, "Valor": val})
    if ev is not None:
        t = ev.iloc[0]
        filas += [
            {"Medida": "Censurados en Hermes que ya figuran LIQUIDADOS en Quipu",
             "Valor": f"{num(t['censurados_liquidados_en_quipu'], 0)} de {num(t['censurados'], 0)}"},
            {"Medida": "Liquidados en Hermes que siguen ACTIVOS en Quipu",
             "Valor": f"{num(t['liquidados_activos_en_quipu'], 0)} de {num(t['liquidados'], 0)}"},
            {"Medida": "Proyectos de la población sin registro en Quipu", "Valor": num(t["sin_registro_en_quipu"], 0)},
        ]
    return pd.DataFrame(filas)


def _tabla_km(carpeta: Path) -> pd.DataFrame | None:
    c = hoja(carpeta, "M1", "curvas")
    p = hoja(carpeta, "M1", "plazo")
    if c is None:
        return None
    t = pd.DataFrame({"Grupo": c["grupo"], "Proyectos": c["proyectos"], "Liquidados": c["liquidados"],
                      "Mediana (días)": c["mediana_dias"],
                      "IC 95 %": c["mediana_ic95"].map(a_espanol),
                      "6 meses (%)": c["liquidado_6m_%"], "12 meses (%)": c["liquidado_12m_%"],
                      "24 meses (%)": c["liquidado_24m_%"]})
    if p is not None:
        pp = p.set_index("grupo")
        t["Plazo vencido"] = t["Grupo"].map(pp["proyectos_con_plazo_vencido"])
        t["A tiempo, % (IC 95 %)"] = t["Grupo"].map(pp["a_tiempo_IC95"].map(a_espanol))
    return t


def _tabla_logrank(carpeta: Path) -> pd.DataFrame | None:
    lr = hoja(carpeta, "M1", "logrank")
    le = hoja(carpeta, "M1", "logrank_estratificado")
    if lr is None:
        return None
    t = pd.DataFrame({"Variable": lr["variable"], "Grupos": lr["grupos"],
                      "chi2": lr["chi2"], "gl": lr["gl"], "p": lr["p_valor"]})
    if le is not None:
        ee = le.set_index("variable")
        t["chi2 estratificada"] = t["Variable"].map(ee["chi2_estratificada_por_modalidad"])
        t["p estratificada"] = t["Variable"].map(ee["p_estratificada"])
    return t


def _tabla_aft(carpeta: Path) -> pd.DataFrame | None:
    m = hoja(carpeta, "M1", "modelo")
    r = hoja(carpeta, "M1", "robustez_director")
    if m is None:
        return None
    m = m.copy()
    rr = (r.assign(categoria=r["categoria"].fillna("")).set_index(["variable", "categoria"])
          ["ic95_robusto_director"] if r is not None else None)
    filas, vista = [], None
    for _, f in m.iterrows():
        cat = "" if pd.isna(f["categoria"]) else str(f["categoria"])
        ref = ""
        if " (vs " in cat:
            cat, ref = cat.rsplit(" (vs ", 1)
            ref = ref[:-1] if ref.endswith(")") else ref
        if f["variable"] != vista:
            vista = f["variable"]
            filas.append({"Categoría": "§ " + (f"{vista} (referencia: {ref})" if ref else vista),
                          "Razón de tiempo": "", "IC 95 % del modelo": "",
                          "IC 95 % robusto por director": "", "p": np.nan})
        robusto = ""
        if rr is not None:
            robusto = str(rr.get((f["variable"], "" if pd.isna(f["categoria"]) else f["categoria"]), ""))
        filas.append({"Categoría": cat or "Por cada año más reciente",
                      "Razón de tiempo": num(f["razon_de_tiempo"], 2),
                      "IC 95 % del modelo": f"{num(f['ic95_inf'], 2)} a {num(f['ic95_sup'], 2)}",
                      "IC 95 % robusto por director": a_espanol(robusto) if robusto not in ("", "nan") else "",
                      "p": f["p_valor"]})
    return pd.DataFrame(filas)

def _tabla_actores(carpeta: Path) -> pd.DataFrame | None:
    sd = hoja(carpeta, "M2", "sedes")
    fa = hoja(carpeta, "M2", "facultades")
    if sd is None:
        return None
    sd = sd.assign(nivel="Sede")
    partes = [sd]
    if fa is not None:
        f = _no_dentro(fa).assign(nivel="Facultad")
        f["actor"] = f["actor"].astype(str).str.replace(r"^[A-ZÁÉÍÓÚÑ_]+ - ", "", regex=True)
        partes.append(f)
    t = pd.concat(partes, ignore_index=True)
    t["clase_con_sobredispersion"] = t["clase_con_sobredispersion"].map(_CLASES_CORTAS).fillna(t["clase_con_sobredispersion"])
    return t[[c for c in ACTOR if c in t.columns]].rename(columns=ACTOR)

def _tabla_eleccion(carpeta: Path) -> pd.DataFrame | None:
    sel = hoja(carpeta, "M3", "seleccion_variables")
    ele = hoja(carpeta, "M3", "eleccion_modelo")
    if sel is None or ele is None:
        return None
    filas = [{"Candidato": "§ Selección del conjunto de variables (AFT log-logística en todos)",
              "Índice C en la validación": "", "IC 95 %": "", "Diferencia frente a la referencia (IC 95 %)": "",
              "Elegido": ""}]
    filas += [{"Candidato": r["conjunto_de_variables"], "Índice C en la validación": num(r["indice_C_validacion"], 3),
               "IC 95 %": "", "Diferencia frente a la referencia (IC 95 %)": "", "Elegido": ""}
              for _, r in sel.iterrows()]
    filas.append({"Candidato": "§ Elección del modelo final (conjunto elegido, distribución por AIC)",
                  "Índice C en la validación": "", "IC 95 %": "", "Diferencia frente a la referencia (IC 95 %)": "",
                  "Elegido": ""})
    for _, r in ele.iterrows():
        nombre = ("Referencia (solo tipo de proyecto)" if str(r["modelo"]).startswith("Referencia")
                  else "AFT, tipo + contrato (distribución por AIC)")
        dif = r.get("diferencia_vs_referencia", "")
        filas.append({"Candidato": nombre, "Índice C en la validación": num(r["indice_C_validacion_interna"], 3),
                      "IC 95 %": a_espanol(str(r["C_IC95"])),
                      "Diferencia frente a la referencia (IC 95 %)": "" if pd.isna(dif) else a_espanol(str(dif)),
                      "Elegido": "" if pd.isna(r.get("elegido")) else str(r.get("elegido"))})
    return pd.DataFrame(filas)

def _tabla_prueba(carpeta: Path) -> pd.DataFrame | None:
    de = hoja(carpeta, "M3", "desempeno")
    mo = hoja(carpeta, "M3", "momentos")
    if de is None:
        return None

    def nombre(m):
        return "Referencia (solo tipo de proyecto)" if str(m).startswith("Referencia") else "AFT, tipo + contrato"

    def orden(df):
        return df.sort_values(df.columns[0], key=lambda c: c.astype(str).str.startswith("Referencia"))

    filas = [{"Momento": "§ Toda la prueba: índice C de concordancia (IC 95 %)"}]
    for _, r in orden(de).iterrows():
        filas.append({"Momento": "", "Modelo": nombre(r["modelo"]), "Proyectos": "",
                      "AUC o C (IC 95 %)": f"{num(r['indice_C'], 3)} ({a_espanol(str(r['C_IC95']))})",
                      "Brier": "", "Pendiente": "", "Intercepto": ""})
    if mo is not None:
        for momento in mo["momento"].unique():
            filas.append({"Momento": "§ " + str(momento).replace("plazo normativo", "plazo registrado")})
            g = mo[mo["momento"] == momento]
            for _, r in orden(g.assign(_m=g["modelo"])).iterrows():
                filas.append({"Momento": "", "Modelo": nombre(r["modelo"]), "Proyectos": num(r["proyectos"], 0),
                              "AUC o C (IC 95 %)": num(r["AUC"], 3), "Brier": num(r["Brier"], 3),
                              "Pendiente": num(r["pendiente_calibracion"], 2),
                              "Intercepto": num(r["intercepto_calibracion"], 2)})
    t = pd.DataFrame(filas).fillna("")
    return t[["Momento", "Modelo", "Proyectos", "AUC o C (IC 95 %)", "Brier", "Pendiente", "Intercepto"]]

def _tabla_identificacion(carpeta: Path) -> pd.DataFrame | None:
    ra = hoja(carpeta, "M6", "raiz_unitaria")
    if ra is None:
        return None
    return pd.DataFrame({"Serie": ra["serie"], "Prueba": ra["prueba"],
                         "Estadístico": ra["estadistico"], "p": ra["p_valor"],
                         "Decisión": ra["conclusion"]})

def _tabla_validacion(carpeta: Path) -> pd.DataFrame | None:
    va = hoja(carpeta, "M6", "validacion")
    dm = hoja(carpeta, "M6", "origen_movil", 1)
    if va is None:
        return None
    filas = [{"Evaluación": "Último año", "Modelo u horizonte": r["modelo"], "MAE": num(r["MAE"], 0),
              "RMSE": num(r["RMSE"], 0), "MAPE (%)": num(r["MAPE_%"], 1), "DM (HLN)": "", "p": ""}
             for _, r in va.iterrows()]
    if dm is not None:
        for _, r in dm.iterrows():
            filas.append({"Evaluación": "Origen móvil vs Holt-Winters", "Modelo u horizonte": f"h = {int(r['horizonte_meses'])} meses",
                          "MAE": "", "RMSE": "", "MAPE (%)": "",
                          "DM (HLN)": num(r["estadistico_DM_HLN"], 2), "p": num(r["p_valor"], 3)})
    return pd.DataFrame(filas)


def _tabla_pronostico(carpeta: Path) -> pd.DataFrame | None:
    p = hoja(carpeta, "M6", "pronostico")
    if p is None:
        return None
    return pd.DataFrame({"Mes": p["periodo"].astype(str), "Pronóstico": p["pronostico"],
                         "IC 95 % del modelo": [f"{num(a, 0)} a {num(c, 0)}" for a, c in zip(p["li_95"], p["ls_95"])]})


def _fmt_fila(v, m) -> str:
    """Formato por fila: decimales según la magnitud típica de la fila."""
    if pd.isna(v):
        return ""
    d = 2 if m < 10 else (1 if m < 1000 else 0)
    return num(float(v), d)


def _tabla_numericas(carpeta: Path) -> pd.DataFrame | None:
    n = hoja(carpeta, "M0", "descriptivo")
    if n is None:
        return None
    filas = []
    for _, r in n.iterrows():
        stats = ["media", "desv_estandar", "Q1", "mediana", "Q3", "maximo"]
        m = max(abs(pd.to_numeric(r[c], errors="coerce")) for c in stats if pd.notna(r[c]))
        fila = {"Variable (unidad)": f"{r['variable']} ({r['unidad']})",
                "n": num(r["n"], 0), "Faltantes": num(r["faltantes"], 0)}
        for c, nom in zip(stats, ["Media", "DE", "Q1", "Mediana", "Q3", "Máximo"]):
            fila[nom] = _fmt_fila(r[c], m)
        fila["Asimetría"] = "" if pd.isna(r["asimetria"]) else num(float(r["asimetria"]), 2)
        fila["Atípicos (%)"] = "" if pd.isna(r["%_atipicos"]) else num(float(r["%_atipicos"]), 1)
        filas.append(fila)
    return pd.DataFrame(filas)


def _tabla_supuestos(carpeta: Path) -> pd.DataFrame | None:
    su = hoja(carpeta, "M1", "supuestos")
    if su is None:
        return None
    vacia = {"Variable o modelo": "", "p": np.nan, "Resultado": "", "AIC": np.nan,
             "Pendiente de Cox-Snell": np.nan}
    filas = [dict(vacia, **{"Variable o modelo": "§ Riesgos proporcionales (Cox; Grambsch-Therneau)"})]
    ph = su[su["prueba"].astype(str).str.startswith("Riesgos")]
    for _, r in ph.iterrows():
        filas.append(dict(vacia, **{"Variable o modelo": r["variable"], "p": r["p_valor_min"],
                                    "Resultado": "Se cumple" if r["cumple_5pct"] == "Sí" else "No se cumple"}))
    filas.append(dict(vacia, **{"Variable o modelo": "§ Elección de la distribución AFT (menor AIC)"}))
    aft = su[su["variable"].astype(str).str.startswith("AFT")]
    for _, r in aft.iterrows():
        filas.append(dict(vacia, **{"Variable o modelo": r["variable"],
                                    "Resultado": "Elegida" if r["cumple_5pct"] == "Elegido" else "",
                                    "AIC": float(r["AIC"]),
                                    "Pendiente de Cox-Snell": float(r["pendiente_cox_snell"])}))
    return pd.DataFrame(filas)


def _tabla_coef(carpeta: Path) -> pd.DataFrame | None:
    co = hoja(carpeta, "M6", "coeficientes")
    if co is None:
        return None

    def fino(v):
        return "" if pd.isna(v) else num(float(v), 3 if abs(v) < 1 else 2)
    return pd.DataFrame({"Parámetro": co["parametro"],
                         "Estimación": co["estimacion"].map(fino),
                         "EE": co["error_estandar"].map(fino),
                         "IC 95 %": [f"{fino(a)} a {fino(b)}" if pd.notna(a) else ""
                                     for a, b in zip(co["ic95_inf"], co["ic95_sup"])],
                         "p": co["p_valor"]})


ESPECIALES = {"_calidad": _tabla_calidad, "_km": _tabla_km, "_logrank": _tabla_logrank, "_aft": _tabla_aft,
              "_actores": _tabla_actores, "_eleccion": _tabla_eleccion, "_prueba": _tabla_prueba,
              "_identificacion": _tabla_identificacion, "_validacion": _tabla_validacion,
              "_numericas": _tabla_numericas, "_supuestos": _tabla_supuestos, "_coef": _tabla_coef}


@dataclass
class F:
    clave: str
    mod: str
    archivo: str
    titulo: str
    nota: str = ""
    alto: float = 0.42                      # fracción de la altura del texto


FIGURAS: list[F] = [
    F("m0_valor", "M0", "1_valor_y_duracion.png", "Distribución del valor (logaritmo) y de la duración de la ejecución"),
    F("m1_km", "M1", "1_liquidacion.png", "Liquidación acumulada desde el fin de la ejecución (Kaplan-Meier): total y por modalidad",
      "Bandas: IC 95 %. Líneas punteadas: plazos de 60 y 180 días."),
    F("m1_coxsnell", "M1", "2_diagnostico_cox_snell.png", "Residuos de Cox-Snell de las tres distribuciones AFT"),
    F("m1_bosque", "M1", "3_modelo_factores.png", "Razones de tiempo del modelo AFT: IC 95 % del modelo y robusto por director",
      "Línea gruesa: IC del modelo; línea fina con topes: IC robusto por director (bootstrap por conglomerados). "
      "Gris: el IC robusto incluye 1, es decir, no significativo al 5 % con la inferencia que usan las conclusiones.", alto=0.8),
    F("m2_embudo", "M2", "1_embudo_sede.png", "Gráfico de embudo por sede",
      "La posición de cada sede deja su misma cola exacta Poisson-binomial; color: clase con sobredispersión."),
    F("m3_categorias", "M3", "1_categorias_pronostico_vs_observado.png",
      "Categorías de la Matriz en la prueba: pronóstico frente a observado"),
    F("m4_lorenz", "M4", "1_lorenz.png", "Curva de Lorenz: concentración del valor entre entidades y entre directores",
      "Gini con IC 95 % por bootstrap: {gini_entidades} ({gini_entidades_ic}) entre entidades y "
      "{gini_directores} ({gini_directores_ic}) entre directores."),
    F("m5_fragilidad", "M5", "1_fragilidad.png", "Fragilidad de la red: retiro dirigido de directores frente a retiros al azar",
      "Banda: IC 95 % de percentiles de 100 retiros al azar."),
    F("m6_serie", "M6", "1_serie.png", "Valor contratado en ejecución por mes, en millones de pesos constantes",
      "Reparto diario uniforme del valor de cada contrato entre su inicio y su fin; área sombreada: abril a agosto de 2020."),
    F("m6_fac", "M6", "2_fac_facp.png", "Funciones de autocorrelación simple y parcial"),
    F("m6_pronostico", "M6", "3_pronostico.png", "Validación en el último año y pronóstico a 12 meses",
      "Millones de pesos constantes; intervalos de predicción de 80 % y 95 %."),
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


def cifras(carpeta: Path) -> dict[str, str]:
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
    # --- M0: integración y descriptivo
    ind = hoja(carpeta, "M0", "indicadores_clave")
    if ind is not None:
        v = dict(zip(ind.iloc[:, 0].astype(str).str.strip(), ind.iloc[:, 1].astype(str)))
        def busca(pref):
            return next((a_espanol(val) for k, val in v.items() if k.strip(". ").startswith(pref)), None)
        for k, pref in {"n_hermes": "Proyectos en Hermes", "n_establecidos": "establecidos", "n_formulacion": "en formulación",
                        "n_no_vigentes": "no vigentes", "n_quipu": "Proyectos en Quipu", "n_ambos": "Proyectos en ambos",
                        "cobertura_quipu": "Quipu de extensión con pareja", "cobertura_hermes": "Hermes establecidos con código",
                        "kappa": "Kappa de Cohen", "inconsistentes": "Proyectos con estado inconsistente"}.items():
            poner(k, lambda pref=pref: busca(pref))
    cob = hoja(carpeta, "M0", "cobertura")
    if cob is not None:
        def _peq():
            x = cob[(cob["sede"] != "TOTAL") & (cob["proyectos_quipu_extension"] < 300) & (cob["proyectos_quipu_extension"] > 0)].copy()
            x["_v"] = x["con_pareja_en_hermes_IC95"].astype(str).str.extract(r"^([\d.]+)")[0].astype(float)
            return x.sort_values("_v")
        def rango():
            x = _peq()
            return f"{num(x['_v'].min(), 0)}~\\% y {num(x['_v'].max(), 0)}~\\%"
        poner("cobertura_pequenas", rango)
        poner("cob_min_sede", lambda: _presentar(str(_peq().iloc[0]["sede"])))
        poner("cob_max_sede", lambda: _presentar(str(_peq().iloc[-1]["sede"])))
        poner("cob_min", lambda: f"{num(_peq()['_v'].min(), 0)}~\\%")
        poner("cob_max", lambda: f"{num(_peq()['_v'].max(), 0)}~\\%")
    # --- M1: tiempo hasta la liquidación
    pob = hoja(carpeta, "M1", "poblacion")
    if pob is not None:
        p_ = dict(zip(pob["paso"], pob["proyectos"]))
        for k, nombre in {"m1_n": "Sin fechas inconsistentes (liquidación antes del fin)", "m1_liquidados": "Liquidados (evento)",
                          "m1_censurados": "No liquidados al corte (censurados)", "m1_excluidos": "Excluidos por fechas inconsistentes",
                          "m1_mediana_liq": "Mediana de días entre los liquidados (sin censura)"}.items():
            poner(k, lambda nombre=nombre: num(p_[nombre], 0))
    cur = hoja(carpeta, "M1", "curvas")
    if cur is not None:
        t = cur.iloc[0]
        c["m1_mediana"] = num(t["mediana_dias"], 0)
        c["m1_mediana_ic"] = a_espanol(str(t["mediana_ic95"]))
        for m in (6, 12, 24):
            c[f"m1_liq_{m}m"] = _pct(t[f"liquidado_{m}m_%"])
    pl = hoja(carpeta, "M1", "plazo")
    if pl is not None:
        t = pl.iloc[0]
        txt = str(t["a_tiempo_IC95"])
        c["cumplimiento"] = a_espanol(txt.split(" (")[0]).replace(" %", "~\\%")
        c["cumplimiento_ic"] = a_espanol(txt.split("(")[1].rstrip(")"))
        c["n_plazo"] = num(t["proyectos_con_plazo_vencido"], 0)
        c["n_a_tiempo"] = num(t["liquidados_a_tiempo"], 0)
    aj = hoja(carpeta, "M1", "ajuste")
    if aj is not None:
        c["m1_C"] = num(aj.iloc[0]["indice_C"], 3)
    mod = hoja(carpeta, "M1", "modelo")
    rob = hoja(carpeta, "M1", "robustez_director")
    if mod is not None:
        for k, (var, cat) in {"sa": ("Modalidad", "Servicios académicos"), "q4": ("Valor del proyecto", "Q4"),
                              "q3": ("Valor del proyecto", "Q3"), "sindato": ("Valor del proyecto", "Sin dato"),
                              "palmira": ("Sede o facultad", "PALMIRA"), "manizales": ("Sede o facultad", "MANIZALES"),
                              "plazo60": ("Plazo registrado", "60 días"), "mas12": ("Duración de la ejecución", "Más de 12"),
                              "uab": ("Origen de la propuesta", "Iniciativa de la UAB"),
                              "propia": ("Origen de la propuesta", "Iniciativa propia")}.items():
            f = _rt(mod, var, cat)
            if f is None:
                continue
            c[f"rt_{k}"] = num(f["razon_de_tiempo"], 2)
            c[f"rt_{k}_ic"] = _ic(f["ic95_inf"], f["ic95_sup"])
            if rob is not None:
                g = _rt(rob, var, cat)
                if g is not None:
                    c[f"rt_{k}_icr"] = a_espanol(str(g["ic95_robusto_director"]))
    ev = hoja(carpeta, "M1", "evento_quipu")
    if ev is not None:
        t = ev.iloc[0]
        c["ev_cen_liq"] = num(t["censurados_liquidados_en_quipu"], 0)
        c["ev_liq_act"] = num(t["liquidados_activos_en_quipu"], 0)
        c["ev_cen_liq_pct"] = _pct(t["censurados_liquidados_en_quipu"] / t["censurados"] * 100)
        c["ev_sin_quipu"] = num(t["sin_registro_en_quipu"], 0)
    inm = hoja(carpeta, "M1", "liquidacion_inmediata")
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
    vf = hoja(carpeta, "M1", "valor_faltante")
    if vf is not None:
        c["sin_valor"] = num(vf["sin_valor"].sum(), 0)
        ec_n = vf.loc[vf["modalidad"].astype(str).str.startswith("Educación Continua"), "sin_valor"].sum()
        c["sin_valor_ec_comp"] = _pct(ec_n / vf["sin_valor"].sum() * 100, 0)
        f = vf[vf["modalidad"].astype(str).str.startswith("Educación Continua")]
        if len(f):
            c["sin_valor_ec"] = _pct(f.iloc[0]["%_sin_valor"])
        f = vf[vf["modalidad"].astype(str).str.startswith("Extensión Solidaria")]
        if len(f):
            c["sin_valor_es"] = _pct(f.iloc[0]["%_sin_valor"])
    lr = hoja(carpeta, "M1", "logrank_estratificado")
    if lr is not None:
        f = _fila(lr, "variable", "Origen de la propuesta")
        if f is not None:
            c["lr_origen_p"] = _p(f["p_sin_estratificar"]); c["lr_origen_pe"] = _p(f["p_estratificada"])
    sup = hoja(carpeta, "M1", "supuestos")
    if sup is not None:
        s_ = sup[sup["prueba"].astype(str).str.startswith("Riesgos")]
        c["ph_no_cumplen"] = num(int((s_["cumple_5pct"] == "No").sum()), 0)
        c["ph_total"] = num(len(s_), 0)
        a = sup[sup["variable"].astype(str).str.startswith("AFT")].sort_values("AIC")
        if len(a):
            c["aft_cox_snell"] = num(a.iloc[0]["pendiente_cox_snell"], 3)
    dl = hoja(carpeta, "M1", "diagnostico_loglog")
    if dl is not None:
        for k, var in (("plazo", "Plazo registrado"), ("mod", "Modalidad")):
            f = dl[dl["variable"] == var]
            if len(f):
                c[f"ll_{k}_r2min"] = num(f["R2"].min(), 3)
                c[f"ll_{k}_pend"] = _ic(f["pendiente"].min(), f["pendiente"].max(), 2)
    cen = hoja(carpeta, "M1", "censurados")
    if cen is not None and "Total" in cen.columns:
        def ult2():
            x = cen[cen["año de fin"].astype(str).isin(["2025", "2026"])]["Total"].sum()
            tot = cen[cen["año de fin"].astype(str) == "Total"]["Total"].iloc[0]
            return _pct(x / tot * 100, 0)
        poner("cen_ult2", ult2)
    cx = hoja(carpeta, "M1", "modalidad_x_plazo")
    if cx is not None:
        def ec60():
            f = cx[cx["modalidad"].astype(str) == "Educación continua"].iloc[0]
            col60 = next(col for col in cx.columns if str(col).startswith("60"))
            return _pct(f[col60] / f["Total"] * 100, 0)
        poner("ec_60dias", ec60)
    # --- M2: actores
    res = hoja(carpeta, "M2", "resumen", 1)
    if res is not None:
        for nivel, k in (("Sede", "sede"), ("Facultad", "facultad"), ("Entidad contratante", "entidad")):
            f = _fila(res, "nivel", nivel)
            if f is not None:
                c[f"phi_{k}"] = num(f["sobredispersion_phi"], 2)
                c[f"fuera_{k}"] = num(f["atipicos aun con sobredispersion"], 0)
                c[f"fuera_azar_{k}"] = num(f["fuera de lo esperado solo por azar (sin phi)"], 0)
                c[f"eval_{k}"] = num(f["evaluados (n >= 10)"], 0)
                c[f"actores_{k}"] = num(f["actores"], 0)
    dg = hoja(carpeta, "M2", "modelo_ajuste")
    if dg is not None:
        f = dg[dg["modelo"] == "Todos los proyectos"].iloc[0]
        c["m2_auc"] = num(f["AUC"], 3); c["m2_hl_p"] = _p(f["hosmer_lemeshow_p"])
        c["m2_dif_decil"] = num(f["max_dif_deciles_puntos"], 1)
        c["m2_vif"] = num(f["VIF_maximo"], 2); c["m2_epp"] = num(f["eventos_por_parametro"], 0)
    sd = hoja(carpeta, "M2", "sedes")
    if sd is not None:
        f = sd[sd["actor"] == "PALMIRA"]
        if len(f):
            c["palmira_oe"] = a_espanol(str(f.iloc[0]["O/E_IC95"]))
            c["palmira_clase"] = str(f.iloc[0]["clase_con_sobredispersion"]).lower()
        f = sd[sd["actor"] == "BOGOTA"]
        if len(f):
            c["bogota_oe"] = a_espanol(str(f.iloc[0]["O/E_IC95"]))
    # --- M3: alerta temprana
    svar = hoja(carpeta, "M3", "seleccion_variables")
    if svar is not None:
        c["m3a_C_conj"] = num(svar["indice_C_validacion"].max(), 3)
    sel = hoja(carpeta, "M3", "eleccion_modelo")
    if sel is not None:
        f = sel[sel["elegido"].astype(str) == "Sí"].iloc[0]
        ref = sel.iloc[0]
        c["m3a_C_int_ref"] = num(ref["indice_C_validacion_interna"], 3)
        c["m3a_C_int_eleg"] = num(f["indice_C_validacion_interna"], 3)
        c["m3a_dif_int"] = a_espanol(str(f["diferencia_vs_referencia"]))
        c["m3a_tipo"] = "el AFT con tipo de proyecto y contrato" if str(f["modelo"]).startswith("AFT") else str(f["modelo"])
    de = hoja(carpeta, "M3", "desempeno")
    if de is not None:
        f = de[de["elegido"].astype(str) == "Sí"].iloc[0]
        c["m3a_modelo"] = str(f["modelo"]); c["m3a_variables"] = str(f["variables"])
        c["m3a_C"] = num(f["indice_C"], 3); c["m3a_C_ic"] = a_espanol(str(f["C_IC95"]))
        c["m3a_C_ref"] = num(de.iloc[0]["indice_C"], 3)
        c["m3a_dif_prueba"] = a_espanol(str(f["diferencia_vs_referencia"]))
    mo = hoja(carpeta, "M3", "momentos")
    if mo is not None and "m3a_modelo" in c:
        f = mo[mo["modelo"] == c["m3a_modelo"]]
        c["m3a_auc"] = "; ".join(num(a, 2) for a in f["AUC"])
        c["m3a_pend"] = "; ".join(num(a, 2) for a in f["pendiente_calibracion"])
    fu = hoja(carpeta, "M3", "fuga_prorrogas")
    if fu is not None:
        c["fuga_con"] = num(fu.iloc[0]["indice_C"], 3); c["fuga_sin"] = num(fu.iloc[1]["indice_C"], 3)
        c["fuga_con_n"] = num(fu.iloc[0]["proyectos"], 0)
    vg = hoja(carpeta, "M3", "pronostico_vigentes")
    if vg is not None:
        f = _fila(vg, "sede", "Total")
        if f is not None and "prob_media_alta_o_extemporanea_%" in vg.columns:
            c["vig_prob_media"] = _pct(f["prob_media_alta_o_extemporanea_%"])
        poner("vig_total", lambda: num(vg[vg["sede"] != "Total"].drop(columns=["sede", "prob_media_alta_o_extemporanea_%"],
                                                                      errors="ignore").to_numpy(dtype=float).sum() / 2, 0))
    # --- M4: portafolio, concentración y puente
    an0 = hoja(carpeta, "M4", "anova_valor")
    if an0 is not None:
        for k, pref in (("welch", "ANOVA de Welch"), ("wald", "Wald"), ("levene", "Varianzas"), ("kw", "Kruskal"),
                        ("dagostino", "Normalidad")):
            f = an0[an0["prueba"].astype(str).str.startswith(pref)]
            if len(f):
                c[f"{k}_p"] = _p(f.iloc[0]["p_valor"])
    an2 = hoja(carpeta, "M4", "anova_valor", 2)
    if an2 is not None:
        c["eta2"] = num(an2.iloc[0]["eta2"], 3)
        c["eta2_pct"] = _pct(float(an2.iloc[0]["eta2"]) * 100, 0)
    gh = hoja(carpeta, "M4", "anova_valor", 1)
    if gh is not None:
        col = gh.columns[-1]
        c["gh_sig"] = num(int(gh[col].astype(str).isin(["Sí", "True"]).sum()), 0)
        c["gh_total"] = num(len(gh), 0)
    port = hoja(carpeta, "M4", "portafolio")
    if port is not None:
        t = port.iloc[0]
        c["port_top_serv"] = str(t["servicio"])
        c["port_top_valor"] = _pct(t["%_valor"], 0); c["port_top_proy"] = _pct(t["%_proyectos"], 0)
    con = hoja(carpeta, "M4", "concentracion")
    if con is not None:
        c["gini_entidades"] = num(con.iloc[0]["gini"], 2); c["gini_entidades_ic"] = a_espanol(str(con.iloc[0]["gini_IC95"]))
        c["gini_directores"] = num(con.iloc[1]["gini"], 2); c["gini_directores_ic"] = a_espanol(str(con.iloc[1]["gini_IC95"]))
        c["top10_entidades"] = _pct(con.iloc[0]["participacion_top10_%"])
        c["n80_entidades"] = num(con.iloc[0]["cuantos_suman_80%"], 0)
        c["n80_entidades_pct"] = _pct(con.iloc[0]["%_que_suman_80%"], 1)
        c["n80_directores"] = num(con.iloc[1]["cuantos_suman_80%"], 0)
        c["n80_directores_pct"] = _pct(con.iloc[1]["%_que_suman_80%"], 1)
    pu = hoja(carpeta, "M4", "puente")
    if pu is not None:
        for fila_, k in ((pu.iloc[0], "ent"), (pu.iloc[1], "dir")):
            c[f"puente_{k}_n"] = num(fila_["top_10%_actores"], 0)
            c[f"puente_{k}_total"] = _pct(fila_["%_del_valor_total_en_top10"], 0)
            c[f"puente_{k}_pend"] = _pct(fila_["%_del_valor_pendiente_en_top10"], 0)
        c["puente_pendientes"] = num(pu.iloc[0]["proyectos_pendientes"] if "proyectos_pendientes" in pu else "", 0)
        poner("puente_valor_pend", lambda: num(float(pu.iloc[0]["valor_pendiente_smmlv"]), 0))
    # --- M5: dependencia
    es = hoja(carpeta, "M5", "estructura")
    if es is not None:
        v = dict(zip(es["medida"].astype(str), es["valor"].astype(str)))
        def eb(pref):
            return next((a_espanol(val) for k, val in v.items() if k.startswith(pref)), None)
        poner("red_directores", lambda: eb("Directores"))
        poner("red_entidades", lambda: eb("Entidades"))
        poner("red_aristas", lambda: eb("Relaciones director-entidad"))
        poner("red_densidad", lambda: eb("Densidad bipartita"))
        poner("red_ent_un_dir", lambda: eb("Entidades con un solo director"))
        poner("red_dir_una_ent", lambda: eb("Directores con una sola entidad"))
    fr = hoja(carpeta, "M5", "fragilidad")
    if fr is not None:
        f = fr[fr["%_directores_retirados"] == 10]
        if len(f):
            c["frag10_dir"] = _pct(f.iloc[0]["valor_conservado_%_dirigido"], 0)
            c["frag10_azar"] = _pct(f.iloc[0]["valor_conservado_%_azar"], 0)
            c["frag10_azar_ic"] = a_espanol(str(f.iloc[0]["valor_azar_IC95"]))
        f = fr[fr["%_directores_retirados"] == 1]
        if len(f):
            c["frag1_dir"] = _pct(f.iloc[0]["valor_conservado_%_dirigido"], 0)
    # --- M6
    _cifras_m6(c, carpeta, "")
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
            c[pre + "m6_caida_ic"] = (f"{num(abs((math.exp(f['ic95_sup']) - 1) * 100), 1)}~\\% a "
                                      f"{num(abs((math.exp(f['ic95_inf']) - 1) * 100), 1)}~\\%")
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
        if "%" in str(col.name):
            return 1
        m = x.abs().max()
        return 3 if m < 1 else (2 if m < 10 else (1 if m < 1000 else 0))
    decs = [decimales(df[c]) for c in df.columns]

    def celda(v, p, d):
        if p and isinstance(v, (int, float, np.floating)) and pd.notna(v):
            return r"$<$ 0,001" if v < 0.001 else num(float(v), 3)
        if d is not None and isinstance(v, (int, float, np.floating)) and pd.notna(v):
            return num(float(v), d)
        return _celda(v)
    n_col = len(df.columns)

    def una_fila(fila) -> str:
        if isinstance(fila[0], str) and fila[0].startswith("§ "):
            texto = tex(_presentar(fila[0][2:]))
            return (r"\addlinespace[2pt]\multicolumn{" + str(n_col) + r"}{@{}l}{\itshape "
                    + texto + r"} \\*\addlinespace[1pt]")
        return " & ".join(celda(v, p, d) for v, p, d in zip(fila, es_p, decs, strict=True)) + r" \\"
    filas = "\n".join(una_fila(fila) for fila in df.itertuples(index=False))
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


def exportar(carpeta: Path, destino: Path = DESTINO) -> Path:
    gen, figs = destino / "generado", destino / "figuras"
    for d in (gen, figs):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    c = cifras(carpeta)
    def valor(v: str) -> str:            # ya en LaTeX si trae \\ o $; si no, se escapa
        return v if ("\\" in v or "$" in v) else tex(v)
    lineas = [f"\\expandafter\\def\\csname cifra@{k}\\endcsname{{{valor(v)}}}" for k, v in c.items()]
    (gen / "cifras.tex").write_text("% Generado por python -m extension_unal.latex: no editar a mano\n"
                                    + "\n".join(lineas) + "\n", encoding="utf-8")
    fuente = f"elaboración propia con datos de Hermes y Quipu, corte {c['corte']}."
    for t in TABLAS:
        base = carpeta
        df = _df_tabla(t, base)
        if df is not None:
            (gen / f"tab_{t.clave}.tex").write_text(tabla_tex(df, t.titulo, t.nota, f"tab:{t.clave}", fuente), encoding="utf-8")
    (gen / "tab_diccionario.tex").write_text(tabla_tex(
        tabla_diccionario(), "Diccionario de las variables de análisis",
        "Columnas de origen en Hermes en mayúsculas. Meses de 30 días, como en la Matriz de Seguimiento.",
        "tab:diccionario", "elaboración propia."), encoding="utf-8")
    for f in FIGURAS:
        origen = carpeta / MODULOS[f.mod] / f.archivo
        if origen.exists():
            shutil.copy(origen, figs / f"{f.clave}.png")
            nota = f.nota.format(**c) if "{" in f.nota else f.nota
            (gen / f"fig_{f.clave}.tex").write_text(figura_tex(f"{f.clave}.png", f.titulo, nota, f"fig:{f.clave}", fuente, f.alto),
                                                    encoding="utf-8")
    return destino


def _carpeta_reciente(salidas: Path, patron: str) -> Path | None:
    c = sorted(p for p in salidas.glob(patron) if p.is_dir())
    return c[-1] if c else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exporta cifras, tablas y figuras a documento/ (LaTeX)")
    ap.add_argument("--resultados", help="carpeta de resultados (por defecto, la más reciente)")
    args = ap.parse_args(argv)
    salidas = RAIZ / "outputs"
    carpeta = Path(args.resultados) if args.resultados else _carpeta_reciente(salidas, "*_NACIONAL")
    if carpeta is None:
        raise SystemExit(f"No hay resultados en {salidas}. Ejecute antes: python -m extension_unal")
    print("Exportado a:", exportar(carpeta), "| resultados:", carpeta.name)


if __name__ == "__main__":
    main()
