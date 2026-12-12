"""Documento final del Trabajo Final en Word, armado con los resultados del análisis.

Uso (desde la carpeta del proyecto, después de python -m extension_unal):
    python -m extension_unal.documento                     # usa la carpeta de resultados más reciente
    python -m extension_unal.documento --resultados outputs/20261104_NACIONAL

Para qué: que el texto, las tablas, las figuras y las cifras salgan juntos y siempre coincidan
con el último análisis. Las 12 pautas del Trabajo Final (2026-09-24_Pautas_Trabajo_Final_V1) son
las secciones del documento:
  - Las secciones que redacta el autor (título, resumen, introducción, justificación, objetivos,
    metodología, referente teórico, conclusiones, trabajos futuros y bibliografía) se leen de
    documento/textos/*.txt. Las cifras se escriben como {{clave}} y se reemplazan por el valor del
    último análisis (función cifras), así el texto no queda desactualizado.
  - La aplicación (pauta 8) se arma sola: descripción de los datos, diccionario de variables,
    análisis descriptivo y los resultados de cada módulo (lectura, tablas editadas y figuras).
  - Las tablas se elaboran a partir de los Excel (no se pegan salidas del programa, pauta 8) y las
    figuras y tablas se numeran en orden, con título y nota (fuente y lectura), al estilo APA 7.

Formato de documento/textos/*.txt:
  - Línea en blanco: separa párrafos.
  - "## Título": subtítulo dentro de la sección.  "- texto": viñeta.
  - "%% texto": nota para el autor; no sale en el documento.
  - {{clave}}: cifra del análisis (la lista de claves está en la función cifras).

Requiere python-docx (pip install python-docx).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
TEXTOS = RAIZ / "documento" / "textos"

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
           ("M1_capacidades.xlsx", "concentracion", "Concentración del valor (Gini y HHI)",
            "Gini con IC 95 % por bootstrap; HHI con los umbrales de las Merger Guidelines de 2023.", 6, None)],
    "M2": [("M2_redes.xlsx", "estructura", "Estructura de la red director-entidad", "", 25, None),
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

SECCIONES_AUTOR = [  # (pauta, título, archivo)
    (2, "Resumen", "02_resumen.txt"),
    (3, "Introducción", "03_introduccion.txt"),
    (4, "Justificación", "04_justificacion.txt"),
    (5, "Objetivos", "05_objetivos.txt"),
    (6, "Metodología", "06_metodologia.txt"),
    (7, "Referente teórico", "07_referente_teorico.txt"),
]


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
        if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", t):                  # 14,466 o 1,886,379.5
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


# ----------------------------------------------------------------------------
# Construcción del documento
# ----------------------------------------------------------------------------

class Documento:
    """Envoltorio de python-docx que numera figuras y tablas."""

    def __init__(self):
        from docx import Document
        from docx.shared import Cm, Pt
        self.doc = Document()
        self.Pt, self.Cm = Pt, Cm
        estilo = self.doc.styles["Normal"]
        estilo.font.name = "Calibri"
        estilo.font.size = Pt(11)
        for s in self.doc.sections:
            s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Cm(2.5)
        self.n_fig = 0
        self.n_tab = 0
        self.figuras_por_modulo: dict[str, dict[int, int]] = {}

    def titulo(self, texto, nivel=1):
        self.doc.add_heading(texto, level=nivel)

    def parrafo(self, texto, negrita=False, cursiva=False, tamano=None, alinear=None):
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        p = self.doc.add_paragraph()
        r = p.add_run(texto)
        r.bold, r.italic = negrita, cursiva
        if tamano:
            r.font.size = self.Pt(tamano)
        if alinear == "centro":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif alinear == "justificado":
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return p

    def vineta(self, texto):
        self.doc.add_paragraph(texto, style="List Bullet")

    def tabla_contenido(self):
        """Campo de tabla de contenido: Word lo llena al abrir (o con clic derecho > Actualizar campo)."""
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        p = self.doc.add_paragraph()
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), 'TOC \\o "1-3" \\h \\z \\u')
        r = OxmlElement("w:r")
        t = OxmlElement("w:t")
        t.text = "Clic derecho > Actualizar campo para ver la tabla de contenido."
        r.append(t)
        fld.append(r)
        p._p.append(fld)

    def salto(self):
        from docx.enum.text import WD_BREAK
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def _rotulo(self, texto, titulo):
        """Número y título juntos y pegados a lo que sigue (no quedan solos al final de una página)."""
        for p in (self.parrafo(texto, negrita=True), self.parrafo(titulo, cursiva=True)):
            p.paragraph_format.keep_with_next = True

    def figura(self, ruta: Path, titulo: str, nota: str, fuente: str):
        self.n_fig += 1
        self._rotulo(f"Figura {self.n_fig}", titulo)
        self.doc.add_picture(str(ruta), width=self.Cm(16))
        self.parrafo(f"Nota. {nota} {fuente}".strip(), tamano=9)
        return self.n_fig

    def tabla(self, df: pd.DataFrame, titulo: str, nota: str, fuente: str):
        self.n_tab += 1
        self._rotulo(f"Tabla {self.n_tab}", titulo)
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Table Grid"
        for j, col in enumerate(df.columns):
            celda = t.rows[0].cells[j]
            celda.text = ""
            r = celda.paragraphs[0].add_run(str(col).replace("_", " "))
            r.bold = True
            r.font.size = self.Pt(8)
        for fila in df.itertuples(index=False):
            celdas = t.add_row().cells
            for j, v in enumerate(fila):
                celdas[j].text = ""
                r = celdas[j].paragraphs[0].add_run(num(v) if not isinstance(v, str) else a_espanol(v))
                r.font.size = self.Pt(8)
        self.parrafo(f"Nota. {nota} {fuente}".strip(), tamano=9)
        return self.n_tab

    def texto_autor(self, archivo: Path, valores: dict[str, str]):
        """Inserta un texto del autor (formato en el docstring del módulo)."""
        if not archivo.exists():
            self.parrafo(f"[Pendiente: escribir {archivo.name}]", cursiva=True)
            return
        bloque: list[str] = []

        def volcar():
            if bloque:
                self.parrafo(" ".join(bloque), alinear="justificado")
                bloque.clear()
        for linea in archivo.read_text(encoding="utf-8").splitlines():
            linea = re.sub(r"\{\{(\w+)\}\}", lambda m: valores.get(m.group(1), f"[[{m.group(1)}]]"), linea.rstrip())
            if linea.startswith("%%"):
                continue
            if not linea.strip():
                volcar()
            elif linea.startswith("## "):
                volcar()
                self.titulo(linea[3:], 2)
            elif linea.startswith("- "):
                volcar()
                self.vineta(linea[2:])
            else:
                bloque.append(linea.strip())
        volcar()

    def lectura(self, texto: str, mapa_figuras: dict[int, int]):
        """Inserta la lectura de un módulo: sus secciones como subtítulos, sus viñetas como viñetas,
        las cifras en formato colombiano y las figuras con la numeración del documento."""
        def renumerar(m):
            nums = [int(n) for n in re.findall(r"\d+", m.group(2))]
            nuevos = [str(mapa_figuras.get(n, n)) for n in nums]
            if len(nuevos) == 1:
                return f"{m.group(1)} {nuevos[0]}"
            return f"{m.group(1)} {', '.join(nuevos[:-1])} y {nuevos[-1]}"
        lineas = texto.splitlines()[3:]          # sin el encabezado (título, alcance y línea en blanco)
        bloque: list[str] = []
        tipo = ["parrafo"]                        # el bloque en curso es un párrafo o una viñeta

        def volcar():
            if bloque:
                (self.vineta if tipo[0] == "vineta" else
                 lambda t: self.parrafo(t, alinear="justificado"))(" ".join(bloque))
                bloque.clear()
        for linea in lineas:
            linea = a_espanol(re.sub(r"\b(figuras?) (\d+(?:, \d+)*(?: y \d+)?)", renumerar, linea.rstrip()))
            if not linea.strip():
                volcar()
            elif re.match(r"^\d+[a-z]?\. [A-ZÁÉÍÓÚÑ¿]", linea):
                volcar()
                self.titulo(linea, 3)
            elif linea.lstrip().startswith("- "):
                volcar()
                tipo[0] = "vineta"
                bloque.append(linea.strip()[2:])
            elif linea.startswith(" ") and bloque:          # continuación de la línea anterior
                bloque.append(linea.strip())
            else:
                if tipo[0] == "vineta":
                    volcar()
                tipo[0] = "parrafo"
                bloque.append(linea.strip())
        volcar()

    def guardar(self, ruta: Path):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(ruta))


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
    if columnas:
        df = df[[c for c in columnas if c in df.columns]]
    df = df.dropna(how="all").head(filas)
    return df.dropna(axis=1, how="all")


def generar(carpeta: Path, salida: Path, textos: Path = TEXTOS) -> Path:
    v = cifras(carpeta)
    fuente = f"Elaboración propia con datos de Hermes y Quipu, corte {v['corte']}."
    D = Documento()

    # 1. Título (portada)
    portada = textos / "01_portada.txt"
    lineas = [l.strip() for l in portada.read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.startswith("%%")] if portada.exists() else ["[Título]"]
    D.parrafo(lineas[0], negrita=True, tamano=16, alinear="centro")
    for l in lineas[1:]:
        D.parrafo(re.sub(r"\{\{(\w+)\}\}", lambda m: v.get(m.group(1), m.group(0)), l), alinear="centro")
    D.salto()
    D.titulo("Contenido", 1)
    D.tabla_contenido()
    D.salto()

    # 2-7. Secciones del autor
    for _, nombre, archivo in SECCIONES_AUTOR:
        D.titulo(nombre, 1)
        D.texto_autor(textos / archivo, v)

    # 8. Aplicación
    D.titulo("Aplicación", 1)
    D.titulo("Descripción de los datos y su fuente", 2)
    D.texto_autor(textos / "08_datos.txt", v)
    ind = _tabla_df(carpeta, "M0_calidad", "M0_calidad.xlsx", "indicadores_clave", 20, None)
    if ind is not None:
        D.tabla(ind, "Proyectos por sistema de información y etapa", "", fuente)
    D.titulo("Diccionario de variables", 2)
    D.parrafo("Variables de análisis construidas a partir de las columnas de Hermes, Quipu y RUP. El diccionario "
              "de las columnas originales de cada archivo está en el anexo (docs/DICCIONARIO_Y_DIAGNOSTICO_DATOS_"
              "HERMES_QUIPU.txt).", alinear="justificado")
    dic = _tabla_df(carpeta, "M0_calidad", "M0_calidad.xlsx", "diccionario_variables", 60,
                    ["variable", "calculo", "tipo_y_escala", "unidad", "categorias_o_rango", "usada_en"])
    if dic is not None:
        D.tabla(dic, "Diccionario de variables de análisis", "Tipo y escala de medición, unidad y categorías.", fuente)
    D.titulo("Análisis descriptivo", 2)
    desc = _tabla_df(carpeta, "M0_calidad", "M0_calidad.xlsx", "descriptivo", 12,
                     ["variable", "unidad", "n", "%_faltantes", "media", "desv_estandar", "Q1", "mediana", "Q3",
                      "asimetria", "%_atipicos"])
    if desc is not None:
        D.tabla(desc, "Estadísticas descriptivas de las variables cuantitativas",
                "Atípicos por la regla de Tukey (1977).", fuente)
    for clave in ("M0_calidad/1_valor_y_duracion.png", "M0_calidad/2_tiempo_hasta_liquidar.png"):
        if (carpeta / clave).exists():
            D.figura(carpeta / clave, *FIGURAS[clave], fuente)

    for modulo, codigo, nombre in MODULOS:
        dir_mod = carpeta / modulo
        if not dir_mod.exists():
            continue
        D.titulo(f"{codigo}. {nombre}", 2)
        # figuras del módulo: se numeran antes de la lectura para poder citarlas
        figs = sorted(dir_mod.glob("*.png"), key=lambda p: int(p.name.split("_")[0]))
        if codigo == "M0":
            figs = []                            # ya se presentaron en el análisis descriptivo
        orden_m6 = [1, 7, 8, 2, 3, 4, 9, 5, 6]  # orden lógico de Box-Jenkins
        if codigo == "M6":
            figs = sorted(figs, key=lambda p: orden_m6.index(int(p.name.split("_")[0])))
        mapa = {int(f.name.split("_")[0]): D.n_fig + i + 1 for i, f in enumerate(figs)}
        if codigo == "M0":
            mapa = {1: 1, 2: 2}
        lect = next(dir_mod.glob("*lectura*.txt"), None)
        D.titulo("Resultados e interpretación", 3)
        if lect:
            D.lectura(lect.read_text(encoding="utf-8"), mapa)
        D.titulo("Tablas y figuras", 3)
        for archivo, hoja, titulo, nota, filas, cols in TABLAS.get(codigo, []):
            df = _tabla_df(carpeta, modulo, archivo, hoja, filas, cols)
            if df is not None and len(df):
                D.tabla(df, titulo, nota, fuente)
        for f in figs:
            clave = f"{modulo}/{f.name}"
            titulo, nota = FIGURAS.get(clave, (f.stem.split("_", 1)[1].replace("_", " ").capitalize(), ""))
            D.figura(f, titulo, nota, fuente)

    # 9. Conclusiones, 10. Anexo, 11. Trabajos futuros, 12. Bibliografía
    D.titulo("Conclusiones", 1)
    D.texto_autor(textos / "09_conclusiones.txt", v)
    D.titulo("Anexo: código", 1)
    D.texto_autor(textos / "10_anexo_codigo.txt", v)
    D.titulo("Trabajos futuros", 1)
    D.texto_autor(textos / "11_trabajos_futuros.txt", v)
    D.titulo("Bibliografía", 1)
    D.texto_autor(textos / "12_bibliografia.txt", v)
    D.guardar(salida)
    return salida


def main(argv=None):
    ap = argparse.ArgumentParser(description="Genera el documento del Trabajo Final en Word")
    ap.add_argument("--resultados", default=None, help="carpeta de resultados (por defecto, la más reciente)")
    ap.add_argument("--salida", default=None, help="ruta del .docx")
    args = ap.parse_args(argv)
    carpeta = Path(args.resultados) if args.resultados else _carpeta_reciente(RAIZ / "outputs")
    salida = Path(args.salida) if args.salida else carpeta / "Trabajo_Final.docx"
    print("Documento:", generar(carpeta, salida))


if __name__ == "__main__":
    main()
