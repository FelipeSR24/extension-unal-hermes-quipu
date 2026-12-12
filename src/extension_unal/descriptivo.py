"""Análisis descriptivo de las variables de análisis y diccionario de variables derivadas.

Responde a la pauta 8 del Trabajo Final: diccionario de variables (explicación, unidad y categorías)
y análisis descriptivo completo de los datos. Se describe la población de análisis de M3, M4 y M5:
proyectos Hermes establecidos (ejecución, liquidación o liquidado) que terminaron ejecución entre
2018-01-01 y la fecha de corte.

Para cada variable numérica: tamaño, faltantes, media, desviación estándar, cuartiles, asimetría,
curtosis y atípicos por la regla de Tukey (fuera de Q1 - 1,5 RIC o Q3 + 1,5 RIC; Tukey, 1977).
Para cada categórica: frecuencias absolutas y relativas. El tiempo hasta liquidar se resume con
Kaplan-Meier porque una parte está censurada (los no liquidados): su media simple entre los
liquidados subestima el tiempo real.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Diccionario de variables de análisis: (variable, columnas de origen, cálculo, tipo y escala,
# unidad, categorías o rango, módulos que la usan)
DICCIONARIO = [
    ("dias", "FECHA FIN EJECUCION; FECHA FIN PROCESO LIQUIDACION (Hermes)",
     "Liquidados: fin proceso liquidación - fin ejecución. No liquidados: fecha de corte - fin ejecución (censurado).",
     "Cuantitativa continua (razón)", "días", ">= 0", "M3, M4, M5"),
    ("evento", "ESTADO HERMES; FECHA FIN PROCESO LIQUIDACION",
     "1 si el subestado es Liquidado y hay fecha de liquidación (o de resolución); 0 si no (censurado).",
     "Cualitativa dicotómica (nominal)", "-", "1 = liquidado; 0 = censurado", "M3, M4, M5"),
    ("plazo_dias", "FECHA LIQUIDACION QUIPU; FECHA FIN EJECUCION",
     "FECHA LIQUIDACION QUIPU - FECHA FIN EJECUCION; 180 si falta o está fuera de 1 a 400 días.",
     "Cuantitativa discreta (razón)", "días", "60 (sin entidad) o 180 a 184 (con entidad)", "M3, M4, M5"),
    ("plazo_g", "plazo_dias", "60 días si plazo_dias <= 90; 6 meses en otro caso.",
     "Cualitativa dicotómica (nominal)", "-", "60 días (sin entidad contratante); 6 meses (con entidad)", "M4"),
    ("liquidacion_plazo", "dias; evento; plazo_dias",
     "1 si se liquidó con dias <= plazo_dias. Solo proyectos cuyo plazo ya venció al corte.",
     "Cualitativa dicotómica (nominal)", "-", "1 = dentro del plazo; 0 = fuera", "M3, M4"),
    ("antes_alerta_alta", "dias; evento; plazo_dias",
     "1 si se liquidó con dias <= plazo_dias + 15 x 30. Solo proyectos que ya cumplieron esa fecha.",
     "Cualitativa dicotómica (nominal)", "-", "1 = antes de Alerta alta; 0 = después", "M4"),
    ("categoria semáforo", "dias; plazo_dias",
     "Meses vencidos = (dias - plazo_dias) / 30, clasificados como la Matriz PIMRE.",
     "Cualitativa ordinal", "meses de 30 días",
     "0 no vencido (<= 0); 1 baja (<= 6); 2 media (<= 10); 3 media alta (<= 15); 4 alta (<= 25); 5 extemporaneidad (> 25)",
     "M0, M3, M4, M5"),
    ("valor_smmlv", "VALOR PROYECTO; FECHA INICIO (Hermes)",
     "VALOR PROYECTO / salario mínimo del año de FECHA INICIO; vacío si el valor es 0 o 1 peso.",
     "Cuantitativa continua (razón)", "SMMLV", "> 0", "M1, M2, M5"),
    ("valor_g", "valor_smmlv (M5) o VALOR PROYECTO (M3, M4)", "Cuartiles del valor (M5: cuartiles del entrenamiento).",
     "Cualitativa ordinal", "-", "Q1 (menor valor); Q2; Q3; Q4 (mayor valor); Sin dato", "M3, M4, M5"),
    ("duracion_meses", "FECHA INICIO; FECHA FIN EJECUCION", "(FECHA FIN EJECUCION - FECHA INICIO) / 30.",
     "Cuantitativa continua (razón)", "meses de 30 días", ">= 0", "descriptivo"),
    ("duracion_g", "duracion_meses", "Cortes en 3, 6 y 12 meses.", "Cualitativa ordinal", "-",
     "Hasta 3 meses; 3 a 6 meses; 6 a 12 meses; Más de 12 meses; Sin dato", "M3, M4, M5"),
    ("modalidad_g", "MODALIDAD", "Educación Continua y Permanente; Servicios Académicos; resto agrupado.",
     "Cualitativa nominal", "-", "Educación continua; Servicios académicos; Otras modalidades", "M3, M4, M5"),
    ("servicio", "SUBMODALIDAD; MODALIDAD", "Palabras clave de la submodalidad (GRUPOS_SERVICIO en m1_capacidades.py).",
     "Cualitativa nominal", "-",
     "Consultorías y asesorías; Interventorías; Laboratorio y otros servicios; Diplomados; Cursos; Eventos académicos; "
     "Extensión solidaria; Otros", "M1, M2, M5"),
    ("tipo_entidad", "ORDEN ENTIDAD; TIPOLOGIA ECP", "Primer orden no vacío; 'Abierto al público' si no hay entidad y es abierto.",
     "Cualitativa nominal", "-", "Nacional; Departamental; Municipal; Privada; ...; Abierto al público; Sin dato", "M1, M5"),
    ("acuerdo_g", "TIPO ACUERDO VOLUNTADES", "Seis tipos más frecuentes; el resto en 'Otro'.", "Cualitativa nominal", "-",
     "Contrato, convenio interadministrativo, orden de servicio, ...; Otro; Sin dato", "M5"),
    ("fuente_g", "FUENTE FINANCIACION", "Externa, Inscripciones y venta de servicios, Mixta (varias), Interna.",
     "Cualitativa nominal", "-", "Externa; Inscripciones y venta de servicios; Mixta; Interna; Sin dato", "M5"),
    ("origen_g", "ORIGEN DE LA PROPUESTA", "Cinco orígenes más frecuentes; el resto en 'Otro'.", "Cualitativa nominal", "-",
     "Invitación directa; Iniciativa de la UAB o Facultad; ...", "M3, M5"),
    ("sin_entidad", "ENTIDAD CONTRATANTE", "1 si no hay documento de entidad reconocible.",
     "Cualitativa dicotómica", "-", "1 = sin entidad; 0 = con entidad", "M5"),
    ("unidad", "SEDE (nacional) o FACULTAD (una sede)", "Grupos con menos de 100 (o 30) proyectos se agrupan en 'Otras'.",
     "Cualitativa nominal", "-", "Sedes o facultades", "M3, M5"),
    ("anio_fin / anio_g", "FECHA FIN EJECUCION", "Año de fin (centrado en 2022 en M3; categoría en M4).",
     "Cuantitativa discreta / cualitativa ordinal", "año", "2018 a 2026", "M3, M4"),
    ("dir_hist_tasa", "historial del director en Hermes",
     "(proyectos previos a tiempo + 2 p0) / (proyectos previos con resultado conocido + 2): tasa suavizada.",
     "Cuantitativa continua", "proporción", "0 a 1", "M5 (candidata)"),
    ("director", "DOCUMENTO DIRECTOR", "Código D0001... (D0001 = el de más proyectos); llave confidencial aparte.",
     "Cualitativa nominal (identificador)", "-", "D0001 a Dnnnn", "M1, M2, M4"),
    ("entidad", "ENTIDAD CONTRATANTE (+ RUP, correcciones)", "Nombre por NIT sin dígito de verificación (lectura.nombres_entidad).",
     "Cualitativa nominal (identificador)", "-", "Nombre de la entidad (NIT)", "M1, M2, M4"),
    ("segmento UNSPSC", "SEGMENTO (RUP)", "Segmento con más clases UNSPSC en el contrato; ocho más frecuentes, resto agrupado.",
     "Cualitativa nominal", "-", "Segmentos del catálogo UNSPSC", "M1"),
    ("valor ejecutado mensual", "VALOR PROYECTO; FECHA INICIO; FECHA FIN EJECUCION (Hermes); IPC del DANE",
     "Valor del proyecto / días de ejecución x días del proyecto en el mes, sumado sobre los proyectos activos; "
     "multiplicado por IPC(último mes) / IPC(mes).",
     "Cuantitativa continua (razón)", "millones de pesos constantes del último mes", ">= 0", "M6"),
    ("ipc", "IPC total nacional, DANE (Índices - Serie de empalme, base dic. 2018 = 100)",
     "Leído del archivo anex-IPC-Indices-<mes><año>.xlsx.", "Cuantitativa continua (índice)", "índice", "> 0", "M6"),
]


def tabla_diccionario() -> pd.DataFrame:
    return pd.DataFrame(DICCIONARIO, columns=["variable", "columnas_de_origen", "calculo", "tipo_y_escala",
                                              "unidad", "categorias_o_rango", "usada_en"])


def resumen_numerico(x: pd.Series, nombre: str, unidad: str) -> dict:
    """Medidas de tendencia central, dispersión, forma y atípicos (regla de Tukey) de una variable."""
    v = pd.to_numeric(x, errors="coerce")
    ok = v.dropna()
    q1, q2, q3 = ok.quantile([0.25, 0.5, 0.75])
    ric = q3 - q1
    atip = ((ok < q1 - 1.5 * ric) | (ok > q3 + 1.5 * ric)).sum()
    return {"variable": nombre, "unidad": unidad, "n": int(ok.size), "faltantes": int(v.isna().sum()),
            "%_faltantes": round(v.isna().mean() * 100, 1), "media": ok.mean(), "desv_estandar": ok.std(),
            "minimo": ok.min(), "Q1": q1, "mediana": q2, "Q3": q3, "maximo": ok.max(),
            "coef_variacion_%": ok.std() / ok.mean() * 100 if ok.mean() else np.nan,
            "asimetria": stats.skew(ok), "curtosis_exceso": stats.kurtosis(ok),
            "atipicos_tukey": int(atip), "%_atipicos": round(atip / max(ok.size, 1) * 100, 1)}


def describir(b: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """b: población de análisis con las variables derivadas (m5_alerta.paso_datos)."""
    from lifelines import KaplanMeierFitter
    b = b.copy()
    from .m1_capacidades import SMMLV
    b["valor_smmlv"] = b["valor_proyecto"].where(b["valor_proyecto"] > 1) / b["fecha_inicio"].dt.year.map(SMMLV)
    b["duracion_meses"] = (b["fecha_fin_ejecucion"] - b["fecha_inicio"]).dt.days / 30
    b["duracion_meses"] = b["duracion_meses"].where(b["duracion_meses"] >= 0)   # fin antes del inicio: error
    b["log10_valor_smmlv"] = np.log10(b["valor_smmlv"])
    liq = b[b["evento"] == 1]
    num = pd.DataFrame([
        resumen_numerico(b["valor_smmlv"], "Valor del proyecto", "SMMLV"),
        resumen_numerico(b["log10_valor_smmlv"], "log10 del valor", "log10(SMMLV)"),
        resumen_numerico(b["duracion_meses"], "Duración de la ejecución", "meses"),
        resumen_numerico(b["plazo_dias"], "Plazo normativo", "días"),
        resumen_numerico(liq["dias"], "Días hasta liquidar (solo liquidados; sesgado a la baja)", "días"),
    ])
    km = KaplanMeierFitter().fit(b["dias"], b["evento"])
    q = {p: km.percentile(p) for p in (0.75, 0.5, 0.25)}   # percentile(p) = tiempo en que S(t) = p
    km_fila = {"variable": "Días hasta liquidar (Kaplan-Meier, con censurados)", "unidad": "días",
               "n": len(b), "faltantes": 0, "%_faltantes": 0.0, "Q1": q[0.75], "mediana": q[0.5], "Q3": q[0.25]}
    num = pd.concat([num, pd.DataFrame([km_fila])], ignore_index=True)
    num = num.round({c: 2 for c in num.columns if num[c].dtype.kind == "f"})

    cats = {"Sede": "sede", "Modalidad": "modalidad_g", "Tipo de servicio": "servicio", "Tipo de entidad": "tipo_entidad",
            "Tipo de acuerdo": "acuerdo_g", "Fuente de financiación": "fuente_g", "Origen de la propuesta": "origen_g",
            "Valor (cuartiles)": "valor_g", "Duración": "duracion_g", "Plazo normativo": "plazo_g",
            "Año de fin de la ejecución": "anio_g", "Liquidado al corte": "evento_txt"}
    b["plazo_g"] = np.where(b["plazo_dias"] <= 90, "60 días (sin entidad)", "6 meses (con entidad)")
    b["anio_g"] = b["fecha_fin_ejecucion"].dt.year.astype(int).astype(str)
    b["evento_txt"] = np.where(b["evento"] == 1, "Sí", "No (censurado)")
    filas = []
    for nombre, col in cats.items():
        f = b[col].fillna("Sin dato").value_counts()
        for cat, n in f.items():
            filas.append({"variable": nombre, "categoria": cat, "proyectos": int(n), "%": round(n / len(b) * 100, 1)})
    cat = pd.DataFrame(filas)

    # Faltantes en las columnas originales que alimentan los análisis
    origen = {"FECHA INICIO": "fecha_inicio", "FECHA FIN EJECUCION": "fecha_fin_ejecucion",
              "FECHA LIQUIDACION QUIPU": "fecha_liquidacion_quipu", "FECHA FIN PROCESO LIQUIDACION (liquidados)": None,
              "VALOR PROYECTO (0 o 1 peso = faltante)": None, "MODALIDAD": "modalidad", "SUBMODALIDAD": "submodalidad",
              "ENTIDAD CONTRATANTE (documento)": "entidad_documento", "ORDEN ENTIDAD": "orden_entidad",
              "TIPO ACUERDO VOLUNTADES": "tipo_acuerdo", "FUENTE FINANCIACION": "fuente_financiacion",
              "ORIGEN DE LA PROPUESTA": "origen_propuesta", "DOCUMENTO DIRECTOR": "documento_director",
              "FACULTAD (vacía, completada con la UAB)": "facultad_vacia"}
    falt = []
    for nombre, col in origen.items():
        base = len(b)
        if nombre.startswith("FECHA FIN PROCESO"):          # solo tiene sentido en los liquidados
            liquidado = b["subestado"] == "Liquidado"
            m, base = int((liquidado & b["fecha_liquidacion"].isna()).sum()), int(liquidado.sum())
        elif nombre.startswith("VALOR"):                    # 0 o 1 peso son marcadores, no valores
            m = int((~(b["valor_proyecto"] > 1).fillna(False)).sum())
        elif col == "facultad_vacia":
            m = int(b[col].fillna(False).astype(bool).sum())
        else:
            m = int(b[col].isna().sum())
        falt.append({"columna_original": nombre, "registros": base, "faltantes": m,
                     "%_faltantes": round(m / max(base, 1) * 100, 1)})
    faltantes = pd.DataFrame(falt)

    # Relación entre las variables cuantitativas (Spearman: no exige normalidad y es robusta a atípicos)
    rel = []
    for a, c in (("valor_smmlv", "duracion_meses"), ("valor_smmlv", "dias"), ("duracion_meses", "dias")):
        sub = liq[[a, c]].dropna() if "dias" in (a, c) else b[[a, c]].dropna()
        r, p = stats.spearmanr(sub[a], sub[c])
        rel.append({"variables": f"{a} vs {c}" + (" (solo liquidados)" if "dias" in (a, c) else ""),
                    "n": len(sub), "rho_spearman": round(r, 3), "p_valor": p})
    return {"numericas": num, "categoricas": cat, "faltantes": faltantes, "correlaciones": pd.DataFrame(rel), "_b": b}


def figuras(desc: dict, carpeta: Path) -> list[Path]:
    """Histograma del valor (escala log), histograma de la duración y curva de Kaplan-Meier del tiempo
    hasta liquidar frente al histograma de los liquidados (muestra el sesgo de ignorar la censura)."""
    from lifelines import KaplanMeierFitter
    b = desc["_b"]
    plt.rcParams.update({"figure.dpi": 120, "font.size": 9})
    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    v = b["log10_valor_smmlv"].dropna()
    axs[0].hist(v, bins=40, color="#1f4e79", alpha=0.85)
    axs[0].set_xlabel("Valor del proyecto (log10 de SMMLV; 1 = 10 SMMLV, 2 = 100)")
    axs[0].set_ylabel("Proyectos")
    axs[0].set_title(f"Valor: muy asimétrico (asimetría en SMMLV = {stats.skew(10 ** v):.1f})", fontsize=9)
    dmes = b["duracion_meses"].dropna()
    axs[1].hist(dmes.clip(upper=36), bins=36, color="#c55a11", alpha=0.85)
    axs[1].set_xlabel("Duración de la ejecución (meses; > 36 se acumulan al final)")
    axs[1].set_title(f"Duración: mediana {dmes.median():.1f} meses", fontsize=9)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    rutas.append(carpeta / "1_valor_y_duracion.png"); fig.savefig(rutas[-1]); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    liq = b.loc[b["evento"] == 1, "dias"] / 30
    ax.hist(liq.clip(upper=60), bins=60, density=True, color="#9e9e9e", alpha=0.7,
            label=f"Liquidados ({len(liq)}): mediana {liq.median():.1f} meses")
    ax2 = ax.twinx()
    km = KaplanMeierFitter().fit(b["dias"] / 30, b["evento"])
    ax2.step(km.survival_function_.index, 1 - km.survival_function_.iloc[:, 0], where="post", color="#1f4e79",
             label=f"Kaplan-Meier con censurados: mediana {km.median_survival_time_:.1f} meses")
    ax2.set_ylim(0, 1); ax2.set_ylabel("Proporción liquidada (Kaplan-Meier)")
    ax.set_xlim(0, 60); ax.set_xlabel("Meses desde el fin de la ejecución"); ax.set_ylabel("Densidad (liquidados)")
    ax.set_title("Tiempo hasta liquidar: ignorar a los no liquidados lo subestima", fontsize=9)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    rutas.append(carpeta / "2_tiempo_hasta_liquidar.png"); fig.savefig(rutas[-1]); plt.close(fig)
    return rutas


def lectura(desc: dict) -> str:
    n = desc["numericas"].set_index("variable")
    b = desc["_b"]
    v, dur, liq, km = (n.loc["Valor del proyecto"], n.loc["Duración de la ejecución"],
                       n.loc["Días hasta liquidar (solo liquidados; sesgado a la baja)"],
                       n.loc["Días hasta liquidar (Kaplan-Meier, con censurados)"])
    c = desc["categoricas"]
    mod = "; ".join(f"{r.categoria} {r._4:.0f} %" for r in c[c["variable"] == "Modalidad"].itertuples())
    pl = "; ".join(f"{r.categoria} {r._4:.0f} %" for r in c[c["variable"] == "Plazo normativo"].itertuples())
    f = desc["faltantes"].sort_values("%_faltantes", ascending=False).head(4)
    r = desc["correlaciones"]
    return f"""
7. ANÁLISIS DESCRIPTIVO DE LA POBLACIÓN DE ANÁLISIS (hojas diccionario_variables y descriptivo; figuras 1 y 2)
- Población: {len(b)} proyectos establecidos que terminaron ejecución desde 2018 (la misma de M3, M4 y M5).
  La hoja diccionario_variables explica cada variable de análisis: columnas de origen, cálculo,
  tipo y escala de medición, unidad y categorías.
- Valor: mediana {v['mediana']:.0f} SMMLV (RIC {v['Q1']:.0f} a {v['Q3']:.0f}); media {v['media']:.0f}, muy por encima de la mediana
  (asimetría {v['asimetria']:.1f}): pocos proyectos muy grandes. {v['%_atipicos']:.0f} % son atípicos por la regla de Tukey; no son
  errores, sino la cola natural de una variable monetaria. Por eso se usa la mediana, la escala
  logarítmica o los cuartiles (valor_g), y no la media. Faltante (0 o 1 peso): {v['%_faltantes']:.0f} %.
- Duración: mediana {dur['mediana']:.1f} meses (RIC {dur['Q1']:.1f} a {dur['Q3']:.1f}); asimetría {dur['asimetria']:.1f}.
- Modalidad: {mod}. Plazo normativo: {pl}.
- Tiempo hasta liquidar: entre los liquidados la mediana es {liq['mediana']:.0f} días; con Kaplan-Meier, que usa
  también a los {int((b['evento'] == 0).sum())} no liquidados, es {km['mediana']:.0f} días. La diferencia muestra por qué se usa
  análisis de supervivencia (figura 2).
- Correlación de Spearman (no exige normalidad): """ + "; ".join(
        f"{x.variables}: rho = {x.rho_spearman:.2f}" for x in r.itertuples()) + f""".
- Columnas con más faltantes: """ + "; ".join(f"{x.columna_original} {x._4:.0f} %" for x in f.itertuples()) + """.
  Las categóricas con faltantes se conservan como categoría "Sin dato" para no perder proyectos;
  esa categoría no se interpreta.
"""
