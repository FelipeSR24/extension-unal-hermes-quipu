"""Semáforo institucional del PIMRE (Matriz de Seguimiento a Proyectos de Extensión).

Replica exactamente la regla de la matriz: los meses vencidos se cuentan como días / 30 desde
una fecha de referencia hasta la fecha de corte, y se clasifican así:
    0. NO VENCIDO                  meses <= 0
    1. ALERTA BAJA                 meses <= 6
    2. ALERTA MEDIA                meses <= 10
    3. ALERTA MEDIA ALTA           meses <= 15
    4. ALERTA ALTA                 meses <= 25
    5. ALERTA DE EXTEMPORANEIDAD   meses > 25
    6. N/A                         sin fecha
Dos escalas, como en la matriz:
- ALERTA FIN EJECUCIÓN: desde FECHA FIN EJECUCION (Hermes).
- ALERTA LIQUIDACIÓN QUIPU: desde FECHA LIQUIDACION QUIPU (Hermes), que es el plazo normativo
  para liquidar: fin + 60 días (proyectos sin contrato, abiertos al público) o fin + 6 meses
  (proyectos con entidad contratante).
Fundamento del plazo:
- Con entidad contratante: la Ley 1150 de 2007, art. 11, da 4 meses para la liquidación de mutuo
  acuerdo y 2 meses más para la unilateral (6 meses); la Circular conjunta 005 de 2026 de la
  Dirección Nacional de Extensión, Innovación y Propiedad Intelectual y la Gerencia Nacional
  Financiera y Administrativa (18 de febrero de 2026) reitera los 4 meses del mutuo acuerdo.
- Sin entidad contratante (iniciativas institucionales: educación continua abierta, servicios de
  laboratorio): la misma circular fija la duración en Quipu como el plazo de ejecución más 2 meses
  para la liquidación interna (60 días).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DIAS_MES = 30                      # como la matriz PIMRE
LIMITES_MESES = [0, 6, 10, 15, 25]
CATEGORIAS = ["0. NO VENCIDO", "1. ALERTA BAJA", "2. ALERTA MEDIA", "3. ALERTA MEDIA ALTA",
              "4. ALERTA ALTA", "5. ALERTA DE EXTEMPORANEIDAD"]
NA = "6. N/A"
CORTAS = ["Dentro del plazo", "Baja", "Media", "Media alta", "Alta", "Extemporaneidad"]
PLAZO_POR_DEFECTO = 180            # días, si el proyecto no trae FECHA LIQUIDACION QUIPU válida


def meses_vencidos(desde: pd.Series, corte) -> pd.Series:
    """(corte - fecha) en días / 30."""
    return (pd.Timestamp(corte) - desde).dt.days / DIAS_MES


def categoria(meses: pd.Series) -> pd.Series:
    """Categoría del semáforo para unos meses vencidos (NaN -> '6. N/A')."""
    m = pd.to_numeric(meses, errors="coerce")
    out = pd.Series(NA, index=m.index, dtype="object")
    ok = m.notna()
    idx = np.searchsorted(np.array(LIMITES_MESES, float), m[ok].to_numpy(), side="left")
    out[ok] = [CATEGORIAS[i] for i in idx]
    return out


def plazo_dias(df: pd.DataFrame) -> pd.Series:
    """Plazo normativo de cada proyecto en días: FECHA LIQUIDACION QUIPU - FECHA FIN EJECUCION.
    Si falta o no es razonable (fuera de 1 a 400 días), 180 días (6 meses)."""
    p = (df["fecha_liquidacion_quipu"] - df["fecha_fin_ejecucion"]).dt.days
    return p.where(p.between(1, 400), PLAZO_POR_DEFECTO).astype(float)


def limites_dias(plazo: np.ndarray) -> np.ndarray:
    """Para cada proyecto, los días desde el fin de ejecución en que termina cada categoría:
    plazo + 0, 6, 10, 15 y 25 meses (matriz n x 5)."""
    return np.asarray(plazo, float)[:, None] + np.array(LIMITES_MESES, float)[None, :] * DIAS_MES


def categoria_al_liquidar(dias_hasta_liquidar: pd.Series, plazo: pd.Series) -> pd.Series:
    """Categoría (escala de liquidación Quipu) en la que quedó un proyecto ya liquidado."""
    return categoria((dias_hasta_liquidar - plazo) / DIAS_MES)


def semaforo_actual(proyectos: pd.DataFrame, corte) -> pd.DataFrame:
    """Las dos alertas de la matriz para proyectos activos en Hermes (en formulación vigente o
    establecidos sin liquidar). Los demás quedan en '6. N/A'."""
    p = proyectos
    activo = p["etapa"].isin(["En formulación", "Establecido"]) & (p["subestado"] != "Liquidado")
    fin = categoria(meses_vencidos(p["fecha_fin_ejecucion"], corte).where(activo))
    liq = categoria(meses_vencidos(p["fecha_liquidacion_quipu"], corte).where(activo))
    return pd.DataFrame({"alerta_fin_ejecucion": fin, "alerta_liquidacion_quipu": liq}, index=p.index)


def distribucion_km(df: pd.DataFrame, grupo: str | None = None) -> pd.DataFrame:
    """Proporción de proyectos que terminan liquidándose en cada categoría del semáforo (escala de
    liquidación Quipu), estimada con Kaplan-Meier para usar también a los no liquidados
    (censurados). df necesita: dias (desde el fin), evento (1 = liquidado) y plazo_dias.
    Tiempo = días después del plazo (negativo si se liquidó antes); se desplaza para que sea >= 0."""
    from lifelines import KaplanMeierFitter
    filas = []
    grupos = [("Total", df)] if grupo is None else sorted(df.groupby(grupo), key=lambda x: -len(x[1]))
    for nombre, g in grupos:
        t = g["dias"] - g["plazo_dias"]
        corr = -t.min() if t.min() < 0 else 0
        km = KaplanMeierFitter().fit(t + corr, g["evento"])
        F = [1 - float(km.survival_function_at_times(m * DIAS_MES + corr).iloc[0]) for m in LIMITES_MESES]
        p = np.diff([0.0] + F + [1.0])
        fila = {"grupo": nombre, "proyectos": len(g)}
        fila.update({f"{c}_%": round(v * 100, 1) for c, v in zip(CORTAS, p)})
        filas.append(fila)
    return pd.DataFrame(filas)
