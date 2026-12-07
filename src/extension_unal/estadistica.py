"""Herramientas estadísticas compartidas por los módulos."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def wilson(exitos, n, confianza: float = 0.95) -> tuple[float, float, float]:
    """Proporción e intervalo de Wilson. Mejor que el de Wald con n pequeño o p cerca de 0 o 1."""
    if n is None or n == 0 or pd.isna(n):
        return (np.nan, np.nan, np.nan)
    z = stats.norm.ppf(1 - (1 - confianza) / 2)
    p = exitos / n
    den = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / den
    mitad = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (p, max(0.0, centro - mitad), min(1.0, centro + mitad))


def tabla_proporciones(df: pd.DataFrame, grupo: str | list[str], indicador: str,
                       confianza: float = 0.95, total: bool = True) -> pd.DataFrame:
    """Para cada grupo: n, casos, proporción e IC de Wilson de una columna booleana."""
    g = df.groupby(grupo, dropna=False)[indicador].agg(n="size", casos="sum").reset_index()
    if total:
        fila = {c: "TOTAL" for c in ([grupo] if isinstance(grupo, str) else grupo)}
        fila.update(n=len(df), casos=int(df[indicador].sum()))
        g = pd.concat([g, pd.DataFrame([fila])], ignore_index=True)
    res = g.apply(lambda r: wilson(r["casos"], r["n"], confianza), axis=1, result_type="expand")
    g["proporcion"], g["ic_inf"], g["ic_sup"] = res[0], res[1], res[2]
    return g


def kappa_cohen(a: pd.Series, b: pd.Series, confianza: float = 0.95) -> dict:
    """Kappa de Cohen entre dos clasificaciones de los mismos casos, con IC asintótico."""
    t = pd.crosstab(a, b)
    cats = sorted(set(t.index) | set(t.columns))
    t = t.reindex(index=cats, columns=cats, fill_value=0)
    n = t.values.sum()
    if n == 0:
        return {"n": 0, "acuerdo": np.nan, "kappa": np.nan, "ic_inf": np.nan, "ic_sup": np.nan}
    po = np.trace(t.values) / n
    pe = (t.sum(axis=1).values * t.sum(axis=0).values).sum() / n**2
    kappa = (po - pe) / (1 - pe) if pe < 1 else np.nan
    se = math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2)) if pe < 1 else np.nan
    z = stats.norm.ppf(1 - (1 - confianza) / 2)
    return {"n": int(n), "acuerdo": po, "acuerdo_esperado": pe, "kappa": kappa,
            "ic_inf": max(-1.0, kappa - z * se), "ic_sup": min(1.0, kappa + z * se)}


def chi_cuadrado(df: pd.DataFrame, fila: str, columna: str) -> dict:
    """Prueba de independencia chi-cuadrado y V de Cramér."""
    t = pd.crosstab(df[fila], df[columna])
    t = t.loc[t.sum(axis=1) > 0, t.sum(axis=0) > 0]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return {"chi2": np.nan, "gl": np.nan, "p_valor": np.nan, "v_cramer": np.nan,
                "pct_celdas_esperado_menor_5": np.nan}
    chi2, p, gl, esperado = stats.chi2_contingency(t)
    n = t.values.sum()
    v = math.sqrt(chi2 / (n * (min(t.shape) - 1)))
    return {"chi2": chi2, "gl": int(gl), "p_valor": p, "v_cramer": v,
            "pct_celdas_esperado_menor_5": float((esperado < 5).mean() * 100)}


def asignacion_neyman(estratos: pd.DataFrame, margen: float, confianza: float,
                      p_minima: float = 0.05) -> pd.DataFrame:
    """Tamaño de muestra estratificada para estimar una proporción, con asignación de Neyman.

    estratos: columnas 'estrato', 'N' (tamaño) y 'p' (proporción esperada en el estrato).
    n = (sum N_h S_h)^2 / (N^2 e^2 / z^2 + sum N_h S_h^2),   n_h = n N_h S_h / sum N_h S_h
    """
    z = stats.norm.ppf(1 - (1 - confianza) / 2)
    e = estratos.copy()
    e["p_usada"] = e["p"].clip(lower=p_minima, upper=1 - p_minima)
    e["S"] = np.sqrt(e["p_usada"] * (1 - e["p_usada"]))
    N = e["N"].sum()
    num = (e["N"] * e["S"]).sum() ** 2
    den = N**2 * margen**2 / z**2 + (e["N"] * e["S"] ** 2).sum()
    n = math.ceil(num / den)
    e["n_h"] = np.ceil(n * e["N"] * e["S"] / (e["N"] * e["S"]).sum()).astype(int)
    e["n_h"] = e[["n_h", "N"]].min(axis=1).clip(lower=np.minimum(2, e["N"]))
    e.attrs["n_total"] = int(e["n_h"].sum())
    return e
