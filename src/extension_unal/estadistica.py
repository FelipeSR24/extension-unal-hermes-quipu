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


def embudo(df: pd.DataFrame, actor: str, y: str, p_esp: str, n_min: int = 10,
           confianza: tuple[float, float] = (0.95, 0.998)) -> tuple[pd.DataFrame, dict]:
    """Comparación de actores con razón observado/esperado y gráfico de embudo (Spiegelhalter, 2005).

    df: una fila por proyecto, con el resultado y (0/1) y su probabilidad esperada p_esp según el
    tipo de proyecto (estandarización indirecta). Para cada actor: O = éxitos, E = suma de p_esp,
    tasa ajustada r = (O / E) * p0, con p0 la tasa global, y
    z = (r - p0) / raíz(p0 (1 - p0) / n), que es lo que dibuja el gráfico de embudo (tasa ajustada
    frente a n con límites p0 +- z raíz(p0 (1 - p0) / n)); así la clase coincide con el gráfico.
    - clasificacion: compara cada actor con lo esperado usando solo la variación por azar
      (límites de 95 % y 99,8 %). Responde: ¿este actor difiere de lo esperado?
    - atipico_sobredispersion: además admite que los actores varían entre sí más que por azar
      (sobredispersión phi = promedio de z^2 winsorizado al 10 %, Spiegelhalter 2005). Responde:
      ¿es extremo incluso frente a la variación habitual entre actores? (límite de 99,8 %).
    Solo se clasifican actores con n >= n_min."""
    p0 = df[y].mean()
    g = df.groupby(actor).agg(n=(y, "size"), observados=(y, "sum"), esperados=(p_esp, "sum"))
    g["V"] = df.assign(_v=df[p_esp] * (1 - df[p_esp])).groupby(actor)["_v"].sum()
    g["oe"] = g["observados"] / g["esperados"]
    g["z"] = (g["oe"] * p0 - p0) / np.sqrt(p0 * (1 - p0) / g["n"])
    ev = g[g["n"] >= n_min]
    k = len(ev)
    if k >= 3:
        lo, hi = np.percentile(ev["z"], [10, 90])
        phi = float(np.mean(np.clip(ev["z"], lo, hi) ** 2))
        p_phi = float(stats.chi2.sf(k * phi, k))
    else:
        phi, p_phi = 1.0, 1.0
    phi_usado = phi if (phi > 1 and p_phi < 0.05) else 1.0
    za, zb = (stats.norm.ppf(1 - (1 - c) / 2) for c in confianza)
    se = np.sqrt(g["V"]) / g["esperados"]
    g["oe_ic_inf"] = (g["oe"] - za * se).clip(lower=0)
    g["oe_ic_sup"] = g["oe"] + za * se
    g["tasa_observada"] = g["observados"] / g["n"]
    g["tasa_esperada"] = g["esperados"] / g["n"]
    g["tasa_ajustada"] = (g["oe"] * p0).clip(0, 1)
    z = g["z"]
    clase = np.select([z >= zb, z >= za, z <= -zb, z <= -za],
                      ["Mejor de lo esperado (99,8 %)", "Mejor de lo esperado (95 %)",
                       "Peor de lo esperado (99,8 %)", "Peor de lo esperado (95 %)"], "Dentro de lo esperado")
    evaluado = g["n"] >= n_min
    g["clasificacion"] = np.where(evaluado, clase, f"Sin clasificar (menos de {n_min} proyectos)")
    extremo = (z / math.sqrt(phi_usado)).abs() >= zb
    g["atipico_sobredispersion"] = np.where(evaluado, np.where(extremo, "Sí", "No"), "")
    info = {"tasa_global": p0, "actores": len(g), "actores_evaluados": k, "phi": phi, "p_sobredispersion": p_phi,
            "phi_usado": phi_usado, "z_95": za, "z_998": zb, "n_min": n_min}
    return g.reset_index(), info


def limites_embudo(p0: float, n: np.ndarray, z: float, phi: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Límites de control de una proporción p0 para cada tamaño n (aproximación normal)."""
    m = z * np.sqrt(phi * p0 * (1 - p0) / n)
    return np.clip(p0 - m, 0, 1), np.clip(p0 + m, 0, 1)
