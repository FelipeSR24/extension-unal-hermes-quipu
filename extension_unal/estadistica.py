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


def hosmer_lemeshow(y, p, grupos: int = 10) -> dict:
    """Prueba de bondad de ajuste de Hosmer y Lemeshow (2013, sec. 5.2.2) para una regresión
    logística: se agrupan los casos por deciles de la probabilidad ajustada y se compara lo
    observado con lo esperado. H0: el modelo está bien calibrado. Con n grande la prueba rechaza
    por diferencias pequeñas (Paul, Pennell y Lemeshow, 2013): se lee junto con la tabla de deciles."""
    q = pd.qcut(pd.Series(p), grupos, labels=False, duplicates="drop")
    t = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float), "g": q.values}).groupby("g").agg(
        n=("y", "size"), observados=("y", "sum"), esperados=("p", "sum"))
    v = t["esperados"] * (1 - t["esperados"] / t["n"])
    chi = float((((t["observados"] - t["esperados"]) ** 2) / v).sum())
    gl = len(t) - 2
    return {"chi2": chi, "gl": gl, "p_valor": float(stats.chi2.sf(chi, gl)), "tabla": t.reset_index()}


def poisson_binomial(ps: np.ndarray) -> np.ndarray:
    """Distribución exacta del número de éxitos en ensayos independientes con probabilidades
    distintas p_1..p_n (Poisson-binomial): P(O = k), k = 0..n, por convolución sucesiva."""
    f = np.array([1.0])
    for q in np.asarray(ps, float):
        f = np.convolve(f, [1 - q, q])
    return f


def _p_odds(ps: np.ndarray, psi: float) -> np.ndarray:
    """Probabilidades con las odds multiplicadas por psi: p * psi / (1 - p + p * psi)."""
    return ps * psi / (1 - ps + ps * psi)


def ic_oe_exacto(ps: np.ndarray, o: int, confianza: float = 0.95) -> tuple[float, float]:
    """IC exacto de O/E por inversión de la prueba Poisson-binomial. Se desplazan las odds de todos
    los proyectos del actor por un factor psi (las probabilidades siguen en (0, 1)) y se buscan
    los psi que dejan una cola de alfa/2 con lo observado (Clopper-Pearson generalizado). El IC de
    O/E es E(O | psi) / E en esos dos extremos; es monotónico en psi y coherente con la
    clasificación exacta (psi = 1 es la hipótesis nula)."""
    alfa = (1 - confianza) / 2
    ps = np.clip(np.asarray(ps, float), 1e-9, 1 - 1e-9)
    E = ps.sum()

    def colas(lpsi):
        f = poisson_binomial(_p_odds(ps, math.exp(lpsi)))
        return float(f[o:].sum()), float(f[:o + 1].sum())

    def biseccion(cond, lo=-25.0, hi=25.0):
        for _ in range(60):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if cond(m) else (lo, m)
        return (lo + hi) / 2
    # Límite inferior: el psi más pequeño con P(O >= o) >= alfa
    l_inf = -np.inf if o == 0 else biseccion(lambda lp: colas(lp)[0] < alfa)
    # Límite superior: el psi más grande con P(O <= o) >= alfa
    l_sup = np.inf if o >= len(ps) else biseccion(lambda lp: colas(lp)[1] >= alfa)
    inf = 0.0 if not np.isfinite(l_inf) else float(_p_odds(ps, math.exp(l_inf)).sum() / E)
    sup = len(ps) / E if not np.isfinite(l_sup) else float(_p_odds(ps, math.exp(l_sup)).sum() / E)
    return inf, sup


def embudo(df: pd.DataFrame, actor: str, y: str, p_esp: str, n_min: int = 10,
           confianza: tuple[float, float] = (0.95, 0.998)) -> tuple[pd.DataFrame, dict]:
    """Comparación de actores con razón observado/esperado y gráfico de embudo (Spiegelhalter, 2005).

    df: una fila por proyecto, con el resultado y (0/1) y su probabilidad esperada p_esp según el
    tipo de proyecto (estandarización indirecta). Para cada actor: O = éxitos, E = suma de p_esp.
    Un solo criterio, exacto, para la clasificación y para el gráfico:
    - Bajo H0 (el actor se comporta como se espera para sus proyectos), O sigue una distribución
      Poisson-binomial con las p_esp de sus proyectos. Colas exactas P(O >= o) y P(O <= o).
    - Puntaje exacto z = -Phi^-1(p medio superior), con p medio = P(O > o) + P(O = o) / 2.
    - Sobredispersión phi = promedio de z^2 winsorizado al 10 % (Spiegelhalter, 2005); se usa si
      la prueba chi-cuadrado (k * phi frente a chi2 con k gl) rechaza al 5 %.
    - clasificacion: sin sobredispersión, la cola exacta frente a 2,5 % y 0,1 % (límites de 95 % y
      99,8 %). clasificacion_sobredispersion: la misma cola frente a Phi(-z_c * raiz(phi)), es
      decir, límites ampliados por phi. Esta última es la que sostiene las conclusiones.
    - IC 95 % exacto de O/E por inversión de la prueba (ic_oe_exacto).
    - posicion: tasa en la escala de la tasa global p0 que deja la misma cola exacta en una
      binomial(n, p0); así un actor queda fuera de un límite del gráfico si y solo si su prueba
      exacta lo clasifica fuera (Poisson-binomial en ambos).
    Solo se clasifican actores con n >= n_min."""
    p0 = df[y].mean()
    g = df.groupby(actor).agg(n=(y, "size"), observados=(y, "sum"), esperados=(p_esp, "sum"))
    g["oe"] = g["observados"] / g["esperados"]
    colas, zexacto, ics = {}, {}, {}
    for a, sub in df.groupby(actor):
        ps = sub[p_esp].to_numpy()
        f = poisson_binomial(ps)
        o = int(sub[y].sum())
        colas[a] = (float(f[o:].sum()), float(f[:o + 1].sum()))
        medio = float(f[o + 1:].sum() + f[o] / 2)
        zexacto[a] = -stats.norm.ppf(np.clip(medio, 1e-15, 1 - 1e-15))
        ics[a] = ic_oe_exacto(ps, o, confianza[0]) if len(sub) >= n_min else (np.nan, np.nan)
    g["p_cola_superior"] = [colas[a][0] for a in g.index]
    g["p_cola_inferior"] = [colas[a][1] for a in g.index]
    g["z"] = [zexacto[a] for a in g.index]
    g["oe_ic_inf"] = [ics[a][0] for a in g.index]
    g["oe_ic_sup"] = [ics[a][1] for a in g.index]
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
    g["tasa_observada"] = g["observados"] / g["n"]
    g["tasa_esperada"] = g["esperados"] / g["n"]
    g["tasa_ajustada"] = (g["oe"] * p0).clip(0, 1)
    sup, inf = g["p_cola_superior"], g["p_cola_inferior"]

    def clasificar(ca, cb):
        return np.select([sup <= cb, sup <= ca, inf <= cb, inf <= ca],
                         ["Mejor de lo esperado (99,8 %)", "Mejor de lo esperado (95 %)",
                          "Peor de lo esperado (99,8 %)", "Peor de lo esperado (95 %)"], "Dentro de lo esperado")
    evaluado = g["n"] >= n_min
    nada = f"Sin clasificar (menos de {n_min} proyectos)"
    g["clasificacion"] = np.where(evaluado, clasificar((1 - confianza[0]) / 2, (1 - confianza[1]) / 2), nada)
    ca_phi, cb_phi = (stats.norm.sf(z * math.sqrt(phi_usado)) for z in (za, zb))
    g["clasificacion_sobredispersion"] = np.where(evaluado, clasificar(ca_phi, cb_phi), nada)
    g["atipico_sobredispersion"] = np.where(
        evaluado, np.where(g["clasificacion_sobredispersion"] != "Dentro de lo esperado", "Sí", "No"), "")
    # Posición en el gráfico: la tasa de una binomial(n, p0) con la misma cola exacta
    pos = []
    for n, s_, i_ in zip(g["n"], sup, inf):
        alfa = 1 - s_ if s_ < i_ else i_
        pos.append(_cuantil_binomial(p0, n, alfa))
    g["posicion"] = pos
    info = {"tasa_global": p0, "actores": len(g), "actores_evaluados": k, "phi": phi, "p_sobredispersion": p_phi,
            "phi_usado": phi_usado, "z_95": za, "z_998": zb, "n_min": n_min,
            "conf_phi": (1 - 2 * ca_phi, 1 - 2 * cb_phi)}
    return g.reset_index(), info


def _cuantil_binomial(p0: float, n: float, alfa: float) -> float:
    """Cuantil interpolado de binomial(n, p0) / n (el mismo de limites_embudo_exactos)."""
    alfa = float(np.clip(alfa, 1e-12, 1 - 1e-12))
    r = stats.binom.ppf(alfa, n, p0)
    fr, fr1 = stats.binom.cdf(r, n, p0), stats.binom.cdf(r - 1, n, p0)
    a = (fr - alfa) / (fr - fr1) if fr - fr1 > 0 else 0
    return float(np.clip((r - a) / n, 0, 1))


def limites_embudo_exactos(p0: float, n: np.ndarray, confianza: float) -> tuple[np.ndarray, np.ndarray]:
    """Límites binomiales exactos de una proporción p0 con interpolación (Spiegelhalter, 2005,
    apéndice): r = cuantil binomial; alfa' = (F(r) - alfa) / (F(r) - F(r - 1)); límite = (r - alfa') / n."""
    n = np.asarray(n, float).round()
    salida = []
    for alfa in ((1 - confianza) / 2, 1 - (1 - confianza) / 2):
        r = stats.binom.ppf(alfa, n, p0)
        fr, fr1 = stats.binom.cdf(r, n, p0), stats.binom.cdf(r - 1, n, p0)
        a = np.where(fr - fr1 > 0, (fr - alfa) / np.where(fr - fr1 > 0, fr - fr1, 1), 0)
        salida.append(np.clip((r - a) / n, 0, 1))
    return salida[0], salida[1]
