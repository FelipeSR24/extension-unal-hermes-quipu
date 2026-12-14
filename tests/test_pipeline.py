"""Pruebas con los datos reales de data/raw (se omiten si la carpeta está vacía)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # las pruebas no abren ventanas de figuras

import shutil
from pathlib import Path

import pandas as pd
import pytest

from extension_unal.base import cargar_config
from extension_unal.m0_datos import cargar_e_integrar
from extension_unal import base as lectura
from extension_unal import m0_datos as m0_calidad
from extension_unal import m3_supervivencia, m6_series
from extension_unal.base import sede_canonica

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data" / "raw"
hay_datos = any(DATOS.glob("*QUIPU_*.TXT")) and any(DATOS.glob("*Hermes*Proyectos*.xlsx"))
requiere_datos = pytest.mark.skipif(not hay_datos, reason="sin archivos en data/raw")


def test_sedes():
    assert sede_canonica("SEDE DE LA PAZ") == "LA_PAZ"
    assert sede_canonica("Sede Medellín") == "MEDELLIN"
    assert sede_canonica("DELAPAZ") == "LA_PAZ"
    assert pd.isna(sede_canonica("Sede Pruebas"))


@pytest.fixture(scope="module")
def nacional():
    return cargar_e_integrar(cargar_config(RAIZ / "config.toml", sede=""))


@requiere_datos
def test_quipu_llave_y_fechas(nacional):
    qf, q = nacional.quipu_fuentes, nacional.quipu
    assert q.duplicated(["empresa", "codigo_quipu"]).sum() == 0
    assert qf["fecha_inicio"].isna().sum() == 0
    assert q["n_fuentes"].sum() == len(qf)          # agregar fuentes no pierde filas


@requiere_datos
def test_universo_sin_duplicados(nacional):
    p = nacional.proyectos
    h = p[p["codigo_hermes"].notna()]
    assert h["codigo_hermes"].duplicated().sum() == 0
    solo_q = p[p["origen"] == "Solo Quipu"]
    assert solo_q.duplicated(["q_empresa", "q_codigo"]).sum() == 0


@requiere_datos
def test_m0_corre(nacional):
    tablas, texto = m0_calidad.ejecutar(nacional)
    assert "indicadores_clave" in tablas and "Kappa" in texto


@requiere_datos
def test_m6_corre(nacional, tmp_path):
    r = m6_series.ejecutar(nacional, tmp_path)
    assert len(r.figuras) == 9            # 5 del modelo + valor por sede + 3 de validación del curso
    assert (r.tablas["pronostico"]["pronostico"] >= 0).all()
    diag = r.tablas["diagnostico"].set_index("prueba")
    # Los residuos del modelo final no deben tener autocorrelación
    assert (diag.filter(like="Ljung-Box", axis=0)["p_valor"] > 0.05).all()
    # Coeficientes AR y MA significativos y raíces lejos del círculo unitario (lo exige elegir)
    coef = r.tablas["coeficientes"]
    assert (coef[coef["parametro"].str.startswith(("ar.", "ma."))]["p_valor"] < 0.05).all()
    assert {"raiz_unitaria", "candidatos"} <= set(r.tablas)


def test_phillips_perron_y_harvey():
    """Phillips-Perron detecta la raíz unitaria de una caminata aleatoria y no la de un AR(1)
    estacionario; la F de Harvey no rechaza con varianza constante y sí cuando la varianza crece."""
    import numpy as np
    from extension_unal.m6_series import f_harvey, phillips_perron
    rng = np.random.default_rng(1)
    e = rng.standard_normal(300)
    caminata = np.cumsum(e)
    ar1 = np.zeros(300)
    for t in range(1, 300):
        ar1[t] = 0.5 * ar1[t - 1] + e[t]
    assert phillips_perron(caminata, "c")[1] > 0.10
    assert phillips_perron(ar1, "c")[1] < 0.01
    assert f_harvey(e)[1] > 0.05
    assert f_harvey(e * np.linspace(1, 4, 300))[1] < 0.01


def test_subconjuntos_recupera_rezagos():
    """Con un MA en el rezago 5 y un AR en el 1, la búsqueda por subconjuntos los encuentra."""
    import numpy as np
    from extension_unal.m6_series import subconjuntos_arma
    rng = np.random.default_rng(7)
    e = rng.standard_normal(400)
    y = np.zeros(400)
    for t in range(5, 400):
        y[t] = 0.6 * y[t - 1] + e[t] + 0.7 * e[t - 5]
    mejores = subconjuntos_arma(y, np.zeros((400, 1)), 12, 0, max_terminos=3, mejores=3)
    assert any(1 in p and 5 in q for p, q, _ in mejores)


@requiere_datos
def test_sede_con_sus_propios_archivos(tmp_path, nacional):
    """Una sede que sube solo su Quipu y su Hermes debe obtener lo mismo que el nacional filtrado."""
    sede = "MANIZALES"
    datos = tmp_path / "data" / "raw"
    datos.mkdir(parents=True)
    for f in DATOS.glob(f"*QUIPU_{sede}*.TXT"):
        shutil.copy(f, datos / f.name)
    hermes = pd.read_excel(next(DATOS.glob("*Hermes*Proyectos*.xlsx")), dtype=object)
    hermes[hermes["SEDE"].map(sede_canonica) == sede].to_excel(
        datos / "Reporte_Hermes_Proyectos_Manizales.xlsx", index=False)
    (tmp_path / "config.toml").write_text((RAIZ / "config.toml").read_text(encoding="utf-8")
                                          .replace('hermes_rup = "*RUP*.xlsx"', 'hermes_rup = "no_existe"')
                                          .replace('alertas = "*alertas*.xlsx"', 'alertas = "no_existe"'),
                                          encoding="utf-8")
    local = cargar_e_integrar(cargar_config(tmp_path / "config.toml"))
    nac = nacional.proyectos[nacional.proyectos["sede_final"] == sede]
    c_local = local.proyectos["origen"].value_counts().to_dict()
    c_nac = nac["origen"].value_counts().to_dict()
    assert c_local == c_nac, (c_local, c_nac)


@requiere_datos
def test_m3_corre(nacional, tmp_path):
    r = m3_supervivencia.ejecutar(nacional, tmp_path)
    pob = dict(r.tablas["poblacion"].values)
    # Eventos + censurados = población analizada
    assert pob["Liquidados (evento)"] + pob["No liquidados al corte (censurados)"] == \
        pob["Sin fechas inconsistentes (liquidación antes del fin)"]
    # 3 curvas + factores + diagnóstico log-logístico, y Cox-Snell si el modelo es AFT
    assert len(r.figuras) == (6 if "cox_snell" in r.tablas["modelo"].attrs else 5)
    # El RMST a un horizonte nunca supera el horizonte; la diferencia de la referencia es 0
    rm = r.tablas["rmst"]
    assert (rm["rmst_dias"] <= rm["horizonte_meses"] * 30 + 1e-9).all()
    assert (rm.loc[rm["diferencia_ic95"] == "referencia", "diferencia_vs_referencia_dias"] == 0).all()


def test_rmst_igual_a_lifelines_y_logrank_estratificado_con_un_estrato():
    """rmst_km coincide con lifelines; la log-rank estratificada con un solo estrato es la usual."""
    import numpy as np
    import pandas as pd
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test
    from lifelines.utils import restricted_mean_survival_time
    from extension_unal.m3_supervivencia import logrank_estratificado, rmst_km
    rng = np.random.default_rng(3)
    t = np.round(rng.exponential(300, 400)); e = (rng.random(400) < 0.7).astype(int)
    g = rng.choice(["a", "b", "c"], 400)
    mu, _ = rmst_km(t, e, 360.0)
    assert abs(mu - restricted_mean_survival_time(KaplanMeierFitter().fit(t, e), t=360)) < 1e-6
    df = pd.DataFrame({"dias": t, "evento": e, "g": g, "s": 1})
    assert abs(logrank_estratificado(df, "g", "s")["chi2"] - multivariate_logrank_test(t, g, e).test_statistic) < 1e-6


def test_ic_oe_exacto_es_clopper_pearson_con_probabilidades_iguales():
    import numpy as np
    from scipy import stats
    from extension_unal.estadistica import ic_oe_exacto
    li, ls = ic_oe_exacto(np.full(80, 0.2), 25)
    cp = stats.binomtest(25, 80).proportion_ci(method="exact")
    assert abs(li - cp.low / 0.2) < 1e-6 and abs(ls - cp.high / 0.2) < 1e-6


def test_etapa_ciclo_vida():
    import pandas as pd
    from extension_unal.base import etapa_ciclo_vida
    fase = pd.Series([1, 1, 1, 2, 2, 2, 3, 3], dtype="Int64")
    sub = pd.Series(["En curso", "Estudio de mercado finalizado", "Propuesta desistida por el usuario",
                     "En curso", "Derogado", "Para liquidar", "En curso", "Liquidado"])
    assert etapa_ciclo_vida(fase, sub).tolist() == [
        "En formulación", "No vigente", "No vigente",
        "Establecido", "No vigente", "No vigente", "Establecido", "Establecido"]


def test_cuaderno_compila():
    """analisis.py (el cuaderno por celdas) debe ser Python válido y tener todas las secciones."""
    import ast
    texto = (Path(__file__).parents[1] / "analisis.py").read_text(encoding="utf-8")
    ast.parse(texto)
    for codigo in ("M0", "M1", "M2", "M3", "M4", "M5", "M6"):
        assert f"# %% {codigo} · Guardar resultados" in texto

def test_m4_corre(nacional, tmp_path):
    from extension_unal import m4_indicadores as m4
    r = m4.ejecutar(nacional, tmp_path)
    assert len(r.figuras) == 4
    conteo, resumen = r.tablas["resumen"]
    # Cada actor evaluado queda en exactamente una de las cinco clases
    evaluados = resumen["evaluados (n >= %d)" % m4.N_MIN]
    assert (resumen[m4.CLASES].sum(axis=1) == evaluados).all()
    # La llave de directores no se repite y cubre todos los códigos de las tablas
    assert r.llave_directores["codigo"].is_unique
    assert set(r.tablas["directores"]["actor"]) <= set(r.llave_directores["codigo"])
    # Las tablas solo muestran actores clasificables
    assert (r.tablas["directores"]["proyectos"] >= m4.N_MIN).all()


def test_m1_corre(nacional, tmp_path):
    import numpy as np
    from extension_unal import m1_capacidades as m1
    r = m1.ejecutar(nacional, tmp_path)
    assert len(r.figuras) == 3
    port = r.tablas["portafolio"]
    assert abs(port["%_proyectos"].sum() - 100) < 0.5 and abs(port["%_valor"].sum() - 100) < 0.5
    # Gini: 0 con valores iguales; cercano a 1 cuando uno solo concentra todo
    assert m1.gini(np.ones(10)) == 0
    assert m1.gini(np.r_[np.zeros(99), 1.0]) > 0.98
    # Análisis de correspondencias: la inercia total es chi2 / n
    t, prueba, _, ca = m1.paso_especializacion(m1.paso_bases(nacional)[1])
    assert abs(ca["inercia"].sum() - prueba["chi2"] / t.values.sum()) < 1e-6
    # ANOVA: el F de la tabla es el de scipy y el eta cuadrado está entre 0 y 1
    anova, comp, _ = r.tablas["anova_valor"]
    assert 0 <= anova.attrs["eta2"] <= 1 and len(comp) == anova.attrs["k"] * (anova.attrs["k"] - 1) // 2
    g = r.tablas["grupos_facultades"][0]
    assert set(g["unidad"]) == set(t.index) and g["grupo"].nunique() == g.attrs["k"]


def test_games_howell_igual_a_welch_con_dos_grupos():
    """Con dos grupos, Games-Howell coincide con la prueba t de Welch (q = t * raíz de 2)."""
    import numpy as np
    import pandas as pd
    from scipy import stats
    from extension_unal.m1_capacidades import games_howell
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 40), rng.normal(0.6, 2, 25)
    y = pd.Series(np.r_[a, b]); g = pd.Series(["a"] * 40 + ["b"] * 25)
    gh = games_howell(y, g)
    assert abs(gh["p_ajustado"].iloc[0] - stats.ttest_ind(a, b, equal_var=False).pvalue) < 1e-3


def test_nit_sin_digito_verificacion():
    import pandas as pd
    from extension_unal.base import digito_verificacion, normalizar_nit
    assert digito_verificacion("830027904") == 1          # DIMAR: 830027904-1
    s = pd.Series(["8300279041", "830027904", "8300279049", "1234567890"])
    assert normalizar_nit(s).tolist() == ["830027904", "830027904", "8300279049", "1234567890"]


def test_m2_corre(nacional, tmp_path):
    from extension_unal import m2_redes as m2
    r = m2.ejecutar(nacional, tmp_path)
    assert len(r.figuras) == 5   # incluye el dendrograma de facultades
    g = r.tablas["grupos_por_clientes"][0]
    assert g["grupo"].nunique() == g.attrs["k"] and -1 <= g.attrs["silueta"] <= 1
    frag = r.tablas["fragilidad"]
    # Sin retiros se conserva todo; el retiro dirigido nunca conserva más que el azar en promedio
    assert frag.loc[0, "valor_conservado_%_dirigido"] == 100
    assert (frag["valor_conservado_%_dirigido"] <= frag["valor_conservado_%_azar"] + 1e-9).all()
    # La red es bipartita: ninguna arista une dos directores o dos entidades
    h, e, G = m2.paso_red(nacional)
    assert all(a[0] != b[0] for a, b in G.edges())


def test_documento_entidad_en_formatos_raros():
    import pandas as pd
    from extension_unal.base import _partir_entidad
    t = _partir_entidad(pd.Series([
        "N.I.T. 891.480.035-9 - Universidad Tecnológica de Pereira - UTP",
        "N.I.T. 8600|29924-7 - Universidad Cooperativa de Colombia",
        "N.I.T. CTM140822BS2 - CARBON TRUST MEXICO",
        "C.E. 0 - SIN DOCUMENTO; N.I.T. 860014047 - ASOCIACION DE AVIADORES CIVILES",
        "N.I.T. 899999061 - UNIDAD DE CATASTRO\nDISTRITAL",
        "N.I.T. 890801167 -",
        "N.I.T. -1885 - Gobernación de Cundinamarca"]))
    assert t["entidad_documento"].tolist() == ["891480035", "860029924", "CTM140822BS2", "860014047",
                                               "899999061", "890801167", "H1885"]
    assert t["entidad_nombre"].iloc[0] == "Universidad Tecnológica de Pereira - UTP"
    assert t["entidad_nombre"].iloc[4] == "UNIDAD DE CATASTRO DISTRITAL"
    assert pd.isna(t["entidad_nombre"].iloc[5])


def test_prioridad_nombres_entidad():
    import pandas as pd
    from extension_unal.base import nombres_entidad
    h = pd.DataFrame({"entidad_documento": ["1", "1", "2", "3", "4"],
                      "entidad_nombre": ["A", None, None, None, None],
                      "codigo_hermes": [10, 11, 20, 30, 40]})
    rup = pd.DataFrame({"codigo_hermes": [20], "entidad_contratante": ["B (RUP)"]})
    corr = pd.DataFrame({"nit": ["3"], "nombre": ["C (corrección)"]})
    n = nombres_entidad(h, rup, corr)
    assert n.loc["1", "nombre"] == "A" and n.loc["2", "nombre"] == "B (RUP)"
    assert n.loc["3", "nombre"] == "C (corrección)" and n.loc["4", "nombre"] == "NIT 4"
    assert n.loc["4", "fuente"] == "Sin nombre en ningún registro"


def test_m5_sin_fuga_y_corre(nacional, tmp_path):
    import numpy as np
    import pandas as pd
    from extension_unal import m5_alerta as m5
    b, datos = m5.paso_datos(nacional)
    # El historial del director solo usa proyectos con resultado conocido antes del inicio:
    # sin historial, la tasa es exactamente la media a priori
    sin = b[b["dir_hist_n"] == 0]
    assert np.allclose(sin["dir_hist_tasa"], sin["dir_hist_tasa"].iloc[0])
    # Ninguna variable usada se calcula con fechas de liquidación
    usadas = {v for cat, num in m5.CONJUNTOS.values() for v in cat + num}
    assert not any("liquid" in v for v in usadas)
    # La censura al corte de entrenamiento no deja ver liquidaciones posteriores
    tr = b[~b["prueba"]]
    T, E = m5.censurar(tr, m5.CORTE_ENTRENAMIENTO)
    assert not ((E == 1) & (tr["fecha_liquidacion"] > m5.CORTE_ENTRENAMIENTO).to_numpy()).any()
    r = m5.ejecutar(nacional, tmp_path)
    des = r.tablas["desempeno"]
    assert (des["elegido"] == "Sí").sum() == 1
    assert des["indice_C"].between(0, 1).all()
    # Las probabilidades de las 6 categorías suman 100 % para cada proyecto vigente
    probs = r.vigentes[[c for c in r.vigentes if c.startswith("prob_") and c != "prob_alta_o_extemporanea_%"]]
    assert np.allclose(probs.sum(axis=1), 100, atol=0.6)


def test_probabilidades_condicionadas():
    import numpy as np
    from extension_unal import m5_alerta as m5
    # Curva exponencial con mediana de 300 días; plazo de 180
    S = np.exp(-np.log(2) * m5.GRILLA / 300)[None, :]
    p = m5.probabilidades(S, np.array([180.0]))[0]
    assert abs(p.sum() - 1) < 1e-9 and abs(p[0] - (1 - np.exp(-np.log(2) * 180 / 300))) < 1e-3
    # Si ya pasaron 400 días sin liquidar, ya no puede quedar dentro del plazo ni en Alerta baja
    pc = m5.probabilidades(S, np.array([180.0]), np.array([400.0]))[0]
    assert pc[0] == 0 and pc[1] == 0 and abs(pc.sum() - 1) < 1e-9


def test_semaforo_igual_a_la_matriz():
    import pandas as pd
    from extension_unal.base import categoria
    # Pares (meses vencidos, alerta) tomados de la Matriz de Seguimiento a Proyectos de Extensión (instrumento propio) (corte 2026-11-22)
    pares = [(20.8, "4. ALERTA ALTA"), (12.8, "3. ALERTA MEDIA ALTA"), (35.8, "5. ALERTA DE EXTEMPORANEIDAD"),
             (6.8, "2. ALERTA MEDIA"), (5.9, "1. ALERTA BAJA"), (9.7, "2. ALERTA MEDIA"), (14.8, "3. ALERTA MEDIA ALTA"),
             (-3.0, "0. NO VENCIDO"), (6.0, "1. ALERTA BAJA"), (25.0, "4. ALERTA ALTA"), (None, "6. N/A")]
    assert categoria(pd.Series([m for m, _ in pares])).tolist() == [c for _, c in pares]

def test_poisson_binomial_y_embudo_exacto():
    import numpy as np
    import pandas as pd
    from scipy import stats
    from extension_unal.estadistica import embudo, limites_embudo_exactos, poisson_binomial
    # Con probabilidades iguales es una binomial
    f = poisson_binomial([0.1] * 10)
    assert abs(f.sum() - 1) < 1e-12 and np.allclose(f, stats.binom.pmf(range(11), 10, 0.1))
    # Un actor con 0 de 40 éxitos cuando se esperaban 8 es peor de lo esperado
    df = pd.DataFrame({"actor": ["A"] * 40 + ["B"] * 200, "y": [0] * 40 + [1] * 48 + [0] * 152, "p": 0.2})
    t, _ = embudo(df, "actor", "y", "p", n_min=10)
    assert t.set_index("actor").loc["A", "clasificacion"].startswith("Peor")
    li, ls = limites_embudo_exactos(0.1, np.array([10, 100, 1000]), 0.95)
    assert (li <= 0.1).all() and (ls >= 0.1).all() and ls[0] > ls[-1]


def test_chi2_monte_carlo_y_hosmer_lemeshow():
    import numpy as np
    import pandas as pd
    from extension_unal.estadistica import chi_cuadrado, hosmer_lemeshow
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.choice(list("abcdefgh"), 60), "b": rng.choice(list("xy"), 60, p=[0.9, 0.1])})
    r = chi_cuadrado(df, "a", "b")
    assert r["pct_celdas_esperado_menor_5"] > 20 and 0 < r["p_valor_monte_carlo"] <= 1
    p = rng.uniform(0.05, 0.95, 2000)
    hl = hosmer_lemeshow(rng.binomial(1, p), p)
    assert hl["gl"] == 8 and hl["p_valor"] > 0.001     # modelo correcto: no debe rechazar con fuerza


def test_m1_un_segmento_por_contrato(nacional):
    from extension_unal.m1_capacidades import paso_bases
    _, r = paso_bases(nacional)
    assert r["id_contrato"].is_unique


def test_prorrateo_conserva_el_valor_y_deflacta():
    """El valor repartido por días suma el valor del proyecto, y el IPC lleva a pesos del último mes."""
    import numpy as np
    import pandas as pd
    from extension_unal.m6_series import deflactar, valor_ejecutado_mensual
    h = pd.DataFrame({"sede": ["A", "A"], "valor_proyecto": [120.0, 60.0],
                      "fecha_inicio": pd.to_datetime(["2026-01-15", "2026-03-01"]),
                      "fecha_fin_ejecucion": pd.to_datetime(["2026-04-14", "2026-05-31"])})
    t = valor_ejecutado_mensual(h)["A"]
    assert abs(t.sum() - 180) < 1e-9
    assert np.allclose(t.round(2).values, [22.67, 37.33, 61.55, 38.23, 20.22])   # ejemplo del diagrama
    ipc = pd.Series([100.0, 110.0], index=pd.period_range("2026-01", periods=2, freq="M"))
    real, _, _ = deflactar(pd.Series([10.0, 10.0], index=ipc.index), ipc)
    assert np.allclose(real.values, [11.0, 10.0])


def test_leer_ipc():
    from extension_unal.base import leer_ipc
    rutas = sorted(DATOS.glob("*IPC*Indices*.xlsx"))
    if not rutas:
        return
    ipc = leer_ipc(rutas)
    assert abs(ipc[pd.Period("2018-12", "M")] - 100) < 0.01     # base diciembre 2018 = 100



def test_formato_numeros_documento():
    """El documento escribe los números en formato colombiano sin dañar los que ya lo están."""
    from extension_unal.latex import a_espanol, num
    assert num(14466) == "14.466" and num(0.7912, 2) == "0,79" and num(9.5, 1) == "9,5"
    assert a_espanol("14,466 proyectos; kappa 0.79 (0.77 a 0.81)") == "14.466 proyectos; kappa 0,79 (0,77 a 0,81)"
    assert a_espanol("O/E = 1,20; 24.394 millones; desde 2018-01-01") == "O/E = 1,20; 24.394 millones; desde 2018-01-01"
