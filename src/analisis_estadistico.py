"""
Análisis Estadístico de Hipótesis H1 y H2
==========================================
Contrasta formalmente las hipótesis H1 y H2 del TFM mediante tests
estadísticos no paramétricos aplicados sobre las métricas PS, US y PAU
calculadas por la pipeline principal.

    H1: La síntesis de entidades ficticias (Estrategia C) preserva mayor
        utilidad semántica que la sustitución por placeholders (Estrategia B),
        con un nivel de privacidad estadísticamente comparable.

    H2: El dominio médico presenta el trade-off más severo entre privacidad
        y utilidad, debido a la alta densidad de PII contextual interdependiente.

Metodología estadística:
    Se utiliza el test de Wilcoxon de rangos con signo para comparaciones
    pareadas entre estrategias (mismos prompts, distintas estrategias).
    Es el test adecuado porque las distribuciones de PS y US no pueden
    asumirse normales a priori, y las observaciones son pareadas por diseño.

    Para H2 se usa el test de Kruskal-Wallis para comparar el trade-off
    entre los cuatro dominios, seguido de comparaciones post-hoc por pares
    con corrección de Bonferroni para controlar el error de tipo I.

    Nivel de significación: α = 0.05 en todos los tests.

Dependencias:
    pip install pandas scipy numpy
"""

import json
import os
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------

def cargar_datos(ruta_csv: str = "data/metricas_resumen.csv") -> pd.DataFrame:
    """
    Carga el CSV de métricas generado por pipeline_tfm.py y valida
    que contiene las columnas necesarias para el análisis.
    """
    try:
        df = pd.read_csv(ruta_csv, encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"No se encontró '{ruta_csv}'. Ejecuta primero pipeline_tfm.py."
        )

    columnas_requeridas = {"id", "dominio", "estrategia", "PS", "US", "PAU"}
    if not columnas_requeridas.issubset(df.columns):
        raise ValueError(
            f"El CSV no contiene todas las columnas necesarias: {columnas_requeridas}"
        )

    return df


# ---------------------------------------------------------------------------
# Utilidades estadísticas
# ---------------------------------------------------------------------------

def test_wilcoxon_pareado(
    serie_a: np.ndarray,
    serie_b: np.ndarray,
    nombre_a: str,
    nombre_b: str,
    metrica: str,
) -> dict:
    """
    Ejecuta el test de Wilcoxon de rangos con signo sobre dos series
    pareadas y devuelve los resultados formateados.

    El test verifica si la distribución de las diferencias (serie_a - serie_b)
    es simétricamente centrada en cero. Se rechaza H0 si p < 0.05.

    Args:
        serie_a:  Valores de la primera condición.
        serie_b:  Valores de la segunda condición.
        nombre_a: Etiqueta de la primera condición.
        nombre_b: Etiqueta de la segunda condición.
        metrica:  Nombre de la métrica analizada (PS, US o PAU).

    Returns:
        Diccionario con estadístico, p-valor, tamaño del efecto (r) y
        dirección del resultado.
    """
    diferencias = serie_a - serie_b

    # Si todas las diferencias son cero el test no es aplicable
    if np.all(diferencias == 0):
        return {
            "metrica":   metrica,
            "comparacion": f"{nombre_a} vs {nombre_b}",
            "estadistico": 0.0,
            "p_valor":     1.0,
            "significativo": False,
            "media_a":     round(float(serie_a.mean()), 4),
            "media_b":     round(float(serie_b.mean()), 4),
            "tamano_efecto_r": 0.0,
            "direccion":   "Sin diferencia",
        }

    stat, p = stats.wilcoxon(serie_a, serie_b)

    # Tamaño del efecto r = Z / sqrt(N), donde Z se aproxima desde W.
    # Se acota z_arg para evitar ppf(1.0) = inf cuando p es extremadamente pequeño,
    # y r se limita a [0, 1] ya que es una correlación de rangos.
    n = len(serie_a)
    z = stats.norm.ppf(min(1 - p / 2, 1 - 1e-15))
    r = round(min(abs(z) / np.sqrt(n), 1.0), 4)

    if p < 0.05:
        direccion = f"{nombre_a} > {nombre_b}" if serie_a.mean() > serie_b.mean() \
                    else f"{nombre_b} > {nombre_a}"
    else:
        direccion = "Sin diferencia significativa"

    return {
        "metrica":         metrica,
        "comparacion":     f"{nombre_a} vs {nombre_b}",
        "estadistico":     round(float(stat), 4),
        "p_valor":         round(float(p), 6),
        "significativo":   bool(p < 0.05),
        "media_a":         round(float(serie_a.mean()), 4),
        "media_b":         round(float(serie_b.mean()), 4),
        "tamano_efecto_r": r,
        "direccion":       direccion,
    }


def interpretar_tamano_efecto(r: float) -> str:
    """
    Devuelve la interpretación cualitativa del tamaño del efecto r
    según los criterios de Cohen (1988).
    """
    if r < 0.1:
        return "negligible"
    elif r < 0.3:
        return "pequeño"
    elif r < 0.5:
        return "mediano"
    else:
        return "grande"


# ---------------------------------------------------------------------------
# Contraste de H1
# ---------------------------------------------------------------------------

def contrastar_h1(df: pd.DataFrame) -> dict:
    """
    Contrasta H1: C preserva mayor utilidad semántica que B con privacidad
    estadísticamente comparable.

    Operacionalización:
        - Parte 1 (utilidad): test de Wilcoxon sobre US(C) vs US(B).
          H1 se confirma en esta dimensión si US_C > US_B con p < 0.05.
        - Parte 2 (privacidad comparable): test de Wilcoxon sobre PS(C) vs PS(B).
          H1 requiere que PS(C) ≥ PS(B), es decir, que C no sacrifique privacidad.
          Si PS_C > PS_B con significación, H1 se confirma plenamente.
          Si no hay diferencia significativa en PS, H1 se confirma parcialmente.

    Args:
        df: DataFrame con métricas en formato largo.

    Returns:
        Diccionario con los resultados del contraste y la conclusión sobre H1.
    """
    b = df[df["estrategia"] == "B_Placeholder"].sort_values("id")
    c = df[df["estrategia"] == "C_Sintetica"].sort_values("id")

    resultado_us  = test_wilcoxon_pareado(c["US"].values,  b["US"].values,  "C", "B", "US")
    resultado_ps  = test_wilcoxon_pareado(c["PS"].values,  b["PS"].values,  "C", "B", "PS")
    resultado_pau = test_wilcoxon_pareado(c["PAU"].values, b["PAU"].values, "C", "B", "PAU")

    # Lógica de confirmación de H1
    utilidad_c_mayor   = resultado_us["significativo"] and c["US"].mean() > b["US"].mean()
    privacidad_no_peor = (not resultado_ps["significativo"]) or \
                         (resultado_ps["significativo"] and c["PS"].mean() >= b["PS"].mean())

    if utilidad_c_mayor and privacidad_no_peor:
        conclusion = "H1 CONFIRMADA: C preserva mayor utilidad que B con privacidad comparable o superior."
    elif privacidad_no_peor and not utilidad_c_mayor:
        conclusion = ("H1 CONFIRMADA PARCIALMENTE: C no sacrifica privacidad respecto a B, "
                      "pero la diferencia de utilidad no alcanza significación estadística global. "
                      "El análisis por dominio puede revelar confirmación en subconjuntos.")
    else:
        conclusion = "H1 REFUTADA: Los datos no apoyan que C supere a B en utilidad manteniendo privacidad comparable."

    return {
        "hipotesis": "H1",
        "enunciado": ("La síntesis de entidades ficticias preserva mayor utilidad semántica "
                      "que la sustitución por placeholders, con privacidad estadísticamente comparable."),
        "tests": {
            "US":  resultado_us,
            "PS":  resultado_ps,
            "PAU": resultado_pau,
        },
        "conclusion": conclusion,
    }


# ---------------------------------------------------------------------------
# Contraste de H2
# ---------------------------------------------------------------------------

def contrastar_h2(df: pd.DataFrame) -> dict:
    """
    Contrasta H2: el dominio médico presenta el trade-off privacidad/utilidad
    más severo de los cuatro dominios.

    Operacionalización:
        El trade-off se cuantifica como PS - US por prompt: valores altos
        indican que se gana privacidad a costa de utilidad (trade-off severo).
        Se aplica Kruskal-Wallis para detectar diferencias entre dominios,
        seguido de comparaciones post-hoc por pares Médico vs cada otro dominio
        con corrección de Bonferroni.

    Args:
        df: DataFrame con métricas en formato largo.

    Returns:
        Diccionario con los resultados del contraste y la conclusión sobre H2.
    """
    # Calcular trade-off score: diferencia PS - US por prompt y estrategia
    df_tradeoff = df.copy()
    df_tradeoff["tradeoff"] = df_tradeoff["PS"] - df_tradeoff["US"]

    dominios = df_tradeoff["dominio"].unique()

    # Kruskal-Wallis sobre el trade-off entre todos los dominios
    grupos = [
        df_tradeoff[df_tradeoff["dominio"] == d]["tradeoff"].values
        for d in dominios
    ]
    stat_kw, p_kw = stats.kruskal(*grupos)

    # Medias de trade-off por dominio (para identificar cuál es más severo)
    medias_tradeoff = df_tradeoff.groupby("dominio")["tradeoff"].mean().sort_values(ascending=False)
    dominio_max_tradeoff = medias_tradeoff.index[0]

    # Comparaciones post-hoc: Médico vs cada otro dominio
    # Corrección de Bonferroni: α_corregido = 0.05 / número de comparaciones
    n_comparaciones  = len(dominios) - 1
    alpha_bonferroni = 0.05 / n_comparaciones

    comparaciones_posthoc = []
    medico_vals = df_tradeoff[df_tradeoff["dominio"] == "Médico"]["tradeoff"].values

    for dominio in dominios:
        if dominio == "Médico":
            continue
        otro_vals = df_tradeoff[df_tradeoff["dominio"] == dominio]["tradeoff"].values
        stat_mw, p_mw = stats.mannwhitneyu(medico_vals, otro_vals, alternative="greater")

        comparaciones_posthoc.append({
            "comparacion":          f"Médico vs {dominio}",
            "estadistico_U":        round(float(stat_mw), 4),
            "p_valor":              round(float(p_mw), 6),
            "p_valor_bonferroni":   round(float(min(p_mw * n_comparaciones, 1.0)), 6),
            "significativo_corregido": bool(p_mw < alpha_bonferroni),
            "media_medico":         round(float(medico_vals.mean()), 4),
            "media_otro":           round(float(otro_vals.mean()), 4),
        })

    # Conclusión sobre H2
    medico_es_maximo = dominio_max_tradeoff == "Médico"
    alguna_diferencia_significativa = any(
        c["significativo_corregido"] for c in comparaciones_posthoc
    )

    if medico_es_maximo and alguna_diferencia_significativa:
        conclusion = ("H2 CONFIRMADA: El dominio médico presenta el trade-off más severo "
                      "y la diferencia es estadísticamente significativa respecto a al menos "
                      "un dominio alternativo tras corrección de Bonferroni.")
    elif medico_es_maximo and not alguna_diferencia_significativa:
        conclusion = ("H2 CONFIRMADA PARCIALMENTE: El dominio médico tiene el trade-off "
                      "más alto numéricamente, pero las diferencias no alcanzan significación "
                      "estadística tras la corrección de Bonferroni.")
    else:
        conclusion = (f"H2 REFUTADA: El dominio con mayor trade-off es '{dominio_max_tradeoff}', "
                      "no el médico.")

    return {
        "hipotesis": "H2",
        "enunciado": ("El dominio médico presenta el trade-off privacidad/utilidad más severo "
                      "de los cuatro dominios analizados."),
        "kruskal_wallis": {
            "estadistico": round(float(stat_kw), 4),
            "p_valor":     round(float(p_kw), 6),
            "significativo": bool(p_kw < 0.05),
        },
        "medias_tradeoff_por_dominio": medias_tradeoff.round(4).to_dict(),
        "dominio_max_tradeoff": dominio_max_tradeoff,
        "comparaciones_posthoc_medico": comparaciones_posthoc,
        "alpha_bonferroni": round(alpha_bonferroni, 4),
        "conclusion": conclusion,
    }


# ---------------------------------------------------------------------------
# Análisis complementario por dominio para H1
# ---------------------------------------------------------------------------

def analisis_h1_por_dominio(df: pd.DataFrame) -> list:
    """
    Repite el contraste de H1 (US: C vs B) desagregado por dominio.

    Este análisis es necesario porque los resultados globales mostraron
    que la dirección de H1 varía según el dominio, y documentar esa
    variación es parte del resultado científico del trabajo.

    Args:
        df: DataFrame con métricas en formato largo.

    Returns:
        Lista de diccionarios con los resultados por dominio.
    """
    resultados = []

    for dominio in sorted(df["dominio"].unique()):
        subdf = df[df["dominio"] == dominio]
        b_us  = subdf[subdf["estrategia"] == "B_Placeholder"].sort_values("id")["US"].values
        c_us  = subdf[subdf["estrategia"] == "C_Sintetica"].sort_values("id")["US"].values

        resultado = test_wilcoxon_pareado(c_us, b_us, "C", "B", "US")
        resultado["dominio"] = dominio
        resultado["media_C_US"] = round(float(c_us.mean()), 4)
        resultado["media_B_US"] = round(float(b_us.mean()), 4)
        resultado["h1_confirmada_en_dominio"] = bool(
            resultado["significativo"] and c_us.mean() > b_us.mean()
        )
        resultados.append(resultado)

    return resultados


# ---------------------------------------------------------------------------
# Salida formateada
# ---------------------------------------------------------------------------

def imprimir_resultado_wilcoxon(res: dict) -> None:
    metrica = res["metrica"]
    print(f"\n  Test Wilcoxon — {metrica} ({res['comparacion']})")
    print(f"    Media {res['comparacion'].split(' vs ')[0]}: {res['media_a']}")
    print(f"    Media {res['comparacion'].split(' vs ')[1]}: {res['media_b']}")
    print(f"    Estadístico W:   {res['estadistico']}")
    print(f"    p-valor:         {res['p_valor']}")
    print(f"    Tamaño efecto r: {res['tamano_efecto_r']} "
          f"({interpretar_tamano_efecto(res['tamano_efecto_r'])})")
    print(f"    Resultado: {'Significativo' if res['significativo'] else 'No significativo'} "
          f"— {res['direccion']}")


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def ejecutar_analisis(ruta_csv: str = "data/metricas_resumen.csv") -> None:
    """
    Ejecuta el análisis estadístico completo para H1 y H2 y exporta
    los resultados en formato JSON para su inclusión en la memoria.
    """
    print("Cargando métricas...")
    df = cargar_datos(ruta_csv)

    print(f"Dataset: {len(df)} observaciones | "
          f"{df['id'].nunique()} prompts | "
          f"{df['estrategia'].nunique()} estrategias | "
          f"{df['dominio'].nunique()} dominios\n")

    # -----------------------------------------------------------------------
    # H1
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("CONTRASTE DE H1")
    print("=" * 60)

    resultado_h1 = contrastar_h1(df)

    for metrica, res in resultado_h1["tests"].items():
        imprimir_resultado_wilcoxon(res)

    print(f"\n  CONCLUSIÓN: {resultado_h1['conclusion']}")

    # Análisis por dominio
    print("\n  — Análisis por dominio (US: C vs B) —")
    resultados_dominio = analisis_h1_por_dominio(df)
    for r in resultados_dominio:
        signo = "✓" if r["h1_confirmada_en_dominio"] else "✗"
        print(f"  {signo} {r['dominio']:<12} "
              f"US_C={r['media_C_US']} vs US_B={r['media_B_US']} | "
              f"p={r['p_valor']} | "
              f"H1 en dominio: {'Sí' if r['h1_confirmada_en_dominio'] else 'No'}")

    # -----------------------------------------------------------------------
    # H2
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("CONTRASTE DE H2")
    print("=" * 60)

    resultado_h2 = contrastar_h2(df)

    print(f"\n  Trade-off medio (PS - US) por dominio:")
    for dominio, valor in resultado_h2["medias_tradeoff_por_dominio"].items():
        marca = " ← máximo" if dominio == resultado_h2["dominio_max_tradeoff"] else ""
        print(f"    {dominio:<12}: {valor}{marca}")

    print(f"\n  Kruskal-Wallis (diferencia entre dominios):")
    kw = resultado_h2["kruskal_wallis"]
    print(f"    Estadístico H: {kw['estadistico']}")
    print(f"    p-valor:       {kw['p_valor']}")
    print(f"    Resultado: {'Diferencias significativas entre dominios' if kw['significativo'] else 'Sin diferencias significativas'}")

    print(f"\n  Comparaciones post-hoc Médico vs otros dominios")
    print(f"  (α Bonferroni = {resultado_h2['alpha_bonferroni']}):")
    for comp in resultado_h2["comparaciones_posthoc_medico"]:
        signo = "✓" if comp["significativo_corregido"] else "✗"
        print(f"  {signo} {comp['comparacion']:<25} "
              f"p={comp['p_valor']} | "
              f"p_corregido={comp['p_valor_bonferroni']} | "
              f"{'Significativo' if comp['significativo_corregido'] else 'No significativo'}")

    print(f"\n  CONCLUSIÓN: {resultado_h2['conclusion']}")

    # -----------------------------------------------------------------------
    # Exportación
    # -----------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)

    resumen_completo = {
        "H1": resultado_h1,
        "H2": resultado_h2,
        "H1_por_dominio": resultados_dominio,
    }

    with open("data/analisis_estadistico_h1_h2.json", "w", encoding="utf-8") as f:
        json.dump(resumen_completo, f, ensure_ascii=False, indent=2)

    # Tabla resumen para la memoria
    filas_resumen = []
    for metrica, res in resultado_h1["tests"].items():
        filas_resumen.append({
            "hipotesis":   "H1",
            "comparacion": res["comparacion"],
            "metrica":     metrica,
            "media_C":     res["media_a"],
            "media_B":     res["media_b"],
            "W":           res["estadistico"],
            "p_valor":     res["p_valor"],
            "r":           res["tamano_efecto_r"],
            "significativo": res["significativo"],
            "direccion":   res["direccion"],
        })

    pd.DataFrame(filas_resumen).to_csv(
        "data/tabla_wilcoxon_h1.csv", index=False, encoding="utf-8"
    )

    print("\nResultados exportados:")
    print("  → data/analisis_estadistico_h1_h2.json")
    print("  → data/tabla_wilcoxon_h1.csv")


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ejecutar_analisis()
