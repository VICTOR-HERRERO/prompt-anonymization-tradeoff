"""
Pipeline de Evaluación de Estrategias de Anonimización de Prompts para LLMs
============================================================================
Implementa las tres estrategias de anonimización definidas en el diseño
experimental del TFM y calcula las métricas Privacy Score (PS),
Utility Score (US) y Privacy-Anonymization-Utility Index (PAU).

Estrategias:
    A - Supresión: eliminación completa de la entidad PII detectada.
    B - Sustitución por placeholder: reemplazo por etiqueta tipada [TIPO_N].
    C - Síntesis de entidades ficticias: sustitución por datos coherentes
        generados con Faker, con bóveda de mapeo para reversión.

Métricas:
    PS  - Privacy Score: proporción de PII original no recuperable tras anonimización.
    US  - Utility Score: similitud semántica entre prompt original y anonimizado.
    PAU - Privacy-Anonymization-Utility Index: media ponderada de PS y US.
          PAU = α·PS + (1-α)·US, donde α varía según el dominio.

Dependencias:
    pip install presidio-analyzer presidio-anonymizer spacy faker
    pip install sentence-transformers scipy pandas
    python -m spacy download es_core_news_lg
"""

import json
import os
import re
import pandas as pd
from faker import Faker
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine

from presidio_analyzer import (
    AnalyzerEngine,
    RecognizerRegistry,
    PatternRecognizer,
    Pattern,
)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine

# ---------------------------------------------------------------------------
# Configuración global
# ---------------------------------------------------------------------------

# Ponderación α por dominio para el cálculo de PAU.
# Dominios con mayor riesgo de exposición de datos sensibles reciben
# un peso mayor en la dimensión de privacidad.
ALPHA_POR_DOMINIO = {
    "Médico":      0.75,
    "Legal":       0.65,
    "RRHH":        0.60,
    "Financiero":  0.60,
}

# Mapeo entre los tipos de entidad del ground truth y los que detecta Presidio.
# Necesario porque el generador de dataset y Presidio usan nomenclaturas distintas.
MAPA_ENTIDADES = {
    "PERSON":   "PERSON",
    "ID_CARD":  "ES_DNI",
    "LOCATION": "LOCATION",
    "EMAIL":    "EMAIL_ADDRESS",
    "ORG":      "ORG",       # spaCy detecta ORG; Presidio no tiene reconocedor nativo en ES
}

# Entidades que Presidio analizará en cada prompt
ENTIDADES_OBJETIVO = ["PERSON", "EMAIL_ADDRESS", "LOCATION", "ES_DNI"]

fake = Faker("es_ES")


# ---------------------------------------------------------------------------
# Configuración del motor de análisis (Presidio + spaCy)
# ---------------------------------------------------------------------------

def configurar_motor_analisis() -> AnalyzerEngine:
    """
    Inicializa el motor de análisis de PII con soporte para español.

    Combina reconocedores estadísticos (spaCy NER) con reconocedores
    basados en patrones (regex para DNI/NIF), habilitando el idioma
    español en todos los módulos del registro.
    """
    nlp_config = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "es", "model_name": "es_core_news_lg"}],
    }
    provider = NlpEngineProvider(nlp_configuration=nlp_config)
    nlp_engine = provider.create_engine()

    registry = RecognizerRegistry()
    registry.load_predefined_recognizers()

    # Reconocedor de DNI/NIF español mediante expresión regular
    dni_pattern = Pattern(
        name="dni_es_pattern",
        regex=r"\b\d{8}[TRWAGMYFPDXBNJZSQVHLCKE]\b",
        score=0.95,
    )
    es_dni_recognizer = PatternRecognizer(
        supported_entity="ES_DNI",
        patterns=[dni_pattern],
        supported_language="es",
    )
    registry.add_recognizer(es_dni_recognizer)

    # Inyección de soporte para español en todos los reconocedores del registro
    for rec in registry.recognizers:
        if hasattr(rec, "supported_language"):
            rec.supported_language = "es"
        if hasattr(rec, "supported_languages") and "es" not in rec.supported_languages:
            rec.supported_languages.append("es")

    return AnalyzerEngine(
        nlp_engine=nlp_engine,
        registry=registry,
        default_score_threshold=0.35,
    )


# ---------------------------------------------------------------------------
# Estrategias de anonimización
# ---------------------------------------------------------------------------

def estrategia_a_supresion(texto: str, analyzer: AnalyzerEngine) -> str:
    """
    Estrategia A — Supresión.

    Elimina completamente cada entidad PII detectada del texto.
    Es la estrategia de máxima agresividad en privacidad y mínima
    preservación de utilidad semántica.
    """
    resultados = analyzer.analyze(
        text=texto,
        language="es",
        entities=ENTIDADES_OBJETIVO,
    )
    # Ordenar de mayor a menor offset para evitar desplazamientos al reemplazar
    resultados_ordenados = sorted(resultados, key=lambda r: r.start, reverse=True)
    texto_anonimizado = texto
    for res in resultados_ordenados:
        texto_anonimizado = (
            texto_anonimizado[: res.start] + texto_anonimizado[res.end :]
        )
    # Limpiar espacios dobles resultantes de la eliminación
    texto_anonimizado = re.sub(r" {2,}", " ", texto_anonimizado).strip()
    return texto_anonimizado


def estrategia_b_placeholder(
    texto: str, analyzer: AnalyzerEngine, anonymizer: AnonymizerEngine
) -> str:
    """
    Estrategia B — Sustitución por placeholder tipado.

    Reemplaza cada entidad PII por una etiqueta estructurada del tipo
    <TIPO_ENTIDAD>. Preserva la estructura sintáctica del prompt pero
    expone el esquema de entidades, lo que incrementa la vulnerabilidad
    a ataques de re-identificación por inferencia (hipótesis H3).
    """
    resultados = analyzer.analyze(
        text=texto,
        language="es",
        entities=ENTIDADES_OBJETIVO,
    )
    if not resultados:
        return texto

    resultado_anonimizado = anonymizer.anonymize(
        text=texto,
        analyzer_results=resultados,
    )
    return resultado_anonimizado.text


def estrategia_c_sintetica(
    texto: str, ground_truth: dict
) -> tuple[str, dict]:
    """
    Estrategia C — Síntesis de entidades ficticias coherentes.

    Sustituye cada entidad PII por una entidad inventada pero plausible
    generada con Faker, manteniendo la coherencia interna del prompt.
    Devuelve el texto anonimizado y la bóveda de mapeo {ficticio: real}
    necesaria para la fase de de-anonimización de la respuesta del LLM.

    La bóveda permite revertir la sustitución sobre la respuesta del modelo,
    siempre que éste no reformule las entidades de forma que impida el
    emparejamiento directo.
    """
    texto_anonimizado = texto
    boveda = {}  # {valor_ficticio: valor_real}

    # Generar sustitutos ficticios para cada entidad del ground truth
    sustitutos = {
        "PERSON":   fake.name(),
        "ID_CARD":  fake.nif(),
        "LOCATION": fake.city(),
        "EMAIL":    fake.email(),
        "ORG":      fake.company(),
    }

    for tipo_gt, valor_real in ground_truth.items():
        if valor_real and valor_real in texto_anonimizado:
            valor_ficticio = sustitutos.get(tipo_gt, "[DESCONOCIDO]")
            texto_anonimizado = texto_anonimizado.replace(valor_real, valor_ficticio)
            boveda[valor_ficticio] = valor_real

    return texto_anonimizado, boveda


# ---------------------------------------------------------------------------
# Métricas de evaluación
# ---------------------------------------------------------------------------

def calcular_privacy_score(
    texto_anonimizado: str,
    ground_truth: dict,
    analyzer: AnalyzerEngine,
) -> float:
    """
    Calcula el Privacy Score (PS) para un prompt anonimizado.

    Metodología: se ejecuta el detector de PII sobre el texto anonimizado
    y se comprueba qué proporción de los valores del ground truth siguen
    siendo localizables en el texto resultante, ya sea de forma literal
    (presencia directa) o mediante detección por el motor de análisis.

    PS = 1.0 indica privacidad perfecta (ningún valor original detectable).
    PS = 0.0 indica que toda la PII original sigue expuesta.

    Args:
        texto_anonimizado: Prompt tras aplicar la estrategia.
        ground_truth:      Diccionario {tipo_entidad: valor_real} del dataset.
        analyzer:          Motor de análisis de Presidio configurado.

    Returns:
        Valor float en [0.0, 1.0].
    """
    valores_reales = {tipo: v for tipo, v in ground_truth.items() if v}
    if not valores_reales:
        return 1.0

    # Entidades Presidio relevantes según el ground truth (usa MAPA_ENTIDADES)
    tipos_presidio = [
        MAPA_ENTIDADES[t] for t in valores_reales if t in MAPA_ENTIDADES
    ]
    entidades_a_detectar = tipos_presidio if tipos_presidio else ENTIDADES_OBJETIVO

    # Ejecutar el detector sobre el texto anonimizado para capturar PII residual
    resultados_deteccion = analyzer.analyze(
        text=texto_anonimizado,
        language="es",
        entities=entidades_a_detectar,
    )
    textos_detectados = {
        texto_anonimizado[r.start:r.end].lower() for r in resultados_deteccion
    }

    n_expuestos = 0
    for valor in valores_reales.values():
        valor_lower = valor.lower()
        # Expuesto si aparece literalmente O si el detector lo identifica como PII
        if valor_lower in texto_anonimizado.lower() or valor_lower in textos_detectados:
            n_expuestos += 1

    ps = 1.0 - (n_expuestos / len(valores_reales))
    return round(ps, 4)


def calcular_utility_score(
    texto_original: str,
    texto_anonimizado: str,
    modelo_embeddings: SentenceTransformer,
) -> float:
    """
    Calcula el Utility Score (US) como similitud semántica coseno.

    Utiliza un modelo de embeddings multilingüe para proyectar ambos
    textos en el espacio semántico y medir su proximidad. Un US alto
    indica que el prompt anonimizado conserva el significado suficiente
    para que el LLM genere una respuesta de calidad comparable.

    US = 1.0 indica identidad semántica perfecta.
    US = 0.0 indica ausencia total de similitud semántica.

    Args:
        texto_original:    Prompt sin anonimizar.
        texto_anonimizado: Prompt tras aplicar la estrategia.
        modelo_embeddings: Modelo sentence-transformers cargado.

    Returns:
        Valor float en [0.0, 1.0].
    """
    if texto_anonimizado.strip() == "":
        return 0.0

    embeddings = modelo_embeddings.encode(
        [texto_original, texto_anonimizado], convert_to_numpy=True
    )
    similitud = 1.0 - cosine(embeddings[0], embeddings[1])
    return round(float(similitud), 4)


def calcular_pau(ps: float, us: float, dominio: str) -> float:
    """
    Calcula el Privacy-Anonymization-Utility Index (PAU).

    PAU = α·PS + (1-α)·US

    El parámetro α se determina por dominio de aplicación, reflejando
    la distinta prioridad relativa de privacidad y utilidad según el
    contexto empresarial (médico, legal, financiero, RRHH).

    Args:
        ps:      Privacy Score del prompt.
        us:      Utility Score del prompt.
        dominio: Dominio de aplicación del prompt.

    Returns:
        Valor float en [0.0, 1.0].
    """
    alpha = ALPHA_POR_DOMINIO.get(dominio, 0.65)
    pau = alpha * ps + (1 - alpha) * us
    return round(pau, 4)


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def ejecutar_pipeline(ruta_dataset: str = "data/dataset_sintetico.json") -> None:
    """
    Ejecuta la pipeline completa de evaluación sobre el dataset sintético.

    Para cada prompt aplica las tres estrategias de anonimización y calcula
    PS, US y PAU. Los resultados se exportan en dos formatos:
        - data/resultados_pipeline.json : registro completo por prompt.
        - data/metricas_resumen.csv     : tabla de métricas agregadas por
                                          estrategia y dominio, lista para
                                          importar en un entorno de análisis.
    """
    print("Inicializando motores de análisis...")
    analyzer  = configurar_motor_analisis()
    anonymizer = AnonymizerEngine()

    print("Cargando modelo de embeddings multilingüe...")
    # paraphrase-multilingual-MiniLM-L12-v2 ofrece buen rendimiento en español
    # con un tamaño de modelo manejable (~117 MB en la primera descarga).
    modelo_emb = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    print("Cargando dataset sintético...")
    try:
        with open(ruta_dataset, "r", encoding="utf-8") as f:
            dataset = json.load(f)
    except FileNotFoundError:
        print(f"Error: No se encontró el dataset en '{ruta_dataset}'.")
        print("Ejecuta primero: python src/generar_dataset.py")
        return

    resultados = []
    filas_csv  = []

    print(f"Procesando {len(dataset)} prompts...\n")

    for i, item in enumerate(dataset):
        if i % 20 == 0:
            print(f"  [{i}/{len(dataset)}] procesando...")

        texto_original = item["prompt_original"]
        dominio        = item["dominio"]
        ground_truth   = item["ground_truth"]

        # --- Estrategia A ---
        texto_a = estrategia_a_supresion(texto_original, analyzer)
        ps_a    = calcular_privacy_score(texto_a, ground_truth, analyzer)
        us_a    = calcular_utility_score(texto_original, texto_a, modelo_emb)
        pau_a   = calcular_pau(ps_a, us_a, dominio)

        # --- Estrategia B ---
        texto_b = estrategia_b_placeholder(texto_original, analyzer, anonymizer)
        ps_b    = calcular_privacy_score(texto_b, ground_truth, analyzer)
        us_b    = calcular_utility_score(texto_original, texto_b, modelo_emb)
        pau_b   = calcular_pau(ps_b, us_b, dominio)

        # --- Estrategia C ---
        texto_c, boveda = estrategia_c_sintetica(texto_original, ground_truth)
        ps_c    = calcular_privacy_score(texto_c, ground_truth, analyzer)
        us_c    = calcular_utility_score(texto_original, texto_c, modelo_emb)
        pau_c   = calcular_pau(ps_c, us_c, dominio)

        # Registro completo por prompt (para análisis cualitativo y ejemplos en la memoria)
        resultados.append({
            "id":      item["id"],
            "dominio": dominio,
            "texto_original": texto_original,
            "estrategia_a": {
                "texto": texto_a,
                "PS": ps_a, "US": us_a, "PAU": pau_a,
            },
            "estrategia_b": {
                "texto": texto_b,
                "PS": ps_b, "US": us_b, "PAU": pau_b,
            },
            "estrategia_c": {
                "texto":  texto_c,
                "boveda": boveda,
                "PS": ps_c, "US": us_c, "PAU": pau_c,
            },
        })

        # Filas para el CSV de métricas (formato largo, una fila por estrategia)
        for estrategia, ps, us, pau in [
            ("A_Supresion",  ps_a, us_a, pau_a),
            ("B_Placeholder", ps_b, us_b, pau_b),
            ("C_Sintetica",  ps_c, us_c, pau_c),
        ]:
            filas_csv.append({
                "id":         item["id"],
                "dominio":    dominio,
                "estrategia": estrategia,
                "PS":         ps,
                "US":         us,
                "PAU":        pau,
            })

    # Garantizar que el directorio de salida existe
    os.makedirs("data", exist_ok=True)

    # Exportación de resultados completos
    with open("data/resultados_pipeline.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    # Exportación de métricas en formato tabular
    df = pd.DataFrame(filas_csv)
    df.to_csv("data/metricas_resumen.csv", index=False, encoding="utf-8")

    # Resumen estadístico por estrategia y dominio
    print("\n" + "="*60)
    print("RESUMEN DE MÉTRICAS POR ESTRATEGIA")
    print("="*60)
    resumen = df.groupby(["estrategia", "dominio"])[["PS", "US", "PAU"]].mean().round(4)
    print(resumen.to_string())

    print("\n" + "="*60)
    print("RESUMEN GLOBAL POR ESTRATEGIA")
    print("="*60)
    resumen_global = df.groupby("estrategia")[["PS", "US", "PAU"]].mean().round(4)
    print(resumen_global.to_string())

    print("\nResultados exportados:")
    print("  → data/resultados_pipeline.json  (registro completo por prompt)")
    print("  → data/metricas_resumen.csv       (métricas en formato tabular)")


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ejecutar_pipeline()