"""
Validación del Pipeline de Detección de PII
=============================================
Calcula precisión, recall y F1 del motor de detección (Presidio + spaCy)
frente al ground truth anotado del corpus sintético, desagregado por
dominio y por tipo de entidad.

Esta validación es necesaria porque las Estrategias A y B dependen
directamente de la calidad de la detección automática, mientras que la
Estrategia C opera sobre el ground truth y es inmune a estos errores.
Cuantificar el rendimiento del detector permite sustentar empíricamente
la afirmación, hecha en la discusión de resultados, de que los valores
de Privacy Score inferiores a 1,0 en A y B reflejan fallos de detección
del pipeline y no limitaciones de las estrategias en sí.

Metodología de evaluación:
    Para cada prompt se comprueba, entidad a entidad del ground truth,
    si el valor real aparece literalmente dentro de alguno de los spans
    detectados por Presidio sobre ese mismo prompt. Se contabilizan:
        - Verdaderos positivos (TP): entidades del ground truth
          correctamente localizadas por el detector.
        - Falsos negativos (FN): entidades del ground truth no detectadas.
        - Falsos positivos (FP): spans detectados por Presidio que no
          corresponden a ninguna entidad real del ground truth.

    A partir de estos conteos se calculan precisión, recall y F1 por
    dominio y, de forma global, por tipo de entidad (PERSON, ID_CARD,
    LOCATION, EMAIL, ORG).

Requisitos:
    Ejecutar después de pipeline_tfm.py, que genera resultados_pipeline.json
    con las entidades detectadas y el ground truth de cada prompt. Si ese
    archivo no incluye las entidades detectadas por Presidio de forma
    explícita, el script las recalcula ejecutando de nuevo el detector
    sobre dataset_sintetico.json.

Uso:
    python src/validar_detector.py
"""

import json
import os
import pandas as pd

from presidio_analyzer import (
    AnalyzerEngine,
    RecognizerRegistry,
    PatternRecognizer,
    Pattern,
)
from presidio_analyzer.nlp_engine import NlpEngineProvider


# ---------------------------------------------------------------------------
# Configuración del motor de análisis (idéntica a pipeline_tfm.py)
# ---------------------------------------------------------------------------

ENTIDADES_OBJETIVO = ["PERSON", "EMAIL_ADDRESS", "LOCATION", "ES_DNI"]

# Mapeo entre los tipos de entidad del ground truth y los que detecta Presidio.
MAPA_ENTIDADES = {
    "PERSON":   "PERSON",
    "ID_CARD":  "ES_DNI",
    "LOCATION": "LOCATION",
    "EMAIL":    "EMAIL_ADDRESS",
    "ORG":      "ORG",  # Presidio no tiene reconocedor nativo en español para ORG
}


def configurar_motor_analisis() -> AnalyzerEngine:
    """
    Reconstruye el motor de detección exactamente como en pipeline_tfm.py,
    para garantizar que la validación se realiza sobre el mismo detector
    que generó los resultados del experimento principal.
    """
    nlp_config = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "es", "model_name": "es_core_news_lg"}],
    }
    provider = NlpEngineProvider(nlp_configuration=nlp_config)
    nlp_engine = provider.create_engine()

    registry = RecognizerRegistry()
    registry.load_predefined_recognizers()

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
# Evaluación TP / FP / FN por prompt
# ---------------------------------------------------------------------------

def evaluar_deteccion_prompt(
    texto: str,
    ground_truth: dict,
    analyzer: AnalyzerEngine,
) -> dict:
    """
    Compara las entidades detectadas por Presidio sobre un prompt con el
    ground truth de ese prompt, y clasifica cada entidad real en
    verdadero positivo o falso negativo, y cada span detectado sin
    correspondencia en el ground truth como falso positivo.

    Args:
        texto:        Prompt original (sin anonimizar).
        ground_truth: Diccionario {tipo_entidad: valor_real} del prompt.
        analyzer:     Motor de análisis de Presidio configurado.

    Returns:
        Diccionario con listas de TP, FP y FN, cada una con el tipo de
        entidad y el valor implicado, para poder desagregar después por
        dominio y por tipo.
    """
    resultados = analyzer.analyze(
        text=texto,
        language="es",
        entities=ENTIDADES_OBJETIVO,
    )
    spans_detectados = [texto[r.start:r.end].lower() for r in resultados]
    tipos_detectados = [r.entity_type for r in resultados]

    tp, fn = [], []
    spans_emparejados = set()

    for tipo_gt, valor_real in ground_truth.items():
        if not valor_real:
            continue

        # Solo se evalúa la entidad si realmente aparece en el texto original.
        # El generador del corpus produce las cinco entidades para cada
        # prompt, pero cada plantilla de dominio solo incorpora cuatro de
        # ellas en el texto; la quinta queda registrada en el ground truth
        # sin llegar a formar parte del prompt. Evaluarla como si debiera
        # detectarse introduciría falsos negativos artificiales, ajenos al
        # rendimiento real del detector.
        if valor_real.lower() not in texto.lower():
            continue

        valor_lower = valor_real.lower()

        encontrado = False
        for idx, span in enumerate(spans_detectados):
            if idx in spans_emparejados:
                continue
            # Coincidencia por subcadena en cualquier dirección, tolerando
            # que el span detectado sea más corto o más largo que el valor real
            if valor_lower in span or span in valor_lower:
                encontrado = True
                spans_emparejados.add(idx)
                break

        if encontrado:
            tp.append({"tipo": tipo_gt, "valor": valor_real})
        else:
            fn.append({"tipo": tipo_gt, "valor": valor_real})

    fp = [
        {"tipo": tipos_detectados[idx], "valor": spans_detectados[idx]}
        for idx in range(len(spans_detectados))
        if idx not in spans_emparejados
    ]

    return {"tp": tp, "fp": fp, "fn": fn}


# ---------------------------------------------------------------------------
# Cálculo de métricas agregadas
# ---------------------------------------------------------------------------

def calcular_metricas(n_tp: int, n_fp: int, n_fn: int) -> dict:
    """
    Calcula precisión, recall y F1 a partir de los conteos de verdaderos
    positivos, falsos positivos y falsos negativos, manejando el caso
    de denominadores nulos.
    """
    precision = n_tp / (n_tp + n_fp) if (n_tp + n_fp) > 0 else 0.0
    recall = n_tp / (n_tp + n_fn) if (n_tp + n_fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "n_tp": n_tp,
        "n_fp": n_fp,
        "n_fn": n_fn,
    }


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def ejecutar_validacion(
    ruta_dataset: str = "data/dataset_sintetico.json",
) -> None:
    """
    Ejecuta la validación completa del detector sobre el corpus sintético,
    calculando precisión, recall y F1 globales, por dominio y por tipo
    de entidad, y exportando los resultados en formato JSON y CSV.
    """
    print("Inicializando motor de análisis...")
    analyzer = configurar_motor_analisis()

    print("Cargando dataset sintético...")
    try:
        with open(ruta_dataset, "r", encoding="utf-8") as f:
            dataset = json.load(f)
    except FileNotFoundError:
        print(f"Error: no se encontró '{ruta_dataset}'.")
        print("Ejecuta primero generar_dataset.py.")
        return

    print(f"Evaluando detección sobre {len(dataset)} prompts...\n")

    filas_por_dominio = []   # TP/FP/FN acumulados por dominio
    filas_por_tipo = []      # TP/FN acumulados por tipo de entidad (global)
    detalle_prompts = []     # registro completo por prompt, para inspección

    for i, item in enumerate(dataset):
        if i % 40 == 0:
            print(f"  [{i}/{len(dataset)}] procesando...")

        texto = item["prompt_original"]
        dominio = item["dominio"]
        ground_truth = item["ground_truth"]

        resultado = evaluar_deteccion_prompt(texto, ground_truth, analyzer)

        detalle_prompts.append({
            "id": item["id"],
            "dominio": dominio,
            **resultado,
        })

        filas_por_dominio.append({
            "dominio": dominio,
            "n_tp": len(resultado["tp"]),
            "n_fp": len(resultado["fp"]),
            "n_fn": len(resultado["fn"]),
        })

        for entrada in resultado["tp"]:
            filas_por_tipo.append({"tipo": entrada["tipo"], "resultado": "tp"})
        for entrada in resultado["fn"]:
            filas_por_tipo.append({"tipo": entrada["tipo"], "resultado": "fn"})

    # -----------------------------------------------------------------------
    # Agregación por dominio
    # -----------------------------------------------------------------------
    df_dominio = pd.DataFrame(filas_por_dominio)
    resumen_dominio = []
    for dominio in sorted(df_dominio["dominio"].unique()):
        sub = df_dominio[df_dominio["dominio"] == dominio]
        metricas = calcular_metricas(
            sub["n_tp"].sum(), sub["n_fp"].sum(), sub["n_fn"].sum()
        )
        metricas["dominio"] = dominio
        resumen_dominio.append(metricas)

    # Fila global (todos los dominios agregados)
    metricas_global = calcular_metricas(
        df_dominio["n_tp"].sum(), df_dominio["n_fp"].sum(), df_dominio["n_fn"].sum()
    )
    metricas_global["dominio"] = "GLOBAL"
    resumen_dominio.append(metricas_global)

    df_resumen_dominio = pd.DataFrame(resumen_dominio)[
        ["dominio", "precision", "recall", "f1", "n_tp", "n_fp", "n_fn"]
    ]

    # -----------------------------------------------------------------------
    # Agregación por tipo de entidad (recall; la precisión por tipo
    # requeriría atribuir cada FP a un tipo de ground truth, lo cual no
    # es directamente aplicable porque un FP no tiene, por definición,
    # entidad real asociada; se reporta por tanto recall por tipo, que es
    # la métrica más informativa para decidir qué tipos de PII penalizan
    # más la fiabilidad de las estrategias A y B)
    # -----------------------------------------------------------------------
    df_tipo = pd.DataFrame(filas_por_tipo)
    resumen_tipo = []
    for tipo in sorted(df_tipo["tipo"].unique()):
        sub = df_tipo[df_tipo["tipo"] == tipo]
        n_tp = (sub["resultado"] == "tp").sum()
        n_fn = (sub["resultado"] == "fn").sum()
        recall = n_tp / (n_tp + n_fn) if (n_tp + n_fn) > 0 else 0.0
        resumen_tipo.append({
            "tipo_entidad": tipo,
            "recall": round(recall, 4),
            "n_tp": int(n_tp),
            "n_fn": int(n_fn),
        })
    df_resumen_tipo = pd.DataFrame(resumen_tipo)

    # -----------------------------------------------------------------------
    # Salida por consola
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("VALIDACIÓN DEL DETECTOR — PRECISIÓN, RECALL Y F1 POR DOMINIO")
    print("=" * 60)
    print(df_resumen_dominio.to_string(index=False))

    print("\n" + "=" * 60)
    print("RECALL POR TIPO DE ENTIDAD (GLOBAL)")
    print("=" * 60)
    print(df_resumen_tipo.to_string(index=False))

    # -----------------------------------------------------------------------
    # Exportación
    # -----------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)

    df_resumen_dominio.to_csv(
        "data/validacion_detector_por_dominio.csv", index=False, encoding="utf-8"
    )
    df_resumen_tipo.to_csv(
        "data/validacion_detector_por_tipo.csv", index=False, encoding="utf-8"
    )
    with open("data/validacion_detector_detalle.json", "w", encoding="utf-8") as f:
        json.dump(detalle_prompts, f, ensure_ascii=False, indent=2)

    print("\nResultados exportados:")
    print("  → data/validacion_detector_por_dominio.csv")
    print("  → data/validacion_detector_por_tipo.csv")
    print("  → data/validacion_detector_detalle.json")


if __name__ == "__main__":
    ejecutar_validacion()