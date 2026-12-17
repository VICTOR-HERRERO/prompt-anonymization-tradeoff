import json
from presidio_analyzer import (
    AnalyzerEngine, 
    RecognizerRegistry, 
    PatternRecognizer, 
    Pattern
)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine

def configurar_motor_analisis():
    """
    Configura el motor de Microsoft Presidio para el procesamiento de PII en español,
    gestionando la compatibilidad de atributos entre diferentes tipos de reconocedores.
    """
    
    # 1. Configuración del motor NLP (spaCy)
    nlp_config = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "es", "model_name": "es_core_news_lg"}],
    }
    
    provider = NlpEngineProvider(nlp_configuration=nlp_config)
    nlp_engine = provider.create_engine()

    # 2. Gestión del Registro de Reconocedores
    registry = RecognizerRegistry()
    registry.load_predefined_recognizers()
    
    # 3. Implementación del reconocedor de DNI (NIF)
    dni_pattern = Pattern(
        name="dni_es_pattern", 
        regex=r"\b\d{8}[TRWAGMYFPDXBNJZSQVHLCKE]\b", 
        score=0.95
    )
    
    es_dni_recognizer = PatternRecognizer(
        supported_entity="ES_DNI", 
        patterns=[dni_pattern],
        supported_language="es"
    )
    registry.add_recognizer(es_dni_recognizer)
    
    # 4. Inyección de soporte para español (Solución al AttributeError)
    # Iteramos por cada reconocedor y actualizamos tanto el atributo singular como el plural
    for rec in registry.recognizers:
        # Actualizar atributo singular si existe
        if hasattr(rec, "supported_language"):
            rec.supported_language = "es"
        
        # Actualizar lista plural si existe
        if hasattr(rec, "supported_languages"):
            if "es" not in rec.supported_languages:
                rec.supported_languages.append("es")

    # 5. Inicialización del AnalyzerEngine
    analyzer = AnalyzerEngine(
        nlp_engine=nlp_engine, 
        registry=registry,
        default_score_threshold=0.35
    )
    
    return analyzer

def ejecutar_pipeline_anonimizacion():
    """
    Flujo principal de ejecución: Carga, Detección y Anonimización.
    """
    analyzer = configurar_motor_analisis()
    anonymizer = AnonymizerEngine()

    try:
        with open('data/dataset_sintetico.json', 'r', encoding='utf-8') as f:
            datasets = json.load(f)
    except FileNotFoundError:
        print("Error: No se encontró 'data/dataset_sintetico.json'.")
        return

    # Selección de la primera entrada
    texto_input = datasets[0]['prompt_original']
    print(f"--- Texto Original ---\n{texto_input}\n")

    # Entidades a detectar
    entidades_objetivo = ["PERSON", "EMAIL_ADDRESS", "LOCATION", "ES_DNI"]

    # Ejecución del análisis
    analysis_results = analyzer.analyze(
        text=texto_input, 
        language='es', 
        entities=entidades_objetivo
    )

    print("--- Entidades Identificadas ---")
    if not analysis_results:
        print("No se detectaron entidades.")
    else:
        for res in analysis_results:
            print(f"Tipo: {res.entity_type:<15} | Confianza: {res.score:.4f}")

    # Aplicación de la anonimización
    anonymized_output = anonymizer.anonymize(
        text=texto_input, 
        analyzer_results=analysis_results
    )

    print(f"\n--- Texto Anonimizado ---\n{anonymized_output.text}")

if __name__ == "__main__":
    ejecutar_pipeline_anonimizacion()