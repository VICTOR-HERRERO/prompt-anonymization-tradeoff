import spacy
import pandas as pd
import json
import torch

# 1. Forzar uso de GPU si está disponible
try:
    spacy.prefer_gpu()
    print("Usando la RTX 3050 para procesar...")
except:
    print("GPU no disponible, usando CPU.")

# 2. Cargar el modelo grande de español
# Si da error aquí, ejecutar en la terminal: python -m spacy download es_core_news_lg
nlp = spacy.load("es_core_news_lg")

def procesar_anonimizacion():
    # Cargar el dataset generado
    with open('data/dataset_sintetico.json', 'r', encoding='utf-8') as f:
        datasets = json.load(f)
    
    resultados = []

    print(f"Analizando {len(datasets)} textos...")

    for item in datasets:
        texto = item['prompt_original']
        doc = nlp(texto)
        
        # Extraer lo que la IA detecta
        entidades_detectadas = []
        for ent in doc.ents:
            entidades_detectadas.append({
                "texto": ent.text,
                "etiqueta": ent.label_
            })
        
        # Guardar la comparación
        resultados.append({
            "id": item['id'],
            "original": texto,
            "esperado": item['ground_truth'],
            "detectado": entidades_detectadas
        })

    # Guardar resultados para analizar fallos
    with open('data/resultados_deteccion.json', 'w', encoding='utf-8') as f:
        json.dump(resultados, f, ensure_ascii=False, indent=4)
    
    print("Análisis completado. Resultados en 'data/resultados_deteccion.json'")

if __name__ == "__main__":
    procesar_anonimizacion()