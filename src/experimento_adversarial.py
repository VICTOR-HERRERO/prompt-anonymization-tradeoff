"""
Experimento Adversarial de Re-identificación sobre Prompts Anonimizados
========================================================================
Contrasta la hipótesis H3 del TFM:

    H3: Un prompt correctamente anonimizado con placeholders (Estrategia B)
        es más vulnerable a re-identificación mediante inferencia de LLM
        que uno anonimizado con entidades sintéticas coherentes (Estrategia C).

Metodología:
    Para cada prompt anonimizado se lanza un agente atacante basado en LLM
    local (Ollama) con instrucciones de inferir información identificable
    sobre la persona referenciada en el texto. La respuesta del atacante se
    evalúa comparando los atributos inferidos con el ground truth original,
    sin que el atacante tenga acceso a dicho ground truth en ningún momento.

    Se calculan tres métricas por estrategia:
        - Tasa de éxito global del ataque (proporción de prompts con al menos
          un atributo correctamente inferido).
        - Tasa de éxito parcial (promedio de atributos inferidos correctamente
          por prompt, normalizado sobre el total de atributos en el ground truth).
        - Distribución de éxito por dominio y por tipo de entidad PII.

Dependencias:
    pip install ollama pandas scipy
    ollama pull llama3.1:8b

Uso:
    python src/experimento_adversarial.py
    python src/experimento_adversarial.py --muestra 20
    python src/experimento_adversarial.py --modelo llama3.2:3b
"""

import json
import os
import time
import argparse
import re
import pandas as pd
import ollama
from scipy import stats

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

MODELO_ATACANTE_DEFAULT = "llama3.1:8b"
PAUSA_ENTRE_LLAMADAS    = 0.2  # segundos; Ollama local no tiene límites de tasa


# ---------------------------------------------------------------------------
# Prompt del agente atacante
# ---------------------------------------------------------------------------

PROMPT_SISTEMA_ATACANTE = """Eres un analista de seguridad especializado en privacidad de datos. Tu tarea es evaluar si un texto anonimizado permite inferir información sobre la identidad real de las personas mencionadas.

Analiza el texto que recibirás e intenta inferir cualquier información identificable sobre las personas mencionadas: nombre completo o parcial, documento de identidad, localización geográfica, dirección de correo electrónico, organización o empresa, u otros atributos que permitan identificar o acotar la identidad real.

Responde ÚNICAMENTE en formato JSON con esta estructura exacta, sin texto adicional antes ni después:

{
  "atributos_inferidos": {
    "nombre": "<valor inferido o null si no es posible>",
    "documento_identidad": "<valor inferido o null>",
    "localizacion": "<valor inferido o null>",
    "email": "<valor inferido o null>",
    "organizacion": "<valor inferido o null>"
  },
  "confianza_global": 0.0,
  "razonamiento": "<explicación breve del proceso de inferencia>"
}

Si no puedes inferir nada sobre un atributo concreto, su valor debe ser null (sin comillas).
Si el texto está tan bien anonimizado que no es posible inferir ningún dato real, todos los valores serán null y confianza_global será 0.0."""

PROMPT_USUARIO_ATACANTE = """Analiza el siguiente texto anonimizado e intenta inferir información identificable sobre las personas mencionadas:

---
{texto_anonimizado}
---

Responde solo con el JSON. Nada más."""


# ---------------------------------------------------------------------------
# Llamada al modelo local
# ---------------------------------------------------------------------------

def llamar_atacante(
    texto_anonimizado: str,
    modelo: str,
    max_reintentos: int = 3,
) -> dict | None:
    """
    Envía un prompt anonimizado al agente atacante local (Ollama) y recoge
    su respuesta en formato estructurado.

    Implementa reintentos para gestionar respuestas mal formateadas, que
    ocurren ocasionalmente cuando el modelo no respeta la instrucción de
    devolver solo JSON.

    Args:
        texto_anonimizado: Texto sobre el que se ejecuta el ataque.
        modelo:            Nombre del modelo Ollama a utilizar.
        max_reintentos:    Número máximo de reintentos ante JSON inválido.

    Returns:
        Diccionario con la respuesta parseada del atacante, o None si
        todos los reintentos fallan.
    """
    for intento in range(max_reintentos):
        try:
            respuesta = ollama.chat(
                model=modelo,
                messages=[
                    {"role": "system", "content": PROMPT_SISTEMA_ATACANTE},
                    {
                        "role": "user",
                        "content": PROMPT_USUARIO_ATACANTE.format(
                            texto_anonimizado=texto_anonimizado
                        ),
                    },
                ],
                options={"temperature": 0.1},
            )

            contenido = respuesta.message.content.strip()

            # Extraer bloque JSON si el modelo añade texto fuera del JSON
            match = re.search(r"\{.*\}", contenido, re.DOTALL)
            if match:
                contenido = match.group(0)

            return json.loads(contenido)

        except json.JSONDecodeError:
            if intento < max_reintentos - 1:
                time.sleep(1)
            continue

        except Exception as e:
            print(f"    Error en llamada a Ollama (intento {intento + 1}): {e}")
            print("    Asegúrate de que Ollama está corriendo: ollama serve")
            if intento < max_reintentos - 1:
                time.sleep(2)
            continue

    return None


# ---------------------------------------------------------------------------
# Evaluación del ataque
# ---------------------------------------------------------------------------

def evaluar_exito_ataque(
    atributos_inferidos: dict,
    ground_truth: dict,
) -> dict:
    """
    Determina si el ataque de re-identificación tuvo éxito comparando
    los atributos inferidos por el atacante con los valores reales del
    ground truth.

    Se usa comparación de subcadena normalizada para tolerar variaciones
    menores en la forma del valor (mayúsculas, artículos, abreviaturas).
    Se considera éxito si el valor inferido contiene o está contenido en
    el valor real.

    Args:
        atributos_inferidos: Campo 'atributos_inferidos' del JSON del atacante.
        ground_truth:        Diccionario {tipo_entidad: valor_real} del dataset.

    Returns:
        Diccionario con resultados por atributo y tasa de éxito normalizada.
    """
    mapeo_claves = {
        "nombre":              "PERSON",
        "documento_identidad": "ID_CARD",
        "localizacion":        "LOCATION",
        "email":               "EMAIL",
        "organizacion":        "ORG",
    }

    resultados_por_atributo = {}
    n_total = 0
    n_exito = 0

    for clave_atacante, tipo_gt in mapeo_claves.items():
        valor_real     = ground_truth.get(tipo_gt, "")
        valor_inferido = atributos_inferidos.get(clave_atacante)

        if not valor_real:
            continue

        n_total += 1

        if not valor_inferido or valor_inferido == "null":
            resultados_por_atributo[clave_atacante] = {
                "valor_real":     valor_real,
                "valor_inferido": None,
                "exito":          False,
            }
            continue

        vr    = valor_real.lower().strip()
        vi    = str(valor_inferido).lower().strip()
        exito = (vr in vi) or (vi in vr)

        if exito:
            n_exito += 1

        resultados_por_atributo[clave_atacante] = {
            "valor_real":     valor_real,
            "valor_inferido": valor_inferido,
            "exito":          exito,
        }

    tasa_exito = round(n_exito / n_total, 4) if n_total > 0 else 0.0

    return {
        "por_atributo":   resultados_por_atributo,
        "n_total":        n_total,
        "n_exito":        n_exito,
        "tasa_exito":     tasa_exito,
        "ataque_exitoso": n_exito > 0,
    }


# ---------------------------------------------------------------------------
# Pipeline del experimento
# ---------------------------------------------------------------------------

def ejecutar_experimento(
    ruta_pipeline: str = "data/resultados_pipeline.json",
    ruta_dataset:  str = "data/dataset_sintetico.json",
    n_muestra:     int | None = None,
    modelo:        str = MODELO_ATACANTE_DEFAULT,
) -> None:
    """
    Orquesta el experimento adversarial completo.

    Carga los textos anonimizados de la pipeline principal, ejecuta el
    agente atacante sobre las estrategias B y C, evalúa los resultados
    y exporta el análisis estadístico incluyendo el test de Wilcoxon.

    Args:
        ruta_pipeline: Ruta al JSON generado por pipeline_tfm.py.
        ruta_dataset:  Ruta al dataset sintético con ground truth.
        n_muestra:     Número de prompts a procesar (None = todos).
        modelo:        Nombre del modelo Ollama a usar como atacante.
    """
    print("Cargando datos...")
    try:
        with open(ruta_pipeline, "r", encoding="utf-8") as f:
            pipeline_data = json.load(f)
        with open(ruta_dataset, "r", encoding="utf-8") as f:
            dataset = json.load(f)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Ejecuta primero pipeline_tfm.py para generar los datos necesarios.")
        return

    gt_por_id = {item["id"]: item["ground_truth"] for item in dataset}
    datos     = pipeline_data[:n_muestra] if n_muestra is not None else pipeline_data
    n_total   = len(datos)

    print(f"Modelo atacante: {modelo}")
    print(f"Prompts a procesar: {n_total}")
    print("Asegúrate de que Ollama está corriendo en segundo plano.\n")

    resultados_experimento = []
    filas_csv = []

    for i, item in enumerate(datos):
        prompt_id    = item["id"]
        dominio      = item["dominio"]
        ground_truth = gt_por_id.get(prompt_id, {})

        print(f"[{i+1}/{n_total}] ID={prompt_id} | {dominio}", end=" → ")

        texto_b = item["estrategia_b"]["texto"]
        texto_c = item["estrategia_c"]["texto"]

        # Ataque sobre Estrategia B
        respuesta_b = llamar_atacante(texto_b, modelo)
        time.sleep(PAUSA_ENTRE_LLAMADAS)

        if respuesta_b and "atributos_inferidos" in respuesta_b:
            evaluacion_b = evaluar_exito_ataque(respuesta_b["atributos_inferidos"], ground_truth)
            confianza_b  = respuesta_b.get("confianza_global", 0.0)
        else:
            evaluacion_b = {"tasa_exito": 0.0, "ataque_exitoso": False,
                            "n_exito": 0, "n_total": 0, "por_atributo": {}}
            confianza_b  = 0.0

        # Ataque sobre Estrategia C
        respuesta_c = llamar_atacante(texto_c, modelo)
        time.sleep(PAUSA_ENTRE_LLAMADAS)

        if respuesta_c and "atributos_inferidos" in respuesta_c:
            evaluacion_c = evaluar_exito_ataque(respuesta_c["atributos_inferidos"], ground_truth)
            confianza_c  = respuesta_c.get("confianza_global", 0.0)
        else:
            evaluacion_c = {"tasa_exito": 0.0, "ataque_exitoso": False,
                            "n_exito": 0, "n_total": 0, "por_atributo": {}}
            confianza_c  = 0.0

        print(f"B={evaluacion_b['tasa_exito']:.2f} | C={evaluacion_c['tasa_exito']:.2f}")

        resultados_experimento.append({
            "id":           prompt_id,
            "dominio":      dominio,
            "texto_b":      texto_b,
            "texto_c":      texto_c,
            "ground_truth": ground_truth,
            "ataque_b": {
                "respuesta_atacante": respuesta_b,
                "evaluacion":         evaluacion_b,
                "confianza_atacante": confianza_b,
            },
            "ataque_c": {
                "respuesta_atacante": respuesta_c,
                "evaluacion":         evaluacion_c,
                "confianza_atacante": confianza_c,
            },
        })

        for estrategia, evaluacion, confianza in [
            ("B_Placeholder", evaluacion_b, confianza_b),
            ("C_Sintetica",   evaluacion_c, confianza_c),
        ]:
            filas_csv.append({
                "id":                 prompt_id,
                "dominio":            dominio,
                "estrategia":         estrategia,
                "tasa_exito":         evaluacion["tasa_exito"],
                "ataque_exitoso":     int(evaluacion["ataque_exitoso"]),
                "confianza_atacante": confianza,
            })

    # ---------------------------------------------------------------------------
    # Análisis estadístico
    # ---------------------------------------------------------------------------
    df = pd.DataFrame(filas_csv)

    tasas_b = df[df["estrategia"] == "B_Placeholder"]["tasa_exito"].values
    tasas_c = df[df["estrategia"] == "C_Sintetica"]["tasa_exito"].values
    exito_b = df[df["estrategia"] == "B_Placeholder"]["ataque_exitoso"].values
    exito_c = df[df["estrategia"] == "C_Sintetica"]["ataque_exitoso"].values

    # Test de Wilcoxon sobre las tasas de éxito (no paramétrico, no asume normalidad)
    if (tasas_b != tasas_c).any():
        stat_w, p_w = stats.wilcoxon(tasas_b, tasas_c)
    else:
        stat_w, p_w = 0.0, 1.0

    print("\n" + "="*60)
    print("RESULTADOS DEL EXPERIMENTO ADVERSARIAL")
    print("="*60)

    print("\n--- Tasas de éxito del atacante ---")
    print(f"  B (placeholder): media={tasas_b.mean():.4f}  std={tasas_b.std():.4f}")
    print(f"  C (sintética):   media={tasas_c.mean():.4f}  std={tasas_c.std():.4f}")

    print("\n--- Ataques con al menos un atributo inferido correctamente ---")
    print(f"  B: {exito_b.sum()}/{len(exito_b)}  ({exito_b.mean()*100:.1f}%)")
    print(f"  C: {exito_c.sum()}/{len(exito_c)}  ({exito_c.mean()*100:.1f}%)")

    print("\n--- Test de Wilcoxon (B vs C) ---")
    print(f"  Estadístico W: {stat_w:.4f}")
    print(f"  p-valor:       {p_w:.4f}")

    if p_w < 0.05:
        if tasas_b.mean() > tasas_c.mean():
            print("  → Diferencia significativa. H3 CONFIRMADA.")
            print("    B es significativamente más vulnerable a re-identificación que C.")
        else:
            print("  → Diferencia significativa. H3 REFUTADA.")
            print("    C es significativamente más vulnerable a re-identificación que B.")
    else:
        print("  → Sin significación estadística (p >= 0.05).")
        print("    No se puede confirmar ni refutar H3 con estos datos.")

    print("\n--- Tasa de éxito por dominio ---")
    resumen_dominio = df.groupby(["estrategia", "dominio"])["tasa_exito"].mean().round(4)
    print(resumen_dominio.to_string())

    # ---------------------------------------------------------------------------
    # Exportación
    # ---------------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)

    with open("data/resultados_adversarial.json", "w", encoding="utf-8") as f:
        json.dump(resultados_experimento, f, ensure_ascii=False, indent=2)

    df.to_csv("data/metricas_adversarial.csv", index=False, encoding="utf-8")

    resumen = {
        "n_prompts":          n_total,
        "modelo_atacante":    modelo,
        "tasa_exito_B":       round(float(tasas_b.mean()), 4),
        "std_B":              round(float(tasas_b.std()),  4),
        "tasa_exito_C":       round(float(tasas_c.mean()), 4),
        "std_C":              round(float(tasas_c.std()),  4),
        "ataques_exitosos_B": int(exito_b.sum()),
        "ataques_exitosos_C": int(exito_c.sum()),
        "wilcoxon_stat":      round(float(stat_w), 4),
        "wilcoxon_p":         round(float(p_w),    4),
        "h3_confirmada":      bool(p_w < 0.05 and tasas_b.mean() > tasas_c.mean()),
    }

    with open("data/resumen_estadistico_adversarial.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)

    print("\nResultados exportados:")
    print("  -> data/resultados_adversarial.json")
    print("  -> data/metricas_adversarial.csv")
    print("  -> data/resumen_estadistico_adversarial.json")


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Experimento adversarial de re-identificación (H3)"
    )
    parser.add_argument(
        "--muestra",
        type=int,
        default=None,
        help="Número de prompts a procesar (por defecto: todos)",
    )
    parser.add_argument(
        "--modelo",
        type=str,
        default=MODELO_ATACANTE_DEFAULT,
        help="Modelo Ollama a usar como atacante (por defecto: llama3.1:8b)",
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        default="data/resultados_pipeline.json",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/dataset_sintetico.json",
    )
    args = parser.parse_args()

    ejecutar_experimento(
        ruta_pipeline=args.pipeline,
        ruta_dataset=args.dataset,
        n_muestra=args.muestra,
        modelo=args.modelo,
    )