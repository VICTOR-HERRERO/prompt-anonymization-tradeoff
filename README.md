# Anonimización de prompts para LLMs: trade-off privacidad-utilidad y análisis adversarial

Código, datos y figuras del Trabajo Fin de Máster (Máster en Ciberseguridad) *Anonimización de prompts para LLMs: evaluación del trade-off privacidad-utilidad con análisis adversarial*.

## Objetivo

Cuando una organización envía prompts con datos personales a un LLM externo, está tratando esos datos (RGPD, art. 4, 5.1.c y 32). Este trabajo compara tres estrategias para anonimizar los prompts antes de enviarlos y mide cuánta privacidad ganan y cuánta utilidad pierden, según el dominio del texto:

| Estrategia | Qué hace | Ejemplo |
|---|---|---|
| **A · Supresión** | Elimina la entidad detectada | `Consulta urgente para (DNI: ).` |
| **B · Marcadores tipados** | Sustituye por un placeholder (lo que hace Presidio por defecto) | `Consulta urgente para <PERSON> (DNI: <ES_DNI>).` |
| **C · Síntesis ficticia** | Sustituye por una entidad inventada pero plausible (Faker) y guarda una bóveda `{ficticio: real}` para revertir la respuesta | `Consulta urgente para Lucía Ortega Vidal (DNI: 48213907K).` |

El detector es un pipeline híbrido: **Microsoft Presidio** con **spaCy `es_core_news_lg`** y un reconocedor por expresión regular para DNI/NIF español.

### Métricas

- **Privacy Score (PS):** proporción de valores reales del ground truth que ya no aparecen en el texto anonimizado, ni de forma literal ni detectados por el motor.
- **Utility Score (US):** similitud coseno entre el prompt original y el anonimizado con `paraphrase-multilingual-MiniLM-L12-v2`.
- **PAU (Privacidad-Utilidad):** `PAU = α·PS + (1 − α)·US`, con α por dominio según la sensibilidad de los datos (art. 9 RGPD): médico 0,75, legal 0,65, financiero y RRHH 0,60.

### Hipótesis

- **H1:** la síntesis ficticia (C) preserva más utilidad que los placeholders (B) con una privacidad comparable o mejor.
- **H2:** el dominio médico presenta el trade-off privacidad-utilidad más severo.
- **H3:** un prompt anonimizado con placeholders (B) es más vulnerable a la reidentificación por un LLM atacante que uno anonimizado con entidades sintéticas (C).

### Resultados principales

| Estrategia | PS | US | PAU |
|---|---|---|---|
| A · Supresión | 0,881 | 0,738 | 0,840 |
| B · Marcadores | 0,881 | 0,707 | 0,830 |
| C · Síntesis | 0,998 | 0,718 | 0,902 |

Medias sobre los 200 prompts calculadas a partir de `data/metricas_resumen.csv`. Algunas tablas de la memoria muestran cifras ligeramente distintas porque proceden de otra ejecución del pipeline (ver Limitaciones, punto 6).

- **H1, confirmada en parte:** C supera a B en privacidad (Wilcoxon W = 41, p < 0,001, r = 0,56) y en PAU (W = 175,5, p < 0,001). En utilidad no hay diferencia global significativa (p = 0,091) y el resultado depende del dominio: C gana en médico y RRHH, B gana en financiero y en legal no hay diferencia.
- **H2, confirmada en parte:** el dominio médico tiene el mayor trade-off (PS − US = 0,284; Kruskal-Wallis H = 98,80, p < 0,001), pero no se distingue de RRHH tras la corrección de Bonferroni.
- **H3, confirmada:** el atacante acierta al menos un atributo en 102 de 200 prompts con B (51 %) frente a 2 de 200 con C (1 %). La tasa media de atributos acertados por prompt es 0,126 en B y 0,002 en C (Wilcoxon p < 0,001).
- **Validación del detector:** precisión 0,958, recall 0,851 y F1 0,901 global; por dominio, F1 de 0,98 en médico y de 0,77 en financiero.

## Estructura del repositorio

```
.
├── README.md
├── requirements.txt
├── src/                              # Scripts (se ejecutan desde la raíz)
│   ├── generar_dataset.py
│   ├── anonimizar.py
│   ├── analizador_presidio.py
│   ├── pipeline_tfm.py
│   ├── validar_detector.py
│   ├── analisis_estadistico.py
│   ├── experimento_adversarial.py
│   └── visualizaciones.py
├── data/                             # Corpus y resultados usados en la memoria
│   ├── dataset_sintetico.json
│   ├── resultados_deteccion.json
│   ├── resultados_pipeline.json
│   ├── metricas_resumen.csv
│   ├── validacion_detector_detalle.json
│   ├── validacion_detector_por_dominio.csv
│   ├── validacion_detector_por_tipo.csv
│   ├── analisis_estadistico_h1_h2.json
│   ├── tabla_wilcoxon_h1.csv
│   ├── resultados_adversarial.json
│   ├── metricas_adversarial.csv
│   └── resumen_estadistico_adversarial.json
└── figuras/                          # Figuras de la memoria (PNG a 300 ppp y PDF)
    ├── fig1_curvas_tradeoff.*
    ├── fig2_comparativa_metricas.*
    ├── fig3_experimento_adversarial.*
    └── fig4_tradeoff_por_dominio.*
```

Todos los scripts leen y escriben con rutas relativas `data/` y `figuras/`, así que **hay que ejecutarlos desde la raíz del repositorio** (`python src/<script>.py`), no desde dentro de `src/`.

## Instalación

Requisitos: Python 3.10 o superior y, para el experimento adversarial, [Ollama](https://ollama.com) instalado en local.

```bash
git clone <url-del-repositorio>
cd <carpeta-del-repositorio>

python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate

pip install -r requirements.txt

# Modelo de spaCy en español (lo usan Presidio y anonimizar.py)
python -m spacy download es_core_news_lg

# LLM atacante, solo para experimento_adversarial.py
ollama pull llama3.1:8b
```

El modelo de embeddings `paraphrase-multilingual-MiniLM-L12-v2` (unos 117 MB) se descarga automáticamente la primera vez que se ejecuta `pipeline_tfm.py`. Una GPU acelera spaCy y los embeddings, pero no es necesaria.

## Ejecución

> **Aviso:** `data/` ya contiene los resultados de la memoria. El generador no fija semilla, así que volver a ejecutar `generar_dataset.py` crea un corpus distinto y **sobrescribe** `data/dataset_sintetico.json`; los números cambiarán respecto a los publicados. Si solo quieres reproducir el análisis y las figuras sobre los datos del TFM, empieza en el paso 5.

Orden recomendado:

| Paso | Script | Lee | Produce | Relación con el TFM |
|---|---|---|---|---|
| 1 | `generar_dataset.py` | | `data/dataset_sintetico.json` | Corpus sintético anotado de 200 prompts en 4 dominios (médico, legal, RRHH, financiero), con 5 entidades de ground truth por prompt: PERSON, ID_CARD, LOCATION, EMAIL y ORG (Faker `es_ES`). |
| 2 | `anonimizar.py` *(exploratorio)* | `dataset_sintetico.json` | `data/resultados_deteccion.json` | Primera prueba de detección solo con spaCy, para comparar lo detectado con el ground truth. No interviene en las métricas finales. |
| 3 | `analizador_presidio.py` *(demostración)* | `dataset_sintetico.json` | Salida por consola | Configura Presidio + spaCy + regex de DNI y anonimiza el primer prompt para comprobar que el motor funciona. |
| 4 | `pipeline_tfm.py` | `dataset_sintetico.json` | `data/resultados_pipeline.json`, `data/metricas_resumen.csv` | Pipeline principal: aplica las estrategias A, B y C a cada prompt y calcula PS, US y PAU. Base de H1 y H2. |
| 5 | `validar_detector.py` | `dataset_sintetico.json` | `data/validacion_detector_*.csv`, `data/validacion_detector_detalle.json` | Precisión, recall y F1 del detector por dominio y por tipo de entidad. Explica por qué A y B no alcanzan PS = 1. |
| 6 | `analisis_estadistico.py` | `metricas_resumen.csv` | `data/analisis_estadistico_h1_h2.json`, `data/tabla_wilcoxon_h1.csv` | Contraste de **H1** (Wilcoxon pareado C frente a B en PS, US y PAU) y **H2** (Kruskal-Wallis entre dominios + Mann-Whitney con Bonferroni). α = 0,05. |
| 7 | `experimento_adversarial.py` | `resultados_pipeline.json`, `dataset_sintetico.json` | `data/resultados_adversarial.json`, `data/metricas_adversarial.csv`, `data/resumen_estadistico_adversarial.json` | Contraste de **H3**: un LLM local (`llama3.1:8b`, temperatura 0,1, salida JSON) intenta reidentificar a la persona en los textos de B y C. Requiere `ollama serve` activo. |
| 8 | `visualizaciones.py` | `metricas_resumen.csv`, `metricas_adversarial.csv` | `figuras/fig1` a `fig4` (PNG y PDF) | Curvas de trade-off, comparativa de métricas, resultado adversarial y trade-off por dominio. |

Ejecución completa:

```bash
python src/generar_dataset.py          # ¡sobrescribe el corpus! (ver aviso)
python src/anonimizar.py               # opcional
python src/analizador_presidio.py      # opcional
python src/pipeline_tfm.py
python src/validar_detector.py
python src/analisis_estadistico.py
python src/experimento_adversarial.py
python src/visualizaciones.py
```

Opciones del experimento adversarial:

```bash
python src/experimento_adversarial.py --muestra 20             # prueba rápida con 20 prompts
python src/experimento_adversarial.py --modelo llama3.2:3b     # otro modelo de Ollama
python src/experimento_adversarial.py --pipeline data/resultados_pipeline.json --dataset data/dataset_sintetico.json
```

Con 200 prompts y dos estrategias son 400 llamadas al LLM, así que el tiempo depende mucho del hardware.

## Limitaciones

Conviene leer los resultados con estas limitaciones en mente:

1. **La detección es imperfecta y A y B dependen de ella.** El detector tiene una precisión de 0,958, un recall de 0,851 y un F1 de 0,90 global, pero el recall de ORG es solo 0,44 (57 de 131) (Presidio no tiene reconocedor de organizaciones en español y ORG no está entre las entidades objetivo) y el de PERSON es 0,78. Las entidades no detectadas quedan en claro en el texto anonimizado.
2. **La Estrategia C se aplica sobre el ground truth, no sobre lo detectado.** Por eso su PS cercano a 1 es una **cota superior**: muestra lo que la síntesis ficticia puede dar con una detección perfecta. En un experimento complementario, posterior a la memoria y no incluido en este repositorio, se aplicó C sobre las entidades detectadas por Presidio. El PS bajó a 0,878, prácticamente igual que A y B (0,881), y quedaron datos reales en 103 de los 200 prompts. Es decir, el cuello de botella es el detector y no la estrategia de sustitución. La comparación C frente a A/B del TFM es, por tanto, asimétrica.
3. **H3 mide sobre todo fuga literal, no inferencia.** La gran mayoría de los atributos que el atacante acierta en B aparecen tal cual en el texto (organizaciones y nombres que el detector no encontró). El resultado refleja la dependencia de B respecto al detector más que una capacidad del LLM para deducir identidades a partir de los placeholders. Los pocos aciertos en C son coincidencias casuales de ciudades generadas por Faker.
4. **Criterio de éxito del ataque laxo.** Se cuenta como acierto una coincidencia de subcadena en cualquier sentido, por lo que fragmentos como una forma societaria pueden puntuar.
5. **Corpus sintético y plantillas fijas.** Hay una única plantilla por dominio y los dominios no están equilibrados (69 médico, 49 financiero, 45 legal y 37 RRHH, porque se eligen con `random.choice` sin semilla). La plantilla médica no incluye la organización, lo que eleva su PS y condiciona el resultado de H2.
6. **Reproducibilidad.** Ni el generador ni la síntesis de C fijan semilla, de modo que cada ejecución da cifras ligeramente distintas a las de la memoria. Los archivos de `data/` son los de referencia.
7. **El Utility Score es una similitud de embeddings,** no una evaluación de la calidad de la respuesta del LLM en la tarea final.
8. **Los pesos α del PAU se eligieron por criterio experto.** Con α ≥ 0,6 la privacidad pesa más, lo que favorece a C. No se incluye un análisis de sensibilidad de α.
9. **Un solo atacante pequeño** (`llama3.1:8b` en local). Modelos más capaces podrían obtener tasas de reidentificación distintas.

## Trabajo futuro

- Evaluación con prompts reales (anonimizados) y plantillas más variadas.
- Mejorar el detector (sobre todo con un reconocedor de organizaciones y nombres en español), ya que con C aplicada sobre lo detectado la ventaja en privacidad desaparece.
- Atacantes más capaces y un criterio de éxito más estricto que separe la fuga literal de la inferencia.
- Medir la utilidad sobre la respuesta del LLM y no solo sobre el prompt.
- Análisis de sensibilidad del parámetro α y estrategias híbridas.

## Aviso sobre los datos

Todos los datos personales del corpus (nombres, DNI, correos, ciudades y empresas) son **ficticios**, generados con Faker. Cualquier parecido con personas u organizaciones reales es casual.
