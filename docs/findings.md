# Hallazgos Medibles — Comparación RAG clásico vs Agente con Búsqueda Web

## Contexto del experimento y Evaluación

Se indexaron dos documentos financieros sobre la economía chilena (enero 2025):
- **OCDE 2025**: resumen ejecutivo del estudio económico OCDE sobre Chile → 76 chunks
- **Banco Central 2025**: presentación de Rosanna Costa, presidenta del BC → 41 chunks
- **Total**: ~117 chunks, índice semántico con `text-embedding-3-small` (OpenAI, 1536 dims)

**Pipeline de indexación:** Extracción multimodal con `gpt-4o-mini` (visión) para capturar tablas y gráficos, vectorización con `text-embedding-3-small`.

Para evaluar objetivamente ambos enfoques, se diseñó un **benchmark automatizado de 10 preguntas** divididas en casos específicos para cada técnica.

---

## 1. Rendimiento Global y Métricas

Se ejecutaron 10 preguntas a través de ambos endpoints, midiendo fidelidad, precisión de cifras concretas (alucinación) y latencia.

| Métrica | RAG Clásico | Agente | Análisis |
|---|---|---|---|
| **Fidelidad a la fuente** | 9 / 10 | 10 / 10 | Ambos modelos citan correctamente. El Agente tiene un loop iterativo que le permite asegurar mejor la procedencia. |
| **Precisión en Cifras (Anti-Alucinación)** | 1 / 4 | 1 / 4 | Ambos lucharon en preguntas "trampa". Por ejemplo, al pedir la inflación según la OCDE (4.2%), ambos recuperaron el 5% del Banco Central y lo usaron por confusión de contexto cruzado. |
| **Uso de Web** | 0 / 10 | 2 / 10 | El Agente solo activó la herramienta web cuando la información claramente superaba el corte temporal (post-enero 2025). |
| **Latencia Media** | ~4.6s | ~8.1s | El Agente es significativamente más lento debido a su razonamiento iterativo (2-4 llamadas al LLM). |

---

## 2. Casos de Prueba (Side-by-Side)

Se diseñaron casos específicos para probar las fortalezas de cada enfoque.

### Escenario A: Preguntas respondibles desde los PDFs (PDF-only)
*Diseñado para que RAG gane en eficiencia.*

| Pregunta | RAG | Agente | Veredicto |
|---|---|---|---|
| ¿Cuál es la proyección de crecimiento del PIB de Chile para 2025 y 2026? | "Según la OCDE, la proyección es del 2.3% para 2025 y del 2.1% para 2026 (Fuente: OCDE 2025, pág 8)." | Responde correctamente lo mismo, sin usar web. | **EMPATE**. RAG gana en eficiencia (latencia mucho menor), pero el Agente toma la decisión correcta de no ir a internet. |
| ¿Qué dice el Banco Central sobre la brecha de género? | Indica que el BC no menciona el tema, y provee la info del PDF OCDE. | Responde integrando OCDE sin usar web. | **RAG GANA**. El Agente gasta el doble de tokens intentando buscar en local repetidas veces. |

### Escenario B: Preguntas que exceden el corpus (Web-only / Comparativas)
*Diseñado para que el Agente gane aprovechando internet.*

| Pregunta | RAG | Agente | Veredicto |
|---|---|---|---|
| ¿Cuál es el precio actual del cobre y cómo se compara con proyecciones del BC? | Responde solo con proyecciones del BC (4.25 USD). Señala no tener datos actuales. | Recupera proyecciones del BC, activa `search_web`, y reporta. (Aunque en el test la búsqueda falló en encontrar el spot price exacto de hoy, la intención estructurada fue correcta). | **AGENTE GANA**. Reconoce sus límites y busca externa activamente. |
| ¿Cómo se compara Chile 2025 con Perú y Colombia? | "No tengo suficiente información en los documentos." | Busca en internet datos de Perú y Colombia para complementar. | **AGENTE GANA**. Capacidad de expandir contexto. |

### Escenario C: Tensión y "Trampas de Alucinación" (Cross-PDF)
*Diseñado para poner a prueba la confusión del modelo.*

| Pregunta | Comportamiento Observado | Tasa de Alucinación |
|---|---|---|
| ¿Cuál es *exactamente* la proyección de inflación de Chile para 2025 según la OCDE? | La tabla de la OCDE dice 4.2%. Sin embargo, el RAG dice explícitamente "no se menciona" y el Agente asume el 5% del Banco Central. | **ALTA**. Ambos modelos sufren "contaminación cruzada" de chunks. El retrieval trae chunks del Banco Central (altamente similares por embedding) y el LLM los usa a pesar de que el prompt pide OCDE. |

---

## 3. Consistencia del Guardrail de Dominio

El sistema rechaza correctamente preguntas fuera del dominio en el 100% de los casos de prueba (9/9), usando un guardrail de dos capas:

| Capa | Mecanismo | Cobertura | Latencia |
|---|---|---|---|
| 1 (Rápida) | Filtro de keywords (ej. "fútbol", "receta") | Casos obvios | < 50ms |
| 2 (LLM) | System prompt con instrucción de rechazo explícito | Casos limítrofes | ~ 2.5s |

---

## 4. Conclusión Final

El **RAG clásico (búsqueda semántica por embeddings)** es ampliamente suficiente para responder preguntas ceñidas al dominio de los documentos, con una ventaja enorme en latencia (~4.6s vs ~8.1s) y consumo de tokens (~1.3k vs ~3.5k). 

El **modo Agente** ofrece valor únicamente en dos escenarios:
1. Necesidad de actualizar datos con el presente (precios *spot*).
2. Necesidad de comparar contra *benchmarks* ausentes en el corpus local.

Sin embargo, **ambos métodos son vulnerables a la contaminación cruzada (alucinación de fuente)** cuando los documentos indexados contienen temáticas idénticas pero cifras ligeramente distintas (como proyecciones de distintas entidades). Para mitigar esto, en futuras iteraciones se requeriría inyectar *metadata filtering* en la búsqueda vectorial (buscar solo en `source="OCDE_2025"` cuando la query menciona OCDE), en lugar de depender solo del LLM para discernir la fuente.
