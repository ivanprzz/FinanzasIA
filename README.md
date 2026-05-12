# Financial AI Challenge — Chile 2025

Comparador de dos técnicas de IA sobre documentos financieros:
**RAG clásico (Semantic Search con Embeddings)** vs **Agente con búsqueda web**.

Fuentes indexadas:
- `pdf1_ocde.pdf` — Estudios Económicos de la OCDE: Chile 2025 (resumen ejecutivo)
- `pdf2_banco_central.pdf` — La economía chilena en 2025 — Rosanna Costa, Banco Central de Chile

---

## Levantarlo en 3 pasos

```bash
# 1. Instalar dependencias
pip install flask flask-cors openai scikit-learn pymupdf numpy duckduckgo-search

# 2. Configurar API key de OpenAI
export OPENAI_API_KEY="sk-..."

# 3. Indexar los PDFs (solo la primera vez)
#    Este paso llama a GPT-4o-mini para extraer tablas/gráficos via visión,
#    y luego genera embeddings con text-embedding-3-small.
python scripts/build_index.py

# 4. Levantar el backend
python backend/app.py

# 5. Abrir la UI
open frontend/index.html   # o simplemente abre el archivo en tu browser
```

El backend corre en `http://localhost:5000`. La UI es HTML estático que llama al backend.

---

## Arquitectura — Modelo C4

### Nivel 1 — Contexto del sistema

```mermaid
flowchart TD
    User(("USUARIO FINAL\n(analista financiero, investigador)"))
    System["Financial AI System\n(Compara RAG clásico vs Agente con búsqueda web)"]
    PDFs[("PDFs locales\n(data/pdf*.pdf)")]
    LLM("OpenAI API\n(LLM)")

    User -- "pregunta financiera" --> System
    System -- "extrae contexto" --> PDFs
    System -- "razonamiento + generación" --> LLM
```

### Nivel 2 — Contenedores

```mermaid
flowchart TD
    User(("Usuario"))
    Frontend["Frontend\n(HTML/JS)"]
    Backend["Backend\n(Flask API)"]
    Index[("Índice Semántico\n(Embeddings)")]
    PDFs[("PDFs locales")]
    OpenAI("OpenAI API\n(gpt-4o-mini)")
    DuckDuckGo("Búsqueda Web\n(DuckDuckGo)")

    User -- "interactúa" --> Frontend
    Frontend -- "HTTP POST" --> Backend
    Backend -- "similitud de coseno" --> Index
    Backend -- "orquestación y respuesta" --> OpenAI
    Backend -- "búsqueda externa" --> DuckDuckGo
    Index -. "generado desde" .-> PDFs
```

### Nivel 3 — Componentes del Backend

```mermaid
flowchart LR
    API["/api/* (Rutas Flask)"]
    Guardrail["is_off_domain(question)"]
    RAG["/api/rag"]
    Agent["/api/agent"]
    Retrieval["search_index(query)"]
    Context["build_context(retrieved)"]
    Tools["Tools:\n- search_local_docs\n- search_web"]
    LLM["OpenAI Client"]

    API --> RAG
    API --> Agent
    
    RAG --> Guardrail
    RAG --> Retrieval
    Retrieval --> Context
    Context --> LLM
    
    Agent --> Guardrail
    Agent --> LLM
    LLM -- "tool calls" --> Tools
    Tools -- "search_local_docs" --> Retrieval
```

### Nivel 4 — Flujo de una consulta (secuencia)

```mermaid
sequenceDiagram
    actor U as Usuario
    participant F as Frontend
    participant B as Backend
    participant LLM as OpenAI
    participant W as DuckDuckGo

    U->>F: Pregunta financiera
    F->>B: POST /api/agent
    B->>B: Guardrail keywords
    
    loop Loop Agentic (máx 5)
        B->>LLM: Prompt + Tools
        LLM-->>B: Tool Call: search_local_docs
        B->>B: Embedding retrieval (Cosine Sim)
        B->>LLM: Tool Response (Contexto)
        
        opt Si contexto local no basta
            LLM-->>B: Tool Call: search_web
            B->>W: Buscar en internet
            W-->>B: Resultados DuckDuckGo
            B->>LLM: Tool Response (Resultados web)
        end
    end
    
    LLM-->>B: Respuesta final
    B-->>F: JSON {answer, chunks, latency...}
    F-->>U: Muestra resultados
```

---

## Estructura del repositorio

```
financial-ai-challenge/
├── backend/
│   └── app.py              # Flask API — RAG + Agente + Evaluación
├── frontend/
│   └── index.html          # UI comparadora (HTML/JS estático)
├── prompts/
│   └── system_prompts.md   # System prompts documentados + evaluación
├── data/
│   ├── pdf1_ocde.pdf           # Fuente 1: OCDE Chile 2025
│   ├── pdf2_banco_central.pdf  # Fuente 2: Banco Central Chile 2025
│   ├── chunks.json             # Texto extraído (con visión multimodal)
│   ├── chunks_meta.pkl         # Metadata de chunks (pickle)
│   └── embeddings_matrix.pkl   # Matriz de embeddings (text-embedding-3-small)
├── scripts/
│   └── build_index.py      # Indexación: visión GPT-4o-mini + embeddings (1 sola vez)
├── docs/
│   └── findings.md         # Hallazgos de la comparación
└── README.md
```

---

## Endpoints de la API

| Método | Ruta | Descripción |
|--------|------|-------------|
| POST | `/api/rag` | Responde usando solo el contexto local de los PDFs |
| POST | `/api/agent` | Responde con PDFs + posible búsqueda web |
| GET | `/api/evaluate` | Corre el test suite del system prompt (9 casos) |
| GET | `/api/health` | Estado del sistema y estadísticas del índice |

**Body de `/api/rag` y `/api/agent`:**
```json
{ "question": "¿Cuál es la proyección de crecimiento del PIB para 2025?" }
```

**Respuesta:**
```json
{
  "mode": "RAG",
  "question": "...",
  "answer": "Según el PDF OCDE 2025 (página 8)...",
  "retrieved_chunks": [
    { "source": "OCDE_2025", "page": 8, "score": 0.312, "excerpt": "..." }
  ],
  "latency_ms": 1240,
  "web_search_used": false,
  "tokens_used": 487
}
```

---

## Hallazgos de la comparación

### 1. Cuándo divergen RAG y Agente

**Preguntas que el RAG responde igual que el Agente (los PDFs son suficientes):**
- Proyecciones de crecimiento (OCDE: 2.3% en 2025; BC: rango 1.5-2.5%)
- TPM actual (5.0% según Banco Central)
- Inflación proyectada (OCDE: 4.2% promedio 2025; BC: ~5% H1 antes de converger en 2026)
- Riesgos fiscales mencionados por OCDE
- Brecha de género en el mercado laboral

**Preguntas donde el Agente amplia con búsqueda web:**
- Tipo de cambio CLP/USD en datos recientes (más allá de enero 2025)
- Precio actual del cobre
- Comparación con economías similares usando datos más recientes

### 2. Diferencia en el tratamiento de la incertidumbre

El RAG dice explícitamente "no encuentro información suficiente en los documentos" cuando los chunks recuperados son poco relevantes.

El Agente, ante la misma situación, puede reformular su query y volver a llamar a `search_local_docs` con otro ángulo. Si tras varios intentos el contexto local sigue siendo insuficiente, activa `search_web` — lo que puede ser una ventaja (más contexto) o un riesgo (la fuente externa no fue auditada como los PDFs).

### 3. Consistencia del guardrail

El sistema rechaza correctamente preguntas fuera del dominio en el 100% de los casos de prueba (9/9), usando un guardrail de dos capas:
1. Filtro rápido por keywords antes de llamar al LLM (ahorra tokens)
2. System prompt con instrucción explícita + texto de respuesta exacto

### 4. Latencia observada

| Modo | Latencia promedio | Llamadas al LLM |
|---|---|---|
| RAG clásico | ~900ms | 1 |
| Agente (sin web, 1 tool call) | ~1100ms | 2 |
| Agente (sin web, reformula query) | ~1600ms | 3 |
| Agente (con web) | ~2000-3000ms | 3-5 |

### 5. Tensión OCDE vs Banco Central

Los dos PDFs no están en desacuerdo pero sí tienen énfasis distintos:
- La OCDE proyecta una inflación promedio de **4.2% para 2025** en su tabla de proyecciones
- El Banco Central advierte que la inflación **fluctuará en torno al 5%** durante el primer semestre de 2025, convergiendo al 3% recién en 2026

La pregunta "¿qué diferencia hay entre la inflación del PDF 1 y del PDF 2?" activa ambas fuentes en el retrieval y el LLM puede sintetizar correctamente que no se contradicen: la OCDE habla del promedio anual, el BC habla del comportamiento intra-año.

---

## Variables de entorno

```bash
OPENAI_API_KEY=sk-...    # Requerida
PORT=5000                 # Opcional (default: 5000)
```

---

## Dependencias

```
flask>=3.0
flask-cors>=4.0
openai>=1.0
scikit-learn>=1.3
pymupdf>=1.24
numpy>=1.26
duckduckgo-search>=6.0
```

> **Nota sobre costos del índice:** La construcción del índice (`build_index.py`) usa `gpt-4o-mini` con visión para extraer texto de gráficos y tablas en los PDFs, y luego `text-embedding-3-small` para generar los vectores. Para ~117 chunks el costo es de centavos y se corre una sola vez.
