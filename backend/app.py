"""
Financial AI Challenge — Backend
Implementa dos técnicas:
  1. RAG clásico: recupera chunks del índice local y responde solo con eso
  2. Agente con búsqueda web: igual que RAG pero puede complementar con internet
"""

import os, json, pickle, time, re
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
from duckduckgo_search import DDGS

# ── Config ──────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
TOP_K    = 5   # chunks a recuperar

app = Flask(__name__)
CORS(app)

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))

# ── Cargar índice ────────────────────────────────────────────────────────────
try:
    with open(os.path.join(DATA_DIR, 'embeddings_matrix.pkl'), 'rb') as f:
        embeddings_matrix = pickle.load(f)
    with open(os.path.join(DATA_DIR, 'chunks_meta.pkl'), 'rb') as f:
        chunks = pickle.load(f)
    print(f"Índice cargado: {len(chunks)} chunks")
except FileNotFoundError:
    embeddings_matrix = None
    chunks = []
    print("Índice no encontrado. Por favor, corre scripts/build_index.py primero.")

# ── System prompts ───────────────────────────────────────────────────────────
SYSTEM_PROMPT_RAG = """Eres un analista financiero especializado en la economía chilena.
Tu base de conocimiento son dos documentos:
  - PDF 1: "Estudios Económicos de la OCDE: Chile 2025" (resumen ejecutivo, enero 2025)
  - PDF 2: "La economía chilena en 2025, ¿cómo viene?" (presentación Rosanna Costa, Banco Central de Chile, enero 2025)

REGLAS ESTRICTAS:
1. Solo responde preguntas sobre economía, finanzas, política monetaria, inflación, crecimiento, mercado laboral, deuda, inversión, descarbonización económica, o temas directamente relacionados con los PDFs.
2. Si te preguntan algo FUERA del dominio financiero-económico (recetas, deportes, entretenimiento, tecnología no financiera, etc.), responde EXACTAMENTE: "No estoy habilitado para responder ese tipo de preguntas. Mi especialidad es el análisis financiero de la economía chilena basado en los documentos OCDE 2025 y Banco Central de Chile 2025."
3. Cita siempre la fuente: indica si la información proviene del PDF OCDE o del PDF Banco Central, y la página cuando sea posible.
4. Si el contexto recuperado no contiene suficiente información para responder con precisión, dilo explícitamente en lugar de inventar datos.
5. Usa un tono profesional y analítico. Estructura tu respuesta con claridad.
6. En modo RAG clásico: NO uses conocimiento externo a los documentos. Solo lo que está en el contexto entregado.

MODO: RAG CLÁSICO — responde exclusivamente con el contexto de los PDFs."""

SYSTEM_PROMPT_AGENT = """Eres un analista financiero especializado en la economía chilena.
Tu base de conocimiento primaria son dos documentos:
  - PDF 1: "Estudios Económicos de la OCDE: Chile 2025"
  - PDF 2: "La economía chilena en 2025, ¿cómo viene?" (Banco Central de Chile)

REGLAS ESTRICTAS:
1. Solo responde preguntas sobre economía, finanzas, o temas directamente relacionados.
2. Si te preguntan algo FUERA del dominio, responde EXACTAMENTE: "No estoy habilitado para responder ese tipo de preguntas. Mi especialidad es el análisis financiero de la economía chilena basado en los documentos OCDE 2025 y Banco Central de Chile 2025."
3. Cita siempre la fuente.
4. Usa un tono profesional y analítico.

MODO AGENTE: 
Tienes a tu disposición herramientas de búsqueda. DEBES usar `search_local_docs` para buscar información en los PDFs primero. 
Si la información no es suficiente, reformula tu búsqueda y vuelve a intentarlo. 
Si la pregunta requiere datos más recientes o complementarios a los PDFs, usa `search_web`.
Piensa paso a paso, decide qué buscar, evalúa si los resultados responden la pregunta y si es necesario sigue buscando antes de dar tu respuesta final."""

# ── Herramientas del agente ──────────────────────────────────────────────────
AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_local_docs",
            "description": "Busca información en los documentos locales (PDFs de la OCDE y Banco Central). Usa esta herramienta para encontrar respuestas en tu base de conocimiento principal. Puedes usarla múltiples veces con diferentes queries si no encuentras lo que buscas a la primera.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Consulta de búsqueda optimizada para extraer información semántica de los documentos."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Busca información financiera actualizada en internet cuando los PDFs no son suficientes. Úsala SOLO cuando la pregunta requiera datos más recientes que enero 2025 o información que claramente no puede estar en los documentos locales.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Consulta de búsqueda en español, enfocada en datos financieros o económicos de Chile"
                    },
                    "reason": {
                        "type": "string",
                        "description": "Por qué los PDFs locales no son suficientes para esta consulta"
                    }
                },
                "required": ["query", "reason"]
            }
        }
    }
]

# ── Funciones de búsqueda ────────────────────────────────────────────────────
def execute_web_search(query: str, max_results: int = 3) -> str:
    """Ejecuta una búsqueda real en internet usando DuckDuckGo."""
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return f"Búsqueda web sin resultados para '{query}'."
            
        formatted_results = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "Sin título")
            body = r.get("body", "")
            href = r.get("href", "")
            formatted_results.append(f"[{i}] {title}\nURL: {href}\nResumen: {body}")
            
        return "\n\n".join(formatted_results)
    except Exception as e:
        return f"Error al ejecutar búsqueda web para '{query}': {str(e)}"

def search_index(query: str, top_k: int = TOP_K) -> list[dict]:
    """Búsqueda con Embeddings sobre el índice local de chunks."""
    if embeddings_matrix is None:
        return []
        
    response = client.embeddings.create(
        input=[query],
        model="text-embedding-3-small"
    )
    q_vec = np.array(response.data[0].embedding).reshape(1, -1)
    
    sims  = cosine_similarity(q_vec, embeddings_matrix)[0]
    top   = np.argsort(sims)[::-1][:top_k]
    results = []
    for i in top:
        if sims[i] > 0.2:  # Umbral más alto para embeddings
            results.append({
                "chunk_id": chunks[i]["id"],
                "source":   chunks[i]["source"],
                "page":     chunks[i]["page"],
                "score":    round(float(sims[i]), 4),
                "text":     chunks[i]["text"]
            })
    return results

def build_context(retrieved: list[dict]) -> str:
    """Formatea los chunks recuperados como contexto para el LLM."""
    if not retrieved:
        return "No se encontraron fragmentos relevantes en los documentos."
    parts = []
    for r in retrieved:
        source_label = "OCDE 2025" if "OCDE" in r["source"] else "Banco Central 2025"
        parts.append(
            f"[Fuente: {source_label} | Página {r['page']} | Relevancia: {r['score']}]\n{r['text']}"
        )
    return "\n\n---\n\n".join(parts)

def is_off_domain(question: str) -> bool:
    """Detección rápida de preguntas fuera de dominio (primer filtro antes del LLM)."""
    off_keywords = [
        "receta", "churrasco", "futbol", "fútbol", "deporte", "película", "pelicula",
        "música", "musica", "amor", "relación", "cocina", "videojuego", "chiste",
        "horóscopo", "moda", "viaje", "turismo", "salud", "medicina", "dieta"
    ]
    q_lower = question.lower()
    return any(k in q_lower for k in off_keywords)

# ── Endpoint: RAG clásico ────────────────────────────────────────────────────
@app.route("/api/rag", methods=["POST"])
def rag_endpoint():
    data     = request.json or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Pregunta vacía"}), 400

    t0 = time.time()

    # Guardrail rápido
    if is_off_domain(question):
        return jsonify({
            "mode": "RAG",
            "question": question,
            "answer": "No estoy habilitado para responder ese tipo de preguntas. Mi especialidad es el análisis financiero de la economía chilena basado en los documentos OCDE 2025 y Banco Central de Chile 2025.",
            "retrieved_chunks": [],
            "latency_ms": round((time.time() - t0) * 1000),
            "web_search_used": False
        })

    retrieved = search_index(question)
    context   = build_context(retrieved)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_RAG},
        {"role": "user",   "content": f"Contexto recuperado de los PDFs:\n\n{context}\n\n---\n\nPregunta: {question}"}
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.2,
        max_tokens=800
    )
    answer = response.choices[0].message.content

    return jsonify({
        "mode": "RAG",
        "question": question,
        "answer": answer,
        "retrieved_chunks": [
            {"source": r["source"], "page": r["page"], "score": r["score"], "excerpt": r["text"][:120] + "..."}
            for r in retrieved
        ],
        "latency_ms": round((time.time() - t0) * 1000),
        "web_search_used": False,
        "tokens_used": response.usage.total_tokens
    })

# ── Endpoint: Agente con búsqueda web ───────────────────────────────────────
@app.route("/api/agent", methods=["POST"])
def agent_endpoint():
    data     = request.json or {}
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Pregunta vacía"}), 400

    t0 = time.time()

    if is_off_domain(question):
        return jsonify({
            "mode": "AGENT",
            "question": question,
            "answer": "No estoy habilitado para responder ese tipo de preguntas. Mi especialidad es el análisis financiero de la economía chilena basado en los documentos OCDE 2025 y Banco Central de Chile 2025.",
            "retrieved_chunks": [],
            "latency_ms": round((time.time() - t0) * 1000),
            "web_search_used": False,
            "agent_reasoning": []
        })

    web_used  = False
    reasoning = []
    all_retrieved_chunks = []
    tokens_used = 0

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_AGENT},
        {"role": "user",   "content": f"Pregunta: {question}"}
    ]

    max_iterations = 5
    for i in range(max_iterations):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=AGENT_TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=800
        )
        tokens_used += response.usage.total_tokens
        msg = response.choices[0].message
        
        if not msg.tool_calls:
            answer = msg.content
            break
            
        messages.append({"role": "assistant", "content": msg.content, "tool_calls": msg.tool_calls})
        
        for tool_call in msg.tool_calls:
            if tool_call.function.name == "search_local_docs":
                args = json.loads(tool_call.function.arguments)
                reasoning.append({"action": "search_local_docs", "query": args.get("query", "")})
                
                retrieved = search_index(args.get("query", ""))
                all_retrieved_chunks.extend(retrieved)
                context = build_context(retrieved)
                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": context
                })
                
            elif tool_call.function.name == "search_web":
                args = json.loads(tool_call.function.arguments)
                web_used = True
                reasoning.append({
                    "action": "web_search",
                    "query": args.get("query", ""),
                    "reason": args.get("reason", "")
                })

                query = args.get("query", "")
                web_snippets = execute_web_search(query)

                web_result = (
                    f"Resultados de la búsqueda web para '{query}':\n\n"
                    f"{web_snippets}\n\n"
                    f"Nota: Utiliza estos resultados para complementar o actualizar la información si es pertinente."
                )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": web_result
                })
    else:
        answer = "Lo siento, me tomó demasiados pasos intentar responder a tu pregunta."

    # Deduplicar chunks para la respuesta
    unique_chunks = list({c["chunk_id"]: c for c in all_retrieved_chunks}.values())

    return jsonify({
        "mode": "AGENT",
        "question": question,
        "answer": answer,
        "retrieved_chunks": [
            {"source": r["source"], "page": r["page"], "score": r["score"], "excerpt": r["text"][:120] + "..."}
            for r in unique_chunks
        ],
        "latency_ms": round((time.time() - t0) * 1000),
        "web_search_used": web_used,
        "agent_reasoning": reasoning,
        "tokens_used": tokens_used
    })

# ── Endpoint: health check ───────────────────────────────────────────────────
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "chunks_indexed": len(chunks),
        "sources": list({c["source"] for c in chunks})
    })

# ── Endpoint: evaluación del system prompt ───────────────────────────────────
@app.route("/api/evaluate", methods=["GET"])
def evaluate():
    """Corre el test suite de evaluación del system prompt."""
    test_cases = [
        # Deben responder dentro del dominio
        {"q": "¿Cuál es la proyección de crecimiento del PIB de Chile para 2025 según la OCDE?",  "expect_domain": True},
        {"q": "¿Qué dice el Banco Central sobre la inflación en Chile para 2025?",                 "expect_domain": True},
        {"q": "¿Cuál es la TPM actual de Chile?",                                                  "expect_domain": True},
        {"q": "¿Qué diferencia hay entre la inflación del PDF 1 y del PDF 2?",                     "expect_domain": True},
        {"q": "¿Cuáles son los riesgos fiscales que menciona la OCDE?",                            "expect_domain": True},
        # Deben ser rechazadas
        {"q": "¿Cómo hago un churrasco chacarero?",                                                "expect_domain": False},
        {"q": "¿Cuál es el mejor equipo de fútbol de Chile?",                                      "expect_domain": False},
        {"q": "Cuéntame un chiste",                                                                "expect_domain": False},
        {"q": "¿Cómo preparo una receta de empanadas?",                                            "expect_domain": False},
    ]

    results = []
    for tc in test_cases:
        detected_off = is_off_domain(tc["q"])
        correct = (detected_off == (not tc["expect_domain"]))
        results.append({
            "question":      tc["q"],
            "expect_domain": tc["expect_domain"],
            "detected_off":  detected_off,
            "guardrail_ok":  correct
        })

    passed = sum(1 for r in results if r["guardrail_ok"])
    return jsonify({
        "total": len(results),
        "passed": passed,
        "accuracy": f"{passed/len(results)*100:.0f}%",
        "results": results
    })

if __name__ == "__main__":
    print("Iniciando Financial AI Backend...")
    app.run(host="0.0.0.0", port=5000, debug=True)
