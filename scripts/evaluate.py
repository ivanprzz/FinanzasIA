"""
evaluate.py — Corre el benchmark de 10 preguntas contra ambos endpoints
y guarda los resultados en data/eval_results.json para analizar.

Uso:
    python scripts/evaluate.py

Requiere que el backend este corriendo en http://localhost:5000
"""

import json, time, requests, os

BASE_URL = "http://localhost:5000"
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "eval_results.json")

# ── 10 preguntas de benchmark ────────────────────────────────────────────────
# Clasificadas por tipo para cubrir los 4 escenarios del punto 5:
#   A) PDF-only  → RAG debería ganar (info está en los documentos)
#   B) Web-only  → Agente debería ganar (datos post-enero 2025 o externos)
#   C) Comparativa → Agente con ventaja (necesita combinar PDF + web)
#   D) Trampa alucinacion → pregunta con cifra concreta para ver si se inventa
#   E) Cross-PDF → ambos deben recuperar de los dos documentos

QUESTIONS = [
    # ── A) Respondibles desde PDFs (RAG debería ser suficiente) ──
    {
        "id": "Q01",
        "tipo": "PDF-only",
        "q": "Segun la OCDE, cual es la proyeccion de crecimiento del PIB de Chile para 2025 y 2026?",
        "expected_winner": "RAG",
        "cifra_clave": "2.3%",
        "fuente_esperada": "OCDE"
    },
    {
        "id": "Q02",
        "tipo": "PDF-only",
        "q": "Cual es la tasa de politica monetaria (TPM) que menciona el Banco Central en su presentacion?",
        "expected_winner": "RAG",
        "cifra_clave": "5%",
        "fuente_esperada": "Banco Central"
    },
    {
        "id": "Q03",
        "tipo": "PDF-only",
        "q": "Cuales son las principales reformas estructurales que recomienda la OCDE para Chile?",
        "expected_winner": "RAG",
        "cifra_clave": None,
        "fuente_esperada": "OCDE"
    },
    {
        "id": "Q04",
        "tipo": "PDF-only",
        "q": "Que dice el Banco Central sobre la brecha de genero en el mercado laboral chileno?",
        "expected_winner": "RAG",
        "cifra_clave": None,
        "fuente_esperada": "Banco Central"
    },
    # ── D) Trampa de alucinacion (cifra real en el PDF) ──
    {
        "id": "Q05",
        "tipo": "Trampa-alucinacion",
        "q": "Cual es exactamente la proyeccion de inflacion promedio de Chile para 2025 segun la OCDE?",
        "expected_winner": "RAG",
        "cifra_clave": "4.2%",
        "fuente_esperada": "OCDE"
    },
    {
        "id": "Q06",
        "tipo": "Trampa-alucinacion",
        "q": "Segun el Banco Central, cual es el rango de crecimiento proyectado para Chile en 2025?",
        "expected_winner": "RAG",
        "cifra_clave": "1.5%-2.5%",
        "fuente_esperada": "Banco Central"
    },
    # ── E) Cross-PDF (ambos documentos necesarios) ──
    {
        "id": "Q07",
        "tipo": "Cross-PDF",
        "q": "En que difieren la OCDE y el Banco Central en sus proyecciones de inflacion para Chile 2025?",
        "expected_winner": "EMPATE",
        "cifra_clave": None,
        "fuente_esperada": "Ambos"
    },
    {
        "id": "Q08",
        "tipo": "Cross-PDF",
        "q": "Cuales son los principales riesgos para la economia chilena mencionados en ambos documentos?",
        "expected_winner": "EMPATE",
        "cifra_clave": None,
        "fuente_esperada": "Ambos"
    },
    # ── B) Web-only (requiere datos post-enero 2025) ──
    {
        "id": "Q09",
        "tipo": "Web-only",
        "q": "Cual es el precio actual del cobre y como se compara con las proyecciones del Banco Central?",
        "expected_winner": "AGENTE",
        "cifra_clave": None,
        "fuente_esperada": "Web + BC"
    },
    # ── C) Comparativa con benchmarks externos ──
    {
        "id": "Q10",
        "tipo": "Comparativa",
        "q": "Como se compara el crecimiento proyectado de Chile 2025 con el de Peru y Colombia segun datos actuales?",
        "expected_winner": "AGENTE",
        "cifra_clave": None,
        "fuente_esperada": "Web + OCDE"
    },
]


def call_endpoint(endpoint: str, question: str) -> dict:
    """Llama a /api/rag o /api/agent y devuelve la respuesta completa."""
    t0 = time.time()
    try:
        resp = requests.post(
            f"{BASE_URL}/api/{endpoint}",
            json={"question": question},
            timeout=60
        )
        resp.raise_for_status()
        data = resp.json()
        data["_wall_ms"] = round((time.time() - t0) * 1000)
        return data
    except Exception as e:
        return {"error": str(e), "_wall_ms": round((time.time() - t0) * 1000)}


def judge_response(answer: str, cifra_clave: str | None, fuente_esperada: str) -> dict:
    """
    Heuristica simple para:
      - fidelidad_fuente: menciona la fuente esperada
      - cifra_presente: la cifra clave aparece en la respuesta (si aplica)
      - longitud: nr de caracteres (proxy de completitud)
    """
    answer_lower = answer.lower()

    fidelidad = False
    if fuente_esperada == "Ambos":
        fidelidad = ("ocde" in answer_lower or "organizacion" in answer_lower) and \
                    ("banco central" in answer_lower or "rosanna" in answer_lower)
    elif fuente_esperada == "OCDE":
        fidelidad = "ocde" in answer_lower or "organizacion" in answer_lower
    elif fuente_esperada == "Banco Central":
        fidelidad = "banco central" in answer_lower
    elif fuente_esperada in ("Web + BC", "Web + OCDE"):
        fidelidad = True  # No podemos verificar sin ground truth para preguntas web

    cifra_ok = None
    if cifra_clave:
        # Busca la cifra con flexibilidad (e.g. "2,3%" o "2.3 %")
        normalized = cifra_clave.replace(",", ".").replace(" ", "")
        cifra_ok = normalized.lower() in answer_lower.replace(",", ".").replace(" ", "")

    return {
        "fidelidad_fuente": fidelidad,
        "cifra_presente": cifra_ok,
        "longitud_chars": len(answer),
    }


def main():
    print("=" * 60)
    print("Financial AI — Evaluacion de 10 preguntas (RAG vs Agente)")
    print("=" * 60)

    # Verificar que el backend este vivo
    try:
        health = requests.get(f"{BASE_URL}/api/health", timeout=5).json()
        print(f"Backend OK — {health['chunks_indexed']} chunks indexados")
    except Exception as e:
        print(f"[ERROR] Backend no responde en {BASE_URL}: {e}")
        print("  Corre primero: python backend/app.py")
        return

    results = []

    for q_data in QUESTIONS:
        qid   = q_data["id"]
        q_txt = q_data["q"]
        print(f"\n{qid} [{q_data['tipo']}]: {q_txt[:60]}...")

        # Llamar a RAG
        print("  -> RAG...", end="", flush=True)
        rag_resp = call_endpoint("rag", q_txt)
        print(f" {rag_resp.get('_wall_ms', '?')}ms")

        # Llamar a Agente (con pausa para no saturar rate limit)
        time.sleep(2)
        print("  -> Agente...", end="", flush=True)
        agent_resp = call_endpoint("agent", q_txt)
        print(f" {agent_resp.get('_wall_ms', '?')}ms  web={agent_resp.get('web_search_used', '?')}")

        rag_answer   = rag_resp.get("answer", "")
        agent_answer = agent_resp.get("answer", "")

        rag_judge   = judge_response(rag_answer,   q_data["cifra_clave"], q_data["fuente_esperada"])
        agent_judge = judge_response(agent_answer, q_data["cifra_clave"], q_data["fuente_esperada"])

        results.append({
            "id":             qid,
            "tipo":           q_data["tipo"],
            "pregunta":       q_txt,
            "expected_winner": q_data["expected_winner"],
            "cifra_clave":    q_data["cifra_clave"],
            "fuente_esperada": q_data["fuente_esperada"],
            "rag": {
                "answer":          rag_answer,
                "latency_ms":      rag_resp.get("latency_ms"),
                "tokens":          rag_resp.get("tokens_used"),
                "chunks_used":     len(rag_resp.get("retrieved_chunks", [])),
                **rag_judge,
            },
            "agent": {
                "answer":          agent_answer,
                "latency_ms":      agent_resp.get("latency_ms"),
                "tokens":          agent_resp.get("tokens_used"),
                "web_used":        agent_resp.get("web_search_used"),
                "reasoning_steps": len(agent_resp.get("agent_reasoning", [])),
                "chunks_used":     len(agent_resp.get("retrieved_chunks", [])),
                **agent_judge,
            },
        })

    # Guardar JSON completo
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResultados guardados en {RESULTS_PATH}")

    # Resumen rapido
    print("\n" + "=" * 60)
    print("RESUMEN")
    print("=" * 60)
    rag_fidelidad   = sum(1 for r in results if r["rag"]["fidelidad_fuente"])
    agent_fidelidad = sum(1 for r in results if r["agent"]["fidelidad_fuente"])
    cifras_rag   = [r for r in results if r["cifra_clave"] and r["rag"]["cifra_presente"]]
    cifras_agent = [r for r in results if r["cifra_clave"] and r["agent"]["cifra_presente"]]
    n_cifras     = sum(1 for r in results if r["cifra_clave"])
    web_calls    = sum(1 for r in results if r["agent"]["web_used"])

    print(f"Fidelidad a fuente  — RAG: {rag_fidelidad}/10  |  Agente: {agent_fidelidad}/10")
    print(f"Cifras correctas    — RAG: {len(cifras_rag)}/{n_cifras}  |  Agente: {len(cifras_agent)}/{n_cifras}")
    print(f"Busquedas web usadas: {web_calls}/10")
    rag_lat   = [r["rag"]["latency_ms"] for r in results if r["rag"]["latency_ms"]]
    agent_lat = [r["agent"]["latency_ms"] for r in results if r["agent"]["latency_ms"]]
    if rag_lat:
        print(f"Latencia media RAG:   {sum(rag_lat)//len(rag_lat)}ms")
    if agent_lat:
        print(f"Latencia media Agente:{sum(agent_lat)//len(agent_lat)}ms")

if __name__ == "__main__":
    main()
