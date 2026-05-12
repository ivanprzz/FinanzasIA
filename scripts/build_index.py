"""
build_index.py — Extrae texto de los PDFs y construye el índice de embeddings.
Correr una sola vez antes de levantar el backend.

Uso:
    python scripts/build_index.py
"""

import os, sys, json, pickle, base64, time
import fitz  # PyMuPDF
import numpy as np
from openai import OpenAI

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

PDF_SOURCES = [
    ("pdf1_ocde.pdf",          "OCDE_2025"),
    ("pdf2_banco_central.pdf", "BancoCentral_2025"),
]

CHUNK_SIZE    = 600   # caracteres por chunk
CHUNK_OVERLAP = 100   # overlap entre chunks consecutivos
MIN_CHUNK_LEN = 80    # descartar chunks muy cortos (headers, números solos)


def extract_text_with_vision(page_pixmap, client) -> str:
    """Extrae texto y describe gráficos/tablas usando GPT-4o-mini."""
    img_data = page_pixmap.tobytes("png")
    base64_image = base64.b64encode(img_data).decode("utf-8")
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": "Transcribe todo el texto de esta diapositiva y describe detalladamente todos los gráficos, tablas y cifras financieras. Sé muy preciso con los números y porcentajes. Si no hay gráficos ni tablas, solo transcribe el texto. Tu respuesta será usada para RAG financiero."
                        },
                        {
                            "type": "image_url", 
                            "image_url": {"url": f"data:image/png;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            max_tokens=800,
            temperature=0.0
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"      [Error en visión API: {e}]")
        return ""

def extract_chunks(pdf_path: str, source_name: str) -> list[dict]:
    """Extrae texto de un PDF usando visión y lo divide en chunks con overlap."""
    doc = fitz.open(pdf_path)
    chunks = []
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    
    for page_num, page in enumerate(doc, start=1):
        print(f"    Procesando página {page_num}/{len(doc)}...", end="\r")
        raw_text = page.get_text().strip()
        
        # Usar visión para capturar tablas y gráficos
        pix = page.get_pixmap(dpi=150)
        vision_text = extract_text_with_vision(pix, client)
        time.sleep(1)  # evita rate limit de TPM en gpt-4o-mini
        
        # Preferir el texto enriquecido por visión. Si falla, fallback al texto plano.
        text = vision_text if vision_text else raw_text
        
        if len(text) < MIN_CHUNK_LEN:
            continue
            
        # Dividir en chunks
        step = CHUNK_SIZE - CHUNK_OVERLAP
        for i, start in enumerate(range(0, len(text), step)):
            chunk_text = text[start:start + CHUNK_SIZE]
            if len(chunk_text) < MIN_CHUNK_LEN:
                continue
            chunks.append({
                "id":     f"{source_name}_p{page_num}_c{i}",
                "source": source_name,
                "page":   page_num,
                "text":   chunk_text,
            })
    print() # Nueva línea después del progreso
    doc.close()
    return chunks


def build_embeddings_index(chunks: list[dict]):
    """Construye y guarda el índice de embeddings."""
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    texts = [c["text"] for c in chunks]
    
    print(f"Obteniendo embeddings para {len(texts)} chunks...")
    response = client.embeddings.create(
        input=texts,
        model="text-embedding-3-small"
    )
    
    embeddings = [data.embedding for data in response.data]
    matrix = np.array(embeddings)

    with open(os.path.join(DATA_DIR, "embeddings_matrix.pkl"), "wb") as f:
        pickle.dump(matrix, f)
    with open(os.path.join(DATA_DIR, "chunks_meta.pkl"), "wb") as f:
        pickle.dump(chunks, f)
    with open(os.path.join(DATA_DIR, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return matrix


def main():
    print("=" * 60)
    print("Financial AI — Construcción del índice")
    print("=" * 60)

    all_chunks = []
    for pdf_file, source_name in PDF_SOURCES:
        path = os.path.join(DATA_DIR, pdf_file)
        if not os.path.exists(path):
            print(f"[ERROR] No encontrado: {path}")
            print("  Coloca los PDFs en la carpeta data/ antes de indexar.")
            sys.exit(1)

        print(f"\nExtrayendo: {pdf_file}")
        chunks = extract_chunks(path, source_name)
        print(f"  -> {len(chunks)} chunks generados")
        all_chunks.extend(chunks)

    print(f"\nTotal de chunks: {len(all_chunks)}")
    print("Construyendo índice de embeddings...")
    matrix = build_embeddings_index(all_chunks)
    print(f"  -> Matriz: {matrix.shape[0]} documentos x {matrix.shape[1]} dimensiones")

    # Test rápido de búsqueda
    print("\nTest de búsqueda:")
    from sklearn.metrics.pairwise import cosine_similarity
    import pickle as pk
    
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    with open(os.path.join(DATA_DIR, "embeddings_matrix.pkl"), "rb") as f:
        mat = pk.load(f)

    test_queries = [
        "inflación Chile 2025",
        "crecimiento PIB",
        "TPM tasa política monetaria",
    ]

    for q in test_queries:
        res = client.embeddings.create(input=[q], model="text-embedding-3-small")
        q_vec = np.array(res.data[0].embedding).reshape(1, -1)
        sims  = cosine_similarity(q_vec, mat)[0]
        top_i = int(np.argmax(sims))
        print(f"  '{q}' -> [{all_chunks[top_i]['source']} p{all_chunks[top_i]['page']}] "
              f"sim={sims[top_i]:.3f}")

    print("\n[OK] Indice listo. Ahora corre: python backend/app.py")


if __name__ == "__main__":
    main()
