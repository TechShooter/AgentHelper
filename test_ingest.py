import time
import psycopg
from app.chunker import chunk_text
from app.embeddings import embed_text
from app.pdf_loader import extract_pdf_text
from app.repository import DB_URL, ingest_document

full_text = extract_pdf_text("sample_docs/GDPR UE 2016 ita.pdf")
chunks = chunk_text(full_text, chunk_size=700, overlap=120)

sample_chunks = chunks[:15]
doc_id = ingest_document(
    title="GDPR Regolamento UE 2016/679",
    source="GDPR UE 2016 ita.pdf",
    chunks=sample_chunks,
)
print(f"Inserito documento {doc_id} con {len(sample_chunks)} chunk.")

# Piccola pausa per sicurezza sui rate limit del free tier
time.sleep(1)

query = "Quali sono i diritti fondamentali legati alla protezione dei dati personali?"
query_vec = embed_text(query, task_prefix="search result")

with psycopg.connect(DB_URL) as conn:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT chunk_index, content, (embedding <=> %s::vector) AS cosine_distance
            FROM chunks
            WHERE document_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 3;
            """,
            (query_vec, doc_id, query_vec),
        )
        rows = cur.fetchall()

for idx, content, dist in rows:
    print(f"\n[Chunk {idx} | distanza coseno: {dist:.4f}]")
    print(content[:250])