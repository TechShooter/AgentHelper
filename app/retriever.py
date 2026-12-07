# app/retriever.py
from dataclasses import dataclass
import psycopg
from google.genai import types
from app.embeddings import EMBEDDING_DIM, get_client
from app.repository import DB_URL


@dataclass
class RetrievedChunk:
    document_id: str
    title: str
    source: str
    chunk_index: int
    content: str
    cosine_distance: float
    rrf_score: float = 0.0  # Punteggio combinato (vettoriale + full-text)


def embed_query(query: str) -> list[float]:
    if not query.strip():
        raise ValueError("La domanda non può essere vuota")

    client = get_client()
    prompt = f"task: search result | content: {query.strip()}"

    response = client.models.embed_content(
        model="gemini-embedding-2",
        contents=prompt,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
    )

    if not response.embeddings or not response.embeddings[0].values:
        raise RuntimeError("Nessun embedding restituito per la domanda")

    return list(response.embeddings[0].values)


def search_similar_chunks(
    question: str,
    top_k: int = 4,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """
    Esegue una ricerca ibrida su PostgreSQL combinando:
    1. Similarità semantica (pgvector, distanza del coseno <=>)
    2. Ricerca lessicale esatta (tsvector + websearch_to_tsquery)
    Unisce le due classifiche tramite Reciprocal Rank Fusion (RRF).
    """
    if top_k < 1 or top_k > 20:
        raise ValueError("top_k deve essere compreso tra 1 e 20")

    query_vector = embed_query(question)
    clean_question = question.strip()

    # Prendiamo un pool più ampio per ciascuna classifica (es. max(top_k * 4, 20))
    # prima di fonderle con RRF, così i risultati migliori emergono meglio.
    candidate_limit = max(top_k * 4, 20)

    # CTE (Common Table Expressions) in PostgreSQL:
    # - vector_search: classifica i chunk per distanza del coseno
    # - keyword_search: classifica i chunk che contengono le parole chiave della query
    # - fused: unisce le due classifiche con FULL OUTER JOIN e calcola lo score RRF
    sql = """
        WITH vector_search AS (
            SELECT
                id,
                (embedding <=> %s::vector) AS cosine_distance,
                ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS rank_vec
            FROM chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        ),
        keyword_search AS (
            SELECT
                id,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(content_tsv, websearch_to_tsquery('simple', %s)) DESC
                ) AS rank_kw
            FROM chunks
            WHERE content_tsv @@ websearch_to_tsquery('simple', %s)
            LIMIT %s
        ),
        fused AS (
            SELECT
                COALESCE(v.id, k.id) AS chunk_id,
                v.cosine_distance,
                COALESCE(1.0 / (%s + v.rank_vec), 0.0)
                + COALESCE(1.0 / (%s + k.rank_kw), 0.0) AS rrf_score
            FROM vector_search AS v
            FULL OUTER JOIN keyword_search AS k ON v.id = k.id
        )
        SELECT
            c.document_id::text,
            d.title,
            d.source,
            c.chunk_index,
            c.content,
            COALESCE(f.cosine_distance, (c.embedding <=> %s::vector)) AS cosine_distance,
            f.rrf_score
        FROM fused AS f
        JOIN chunks AS c ON c.id = f.chunk_id
        JOIN documents AS d ON d.id = c.document_id
        ORDER BY f.rrf_score DESC
        LIMIT %s;
    """

    params = (
        query_vector,      # cosine_distance in vector_search
        query_vector,      # ROW_NUMBER ORDER BY in vector_search
        query_vector,      # ORDER BY finale di vector_search
        candidate_limit,   # LIMIT vector_search
        clean_question,    # ts_rank_cd in keyword_search
        clean_question,    # WHERE @@ in keyword_search
        candidate_limit,   # LIMIT keyword_search
        rrf_k,             # denominatore RRF vettoriale
        rrf_k,             # denominatore RRF testuale
        query_vector,      # fallback cosine_distance se il chunk arrivava solo da keyword_search
        top_k,             # LIMIT finale
    )

    results: list[RetrievedChunk] = []

    with psycopg.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    for doc_id, title, source, chunk_index, content, dist, rrf_score in rows:
        results.append(
            RetrievedChunk(
                document_id=doc_id,
                title=title,
                source=source,
                chunk_index=chunk_index,
                content=content,
                cosine_distance=float(dist),
                rrf_score=float(rrf_score),
            )
        )

    return results