import os
from uuid import UUID
from dotenv import load_dotenv
import psycopg
from app.chunker import TextChunk
from app.embeddings import embed_text

load_dotenv()
DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://admin:password@localhost:5432/agenthelper",
)


def ingest_document(title: str, source: str, chunks: list[TextChunk]) -> UUID:
    with psycopg.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (title, source)
                VALUES (%s, %s)
                RETURNING id;
                """,
                (title, source),
            )
            doc_id: UUID = cur.fetchone()[0]

            for chunk in chunks:
                vector = embed_text(chunk.content, task_prefix="retrieval document")
                cur.execute(
                    """
                    INSERT INTO chunks (document_id, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, %s::vector);
                    """,
                    (doc_id, chunk.chunk_index, chunk.content, vector),
                )

        conn.commit()

    return doc_id