from fastapi import FastAPI, HTTPException, status
from fastapi.responses import RedirectResponse
import psycopg
from pydantic import BaseModel, Field
from app.chunker import chunk_text
from app.repository import ingest_document
from app.generator import generate_grounded_answer
from app.retriever import search_similar_chunks

app = FastAPI(title="AgentHelper")
DB_URL = "postgresql://admin:password@localhost:5432/agenthelper"

@app.get("/", include_in_schema=False)
def root_to_docs():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health_check():
    try:
        with psycopg.connect(DB_URL) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
        return {"status": "ok", "db": "connected"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"DB error: {e}")

# Modello di input: definisce i campi attesi nel corpo della richiesta POST /documents
class DocumentIngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255, description="Titolo del documento")
    source: str = Field(..., min_length=1, max_length=500, description="Fonte o nome file")
    content: str = Field(..., min_length=10, description="Testo da dividere in chunk e indicizzare")
    chunk_size: int = Field(default=700, ge=100, le=4000, description="Lunghezza target di ogni chunk")
    overlap: int = Field(default=120, ge=0, le=1000, description="Sovrapposizione tra chunk consecutivi")

# Modello di output: definisce ciò che l'API restituisce quando va a buon fine
class DocumentIngestResponse(BaseModel):
    document_id: str
    title: str
    source: str
    chunks_indexed: int

# status_code=201 codice HTTP per creare una nuova risorsa sul server
@app.post(
    "/documents",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_and_ingest_document(payload: DocumentIngestRequest) -> DocumentIngestResponse:
    # 1. Spezza il testo ricevuto in chunk con overlap
    try:
        chunks = chunk_text(
            text=payload.content,
            chunk_size=payload.chunk_size,
            overlap=payload.overlap,
        )
    except ValueError as exc:
        # Se overlap >= chunk_size o parametri non validi, restituisce 400 Bad Request
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="Nessun chunk generato: il testo non contiene contenuto utile",
        )

    # 2. Calcola gli embeddings e salva documento + chunk su PostgreSQL
    try:
        doc_id = ingest_document(
            title=payload.title,
            source=payload.source,
            chunks=chunks,
        )
    except Exception as exc:
        # Evita di far crashare il server senza messaggio chiaro in caso di errore API o DB
        raise HTTPException(
            status_code=500,
            detail=f"Errore durante l'indicizzazione del documento: {exc}",
        ) from exc

    # 3. Restituisce la conferma con l'ID generato da PostgreSQL e il numero di chunk salvati
    return DocumentIngestResponse(
        document_id=str(doc_id),
        title=payload.title,
        source=payload.source,
        chunks_indexed=len(chunks),
    )
class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000, description="Domanda sui documenti indicizzati")
    top_k: int = Field(default=4, ge=1, le=10, description="Numero di chunk da recuperare dal DB")


class CitationResponse(BaseModel):
    document_id: str
    title: str
    source: str
    chunk_index: int
    cosine_distance: float


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    # 1. Recupera i chunk più vicini semanticamente su PostgreSQL + pgvector
    try:
        retrieved = search_similar_chunks(
            question=payload.question,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Errore durante il recupero dei chunk: {exc}",
        ) from exc

    # 2. Genera la risposta ancorata ai chunk recuperati
    try:
        result = generate_grounded_answer(
            question=payload.question,
            chunks=retrieved,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Errore durante la generazione della risposta: {exc}",
        ) from exc

    # 3. Converte i dataclass interni nei modelli Pydantic di output
    return AskResponse(
        answer=result.answer,
        citations=[
            CitationResponse(
                document_id=c.document_id,
                title=c.title,
                source=c.source,
                chunk_index=c.chunk_index,
                cosine_distance=c.cosine_distance,
            )
            for c in result.citations
        ],
    )