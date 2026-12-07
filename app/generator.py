# app/generator.py
from dataclasses import dataclass
from app.embeddings import get_client
from app.retriever import RetrievedChunk

GENERATION_MODELS: list[str] = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
]


@dataclass
class Citation:
    document_id: str
    title: str
    source: str
    chunk_index: int
    cosine_distance: float


@dataclass
class AskResult:
    answer: str
    citations: list[Citation]
    model_used: str | None = None


def _is_retryable_model_error(exc: Exception) -> bool:
    """Riconosce rate limit (429), quota esaurita o indisponibilità temporanea (5xx/timeout)."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in {429, 500, 502, 503, 504}:
        return True

    msg = str(exc).lower()
    retry_markers = (
        "429",
        "resource_exhausted",
        "quota",
        "rate limit",
        "too many requests",
        "503",
        "unavailable",
        "overloaded",
        "deadline exceeded",
        "timed out",
    )
    return any(marker in msg for marker in retry_markers)


def generate_grounded_answer(question: str, chunks: list[RetrievedChunk]) -> AskResult:
    if not chunks:
        return AskResult(
            answer="Non ho trovato informazioni pertinenti nei documenti indicizzati per rispondere alla domanda.",
            citations=[],
            model_used=None,
        )

    context_blocks: list[str] = []
    citations: list[Citation] = []

    for idx, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Fonte {idx} | Documento: {chunk.title} | Origine: {chunk.source} | Chunk #{chunk.chunk_index}]\n"
            f"{chunk.content}"
        )
        citations.append(
            Citation(
                document_id=chunk.document_id,
                title=chunk.title,
                source=chunk.source,
                chunk_index=chunk.chunk_index,
                cosine_distance=chunk.cosine_distance,
            )
        )

    context_text = "\n\n---\n\n".join(context_blocks)

    system_instruction = (
        "Sei un assistente tecnico preciso. Rispondi alla domanda dell'utente basandoti "
        "ESCLUSIVAMENTE sul contesto fornito qui sotto. "
        "Se il contesto non contiene informazioni sufficienti per rispondere con certezza, "
        "dillo chiaramente senza inventare nulla. "
        "Quando usi un'informazione, indica il riferimento come [Fonte 1], [Fonte 2], ecc. "
        "Rispondi nella stessa lingua della domanda."
    )

    user_prompt = (
        f"CONTESTO:\n{context_text}\n\n"
        f"DOMANDA:\n{question.strip()}"
    )

    client = get_client()
    last_error: Exception | None = None

    for model_name in GENERATION_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config={"system_instruction": system_instruction, "temperature": 0.2},
            )
            answer_text = (response.text or "").strip()
            if not answer_text:
                answer_text = "Il modello non ha restituito una risposta testuale."

            return AskResult(
                answer=answer_text,
                citations=citations,
                model_used=model_name,
            )
        except Exception as exc:
            last_error = exc
            if _is_retryable_model_error(exc):
                # Passa al modello successivo della lista
                continue
            # Errore non recuperabile con un altro modello (es. chiave API o richiesta non valida)
            raise

    raise RuntimeError(
        f"Tutti i modelli configurati ({GENERATION_MODELS}) hanno fallito. Ultimo errore: {last_error}"
    ) from last_error