# tests/test_core.py
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient

from app.chunker import chunk_text
from app.generator import generate_grounded_answer
from app.retriever import RetrievedChunk
from main import app

client = TestClient(app)


# --- 1. TEST SUL CHUNKER ---

def test_chunk_text_splits_with_overlap():
    text = "Parola " * 200  # 1400 caratteri circa
    chunks = chunk_text(text, chunk_size=500, overlap=100)

    assert len(chunks) >= 3
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1
    assert all(len(c.content) <= 500 for c in chunks)


def test_chunk_text_invalid_params_raise():
    with pytest.raises(ValueError):
        chunk_text("Testo valido", chunk_size=0, overlap=0)

    with pytest.raises(ValueError):
        chunk_text("Testo valido", chunk_size=100, overlap=100)


# --- 2. TEST SUL GENERATOR E SUL FALLBACK TRA MODELLI ---

def test_generator_without_chunks_returns_safe_message():
    result = generate_grounded_answer("Domanda qualsiasi?", chunks=[])
    assert result.citations == []
    assert "Non ho trovato informazioni" in result.answer


def test_generator_model_fallback_on_rate_limit(monkeypatch):
    """Simula un errore 429 sul primo modello e verifica che passi al secondo."""
    called_models: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, contents: str, config: dict):
            called_models.append(model)
            if len(called_models) == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
            return SimpleNamespace(text="Risposta valida dal secondo modello [Fonte 1].")

    fake_client = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr("app.generator.get_client", lambda: fake_client)

    sample_chunk = RetrievedChunk(
        document_id="doc-123",
        title="GDPR",
        source="gdpr.pdf",
        chunk_index=3,
        content="Ogni persona ha diritto alla protezione dei dati personali.",
        cosine_distance=0.21,
        rrf_score=0.032,
    )

    result = generate_grounded_answer("Qual è il diritto fondamentale?", [sample_chunk])

    assert len(called_models) == 2
    assert "Risposta valida dal secondo modello" in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].chunk_index == 3


# --- 3. TEST SUGLI ENDPOINT FASTAPI (VALIDAZIONE & MOCK) ---

def test_ask_rejects_empty_question():
    response = client.post("/ask", json={"question": "", "top_k": 4})
    assert response.status_code == 422  # Errore di validazione Pydantic


def test_ask_endpoint_with_mocked_pipeline(monkeypatch):
    fake_chunks = [
        RetrievedChunk(
            document_id="doc-123",
            title="GDPR",
            source="gdpr.pdf",
            chunk_index=3,
            content="Articolo 8 della Carta.",
            cosine_distance=0.20,
            rrf_score=0.033,
        )
    ]

    monkeypatch.setattr("main.search_similar_chunks", lambda question, top_k: fake_chunks)
    monkeypatch.setattr(
        "main.generate_grounded_answer",
        lambda question, chunks: SimpleNamespace(
            answer="Risposta di test [Fonte 1].",
            citations=[
                SimpleNamespace(
                    document_id="doc-123",
                    title="GDPR",
                    source="gdpr.pdf",
                    chunk_index=3,
                    cosine_distance=0.20,
                )
            ],
        ),
    )

    response = client.post("/ask", json={"question": "Cosa dice l'art. 8?", "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Risposta di test [Fonte 1]."
    assert len(body["citations"]) == 1