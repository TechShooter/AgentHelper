import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM = 768

_client: genai.Client | None = None

def get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY non impostata nel file .env")
        _client = genai.Client(api_key=api_key)
    return _client

def embed_text(text: str, task_prefix: str = "retrieval document") -> list[float]:
    if not text.strip():
        raise ValueError("Impossibile calcolare embedding su testo vuoto")

    client = get_client()
    prompt = f"task: {task_prefix} | content: {text}" if task_prefix else text

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=prompt,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
    )

    if not response.embeddings or not response.embeddings[0].values:
        raise RuntimeError("Risposta embedding vuota da Gemini API")

    return list(response.embeddings[0].values)