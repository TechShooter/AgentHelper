# AgentHelper — Hybrid RAG Backend API

Backend REST sviluppato in **Python** e **FastAPI** per l'indicizzazione di documenti e la generazione di risposte ancorate alle fonti (*Retrieval-Augmented Generation*), basato su **PostgreSQL (`pgvector`)** e **Google Gemini API**.

![Architettura AgentHelper](docs/AgentHelper.jpg)

## Funzionalità principali

* **Ingestione e Chunking (`POST /documents`):** suddivisione dei testi in chunk con overlap configurabile per preservare il contesto tra blocchi adiacenti, oltre a utility per estrazione e pulizia di PDF (`pypdf`).
* **Embedding e Persistenza su PostgreSQL:** generazione di vettori a 768 dimensioni tramite `gemini-embedding-2` e salvataggio su PostgreSQL con estensione `pgvector` (indice HNSW su distanza del coseno) e colonna `tsvector` indicizzata con GIN.
* **Hybrid Search con Reciprocal Rank Fusion (RRF):** combinazione in SQL tra ricerca semantica vettoriale (`<=>`) e ricerca lessicale full-text (`websearch_to_tsquery`) per bilanciare comprensione del contesto e precisione su sigle/riferimenti esatti.
* **Generazione Grounded & Model Fallback (`POST /ask`):** sintesi della risposta vincolata esclusivamente ai chunk recuperati, con citazioni puntuali e catena di fallback automatica tra modelli Gemini in caso di rate limit o indisponibilità.

## Stack Tecnologico

* **Backend & API:** Python, FastAPI, Pydantic, Uvicorn
* **Database & Ricerca:** PostgreSQL, `pgvector` (HNSW), Full-Text Search (`tsvector` + GIN), `psycopg`
* **AI / LLM:** Google Gemini API (`google-genai`)
* **Infrastruttura & Testing:** Docker, Docker Compose, `pytest`

## Struttura del progetto

```text
AgentHelper/
├── app/
│   ├── pdf_loader.py    # Estrazione testo da PDF e rimozione intestazioni ripetute
│   ├── chunker.py       # Suddivisione del testo in chunk con overlap
│   ├── embeddings.py    # Client Gemini API e generazione embedding (768 dim)
│   ├── repository.py    # Persistenza documenti e chunk su PostgreSQL
│   ├── retriever.py     # Hybrid Search (pgvector + tsvector) con RRF
│   └── generator.py     # Generazione grounded con citazioni e model fallback
├── tests/               # Suite di test automatici con pytest
├── main.py              # Entrypoint FastAPI (/health, /documents, /ask)
├── init.sql             # Schema database, estensione pgvector e indici
├── docker-compose.yml   # Container PostgreSQL + pgvector
├── requirements.txt     # Dipendenze Python
└── .env.example         # Variabili d'ambiente richieste