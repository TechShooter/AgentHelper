CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE, --evita chunk orfani se si elimina o re-indicizza un documento
    chunk_index INTEGER NOT NULL, --Indica la posizione del blocco dentro il documento originale. Permette di ricostruire l'ordine o recuperare il chunk adiacente (chunk_index - 1 o + 1) se un chunk spezza a metà una spiegazione, dando più contesto al modello.
    content TEXT NOT NULL,
    --dimensione 768 o 1536 a seconda del modello di embedding. 768 dimensioni occupano meno RAM/disco e cercano più velocemente di 3072. Molti modelli moderni usano la tecnica Matryoshka (puoi ridurre il vettore a 768 dimensioni perdendo pochissima precisione.
    embedding VECTOR(768) NOT NULL,
    -- Colonna generata automaticamente per ricerca full-text (es. configurazione 'italian' o 'simple')
    content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED, --tsvector (Text Search Vector): tipo di dato nativo di Postgres per la ricerca full-text (per parole chiave esatte). Prende il testo del chunk, lo scompone nelle radici delle parole (lexemes) e ne salva la posizione. Serve per fare ricerca ibrida: gli embedding capiscono i sinonimi ("auto" ≈ "macchina"), ma faticano con codici esatti o sigle tecniche (es. Art. 17 o ERR_502), dove tsvector è precisissimo
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, chunk_index)
); --Avere sia embedding (con indice HNSW su distanza del coseno vector_cosine_ops) sia content_tsv (indice GIN) permetterà la ricerca ibrida senza aggiungere un secondo database

-- Indici utili per performance
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv ON chunks USING GIN(content_tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);