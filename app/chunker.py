from dataclasses import dataclass

#Una buona funzione di chunking non taglia mai a caso "a metà di una parola" se
#può fermarsi su uno spazio o un'andata a capo vicino al limite (chunk_size), e fa
#avanzare il cursore di chunk_size - overlap così il pezzo successivo eredita un po'
#di contesto dal precedente

@dataclass
class TextChunk:
    chunk_index: int
    content: str

def chunk_text(
        text: str,
        chunk_size: int = 700,
        overlap: int = 120,
) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size deve essere maggiore di 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap deve essere >= 0 e minore di chunk_size")

    clean_text = text.strip()
    if not clean_text:
        return []

    chunks: list[TextChunk] = []
    start = 0
    index = 0
    text_len = len(clean_text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Se non siamo alla fine del testo, proviamo a chiudere su spazio o a capo
        if end < text_len:
            split_pos = max(
                clean_text.rfind("\n", start + int(chunk_size*0.65), end),
                clean_text.rfind(" ", start + int(chunk_size*0.65), end),
            )
            if split_pos != -1 and split_pos > start:
                end = split_pos
        piece = clean_text[start:end].strip()
        if piece:
            chunks.append(TextChunk(chunk_index=index, content=piece))
            index += 1
        
        if end >= text_len:
            break

        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks