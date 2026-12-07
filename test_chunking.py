# test_chunking.py
from app.pdf_loader import extract_pdf_text
from app.chunker import chunk_text

full_text = extract_pdf_text("sample_docs/GDPR UE 2016 ita.pdf")
chunks = chunk_text(full_text, chunk_size=700, overlap=120)

print(f"Totale caratteri estratti: {len(full_text)}")
print(f"Totale chunk generati: {len(chunks)}\n")

for c in chunks[:4]:
    print(f"--- CHUNK {c.chunk_index} (lunghezza: {len(c.content)} chars) ---")
    print(c.content[:350])
    print("...\n")