from pathlib import Path
from pypdf import PdfReader
import re
from collections import Counter

def extract_pdf_text(pdf_path: str | Path, min_repeat_ratio: float = 0.4) -> str:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF non trovato: {path}")

    reader = PdfReader(path)
    total_pages = len(reader.pages)
    if total_pages == 0:
        return ""

    # 1. Estrae le righe di ogni pagina
    raw_pages_lines: list[list[str]] = []
    line_page_counts: Counter[str] = Counter()

    for page in reader.pages:
        raw_text = page.extract_text() or ""
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        raw_pages_lines.append(lines)

        #Conta in quante pagine diverse compare ogni riga
        for unique_line in set(lines):
            if len(unique_line) >= 10: #evita di cancellare numeri o sigle brevi
                line_page_counts[unique_line] += 1

    # 2. Identifica le righe ripetitive (es. intestazioni/piè di pagina)
    repeat_thresold = max(2, int(total_pages * min_repeat_ratio))
    repeated_lines = {
        line for line, count in line_page_counts.items() if count >= repeat_thresold
    }

    # 3. Ricostruisce il testo filtrando le righe ripetitive
    pages_text: list[str] = []
    for page_num, lines in enumerate(raw_pages_lines, start=1):
        filtered_lines = [line for line in lines if line not in repeated_lines]
        joined = "\n".join(filtered_lines)
        cleaned = re.sub(r"[ \t]+", " ", joined)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        if cleaned:
            pages_text.append(f"[Pagina {page_num}]\n{cleaned}")


    return "\n\n".join(pages_text)