from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from src.config import BOOKS, CHUNKS_PATH, PDF_DIR, BookSpec

TOC_DOT_LEADER_RE = re.compile(r"\.\s*\.\s*\.")
CHAPTER_OPEN_RE = re.compile(r"^(\d{1,2})\s+([A-Z][A-Za-z0-9 ,&()/:'\-]+)$")
SECTION_RE = re.compile(r"^(\d{1,2}\.\d{1,2})\s+([A-Z].+)$")
APPENDIX_RE = re.compile(r"^(Appendix\s+[A-F])\b(.*)$", re.IGNORECASE)
SUBHEADING_SET = {
    "Summary",
    "Review Questions",
    "Exercises",
    "Problems",
    "Analysis",
    "Analysis Problems",
    "Design",
    "Design Problems",
    "Challenge",
    "Challenge Problems",
    "Simulation",
    "Computer Simulation",
    "Computer Simulation Problems",
}


def resolve_book_spec(pdf_path: Path) -> BookSpec:
    name = pdf_path.name.lower()
    for spec in BOOKS:
        if any(hint in name for hint in spec.filename_hints):
            return spec
    return BookSpec(short_id=pdf_path.stem, title=pdf_path.stem, filename_hints=())


def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\uf06e", "").replace("\u00a0", " ")
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        # Drop isolated printed footer page numbers
        if re.fullmatch(r"\d{1,3}", stripped):
            continue
        lines.append(stripped)

    # Join stacked fraction fragments cleanly while preserving paragraph breaks
    joined: list[str] = []
    for line in lines:
        if not line:
            joined.append("")
            continue
        joined.append(line)

    cleaned = "\n".join(joined)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_tables_markdown(page: fitz.Page) -> list[str]:
    """Extract tables via PyMuPDF find_tables() when available."""
    tables_md: list[str] = []
    try:
        finder = page.find_tables()
        for tbl in getattr(finder, "tables", []):
            rows = tbl.extract()
            if not rows or len(rows) < 2:
                continue
            header = [str(c or "").replace("\n", " ").strip() for c in rows[0]]
            md_lines = [
                "| " + " | ".join(header) + " |",
                "| " + " | ".join("---" for _ in header) + " |",
            ]
            for row in rows[1:]:
                cells = [str(c or "").replace("\n", " ").strip() for c in row]
                md_lines.append("| " + " | ".join(cells) + " |")
            tables_md.append("\n".join(md_lines))
    except Exception:
        pass
    return tables_md


def detect_heading(line: str) -> tuple[str | None, str | None]:
    """Return (heading_kind, heading_text) if line starts a chapter/section/appendix."""
    if not line or TOC_DOT_LEADER_RE.search(line) or len(line) > 100:
        return None, None
    if m := APPENDIX_RE.match(line):
        rest = m.group(2).strip(" :")
        return "appendix", f"{m.group(1)}: {rest}".strip(": ")
    if m := SECTION_RE.match(line):
        return "section", f"{m.group(1)} {m.group(2).strip()}"
    if m := CHAPTER_OPEN_RE.match(line):
        return "chapter", f"Chapter {m.group(1)}: {m.group(2).strip()}"
    if line in SUBHEADING_SET:
        return "subsection", line
    return None, None


def split_words_with_overlap(text: str, max_words: int = 380, overlap: int = 60) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def classify_chunk(text: str, section: str, has_table: bool) -> str:
    if has_table:
        return "table"
    sec_low = section.lower()
    if any(k in sec_low for k in ("exercise", "problem", "review question")):
        return "exercises"
    if re.search(r"\bExample\s+\d+\.\d+", text):
        return "example"
    if re.search(r"\(\d+\.\d+\)", text):
        return "equation_and_theory"
    return "text"


def ingest_pdf(pdf_path: Path, max_words: int = 380, overlap: int = 60) -> list[dict[str, Any]]:
    spec = resolve_book_spec(pdf_path)
    doc = fitz.open(pdf_path)

    current_chapter = "Front Matter"
    current_section = "Front Matter"
    records: list[dict[str, Any]] = []

    for page_idx in range(len(doc)):
        pdf_page = page_idx + 1  # 1-based PDF page for verifiable citations
        page = doc[page_idx]
        cleaned = clean_text(page.get_text("text"))
        tables = extract_tables_markdown(page)

        if not cleaned and not tables:
            continue

        # Split page content cleanly by detected section headings on this page
        segments: list[tuple[str, str, list[str]]] = []
        buf: list[str] = []

        for line in cleaned.split("\n"):
            kind, title = detect_heading(line)
            if kind and title:
                if buf and " ".join(buf).strip():
                    segments.append((current_chapter, current_section, buf))
                    buf = []
                if kind in ("chapter", "appendix"):
                    current_chapter = title
                    current_section = title
                else:
                    current_section = title
                buf.append(line)
            else:
                buf.append(line)

        if buf and " ".join(buf).strip():
            segments.append((current_chapter, current_section, buf))

        for seg_idx, (chap, sec, seg_lines) in enumerate(segments):
            seg_text = "\n".join(seg_lines).strip()
            if len(seg_text.split()) < 15:
                continue
            table_attached = False
            if tables and seg_idx == len(segments) - 1:
                seg_text = f"{seg_text}\n\n[Extracted Table]\n" + "\n\n".join(tables)
                table_attached = True

            for sub_idx, piece in enumerate(split_words_with_overlap(seg_text, max_words, overlap)):
                chunk_id = f"{spec.short_id}_p{pdf_page:03d}_s{seg_idx:02d}_c{sub_idx:02d}"
                records.append(
                    {
                        "chunk_id": chunk_id,
                        "document": spec.title,
                        "book_id": spec.short_id,
                        "source_file": pdf_path.name,
                        "chapter": chap,
                        "section": sec,
                        "page": pdf_page,
                        "chunk_type": classify_chunk(piece, sec, table_attached),
                        "text": piece,
                    }
                )

    doc.close()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and chunk Fiore electronics textbooks.")
    parser.add_argument("--pdf-dir", type=Path, default=PDF_DIR, help="Directory holding the textbook PDFs.")
    parser.add_argument("--out", type=Path, default=CHUNKS_PATH, help="Output chunks.jsonl path.")
    parser.add_argument("--max-words", type=int, default=380)
    parser.add_argument("--overlap", type=int, default=60)
    args = parser.parse_args()

    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {args.pdf_dir}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    all_chunks: list[dict[str, Any]] = []
    for pdf in pdfs:
        chunks = ingest_pdf(pdf, max_words=args.max_words, overlap=args.overlap)
        print(f"Extracted {len(chunks)} chunks from {pdf.name}")
        all_chunks.extend(chunks)

    with args.out.open("w", encoding="utf-8") as f:
        for row in all_chunks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(all_chunks)} total chunks to {args.out}")


if __name__ == "__main__":
    main()