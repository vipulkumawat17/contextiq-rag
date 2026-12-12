"""Read .txt, .md and .pdf files into plain text.

Every loader returns a Document with:
- source:   the file name, such as "refund-policy.md". It is the document's
            identity: uploading a file with the same name replaces the old one.
- title:    a friendly name (first "# heading" of a .md, the PDF's title, or the file name)
- text:     all the text
- sections: for PDFs, one (section, text) pair per page ("Page 1", ...).
            None for .txt and .md, which the chunker splits on headings itself.
"""
import io
from dataclasses import dataclass
from pathlib import Path

from .chunking import HEADING

SUPPORTED = (".txt", ".md", ".markdown", ".pdf")


@dataclass
class Document:
    source: str
    title: str
    text: str
    sections: list[tuple[str, str]] | None = None


def _decode(data: bytes) -> str:
    # "utf-8-sig" also removes the invisible BOM that Windows Notepad can add.
    return data.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")


def _load_text(name: str, data: bytes) -> Document:
    text = _decode(data)
    title = Path(name).stem
    if name.lower().endswith((".md", ".markdown")):
        m = HEADING.search(text)
        if m and m.group(1) == "#":  # use the first top-level "# Title"
            title = m.group(2).strip()
    return Document(source=name, title=title, text=text)


def _load_pdf(name: str, data: bytes) -> Document:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append((f"Page {number}", page_text))
    if not pages:
        raise ValueError(f"{name}: no text found. Scanned PDFs (images of text) need OCR, which we skip.")
    meta_title = ((reader.metadata.title if reader.metadata else None) or "").strip()
    if meta_title.lower() in ("", "untitled"):  # many PDFs have an empty or useless title
        meta_title = Path(name).stem
    return Document(
        source=name,
        title=meta_title,
        text="\n\n".join(t for _, t in pages),
        sections=pages,
    )


def load_bytes(name: str, data: bytes) -> Document:
    """Load a file from its name and raw bytes (Phase 5's upload endpoint uses this)."""
    lower = name.lower()
    if lower.endswith(".pdf"):
        doc = _load_pdf(name, data)
    elif lower.endswith(SUPPORTED):
        doc = _load_text(name, data)
    else:
        raise ValueError(f"{name}: unsupported file type. Use one of {', '.join(SUPPORTED)}")
    if not doc.text.strip():
        raise ValueError(f"{name}: the file is empty")
    return doc


def load_file(path: str | Path) -> Document:
    """Load a file from disk. The source is just the file name, not the full path."""
    path = Path(path)
    return load_bytes(path.name, path.read_bytes())