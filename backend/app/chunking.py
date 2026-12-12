"""Cut a document into chunks of about 1000 tokens, with 150 tokens of overlap.

Why chunk at all?
- An embedding is one vector for the whole text. One vector for a 30-page
  PDF would blur every topic together, so search could not find the one
  paragraph that answers a question.
- Small, focused chunks give sharp vectors, and Phase 4 can send just the
  best 4 chunks to the LLM instead of the whole file.

How it works, in 3 steps:
1. split_sections(): split on markdown headings (# Title), so a chunk never
   mixes two sections, and each chunk remembers its section name.
2. _split_recursive(): break each section into small pieces (at most 150
   tokens) at natural places: paragraphs first, then lines, then
   sentences, then words.
3. _merge(): glue pieces back together until the next one would pass the
   size limit. The next chunk starts with the last ~150 tokens of the
   previous one (the overlap), so a sentence cut at a border is still
   whole in at least one chunk.
"""
import re
import uuid
from dataclasses import dataclass, field

from .tokens import count_tokens, split_by_tokens

# Best split points first: paragraph, line, sentence, clause, word.
SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]

# A markdown heading line, such as "## Refunds".
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)

# A fixed namespace, so the same (source, chunk_index) always gives the same id.
ID_NAMESPACE = uuid.UUID("3b8f2c71-5e0a-4d9b-a6c4-81f07d2e9b55")


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


def chunk_id(source: str, chunk_index: int) -> str:
    """The id comes from the file name and the chunk's position, not its text.

    Re-uploading "policy.md" gives chunk 0 the same id as last time, so the
    upsert overwrites it even if its text changed.
    """
    return str(uuid.uuid5(ID_NAMESPACE, f"{source}::{chunk_index}"))


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split on markdown headings. Returns [(section_title, section_text), ...].

    Text before the first heading gets the section title "".
    A file with no headings comes back as one section.
    """
    matches = list(HEADING.finditer(text))
    if not matches:
        return [("", text)]
    sections = []
    intro = text[: matches[0].start()]
    if intro.strip():
        sections.append(("", intro))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((m.group(2).strip(), text[m.start() : end]))
    return sections


def _split_recursive(text: str, size: int, seps: list[str]) -> list[str]:
    """Break text into pieces of at most `size` tokens, at the best split point available."""
    if count_tokens(text) <= size:
        return [text]
    sep = next((s for s in seps if s in text), None)
    if sep is None:  # one giant "word": cut it by token count
        return split_by_tokens(text, size)
    finer = seps[seps.index(sep) + 1 :]
    parts = text.split(sep)
    pieces: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")  # keep the separator
        if not piece:
            continue
        if count_tokens(piece) > size:
            pieces.extend(_split_recursive(piece, size, finer))
        else:
            pieces.append(piece)
    return pieces


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    """Glue pieces into chunks of up to `size` tokens, repeating ~`overlap` tokens between chunks."""
    chunks: list[str] = []
    window: list[tuple[str, int]] = []  # (piece, its token count)
    total = 0
    for piece in pieces:
        n = count_tokens(piece)
        if window and total + n > size:
            chunks.append("".join(p for p, _ in window).strip())
            # Drop pieces from the front until only the overlap is left
            # (and the new piece fits).
            while window and (total > overlap or total + n > size):
                total -= window.pop(0)[1]
        window.append((piece, n))
        total += n
    if window:
        chunks.append("".join(p for p, _ in window).strip())
    return [c for c in chunks if c]


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Plain text in, list of chunk strings out."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than the chunk size")
    # Pieces are at most `overlap` tokens (about a sentence or two), so the
    # overlap can be built from whole pieces. With 1000-token pieces, a big
    # last paragraph would not fit in 150 tokens and the overlap would be empty.
    piece_size = overlap if overlap > 0 else size
    return _merge(_split_recursive(text, piece_size, SEPARATORS), size, overlap)


def build_chunks(
    text: str,
    source: str,
    title: str | None = None,
    sections: list[tuple[str, str]] | None = None,
    size: int = 1000,
    overlap: int = 150,
) -> list[Chunk]:
    """Chunk one document and attach metadata to every chunk.

    source:   stable name of the document (the file name). Same source = same document.
    title:    a friendly name to show in answers.
    sections: already split sections, such as PDF pages. If None, we split on headings.
    """
    title = title or source
    if sections is None:
        sections = split_sections(text)
    chunks: list[Chunk] = []
    for section, body in sections:
        for piece in chunk_text(body, size, overlap):
            idx = len(chunks)  # counts across the whole document: 0, 1, 2, ...
            chunks.append(
                Chunk(
                    id=chunk_id(source, idx),
                    text=piece,
                    metadata={
                        "source": source,
                        "title": title,
                        "section": section,
                        "chunk_index": idx,
                        "text": piece,
                        "token_count": count_tokens(piece),
                    },
                )
            )
    return chunks