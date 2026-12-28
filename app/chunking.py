"""Structure-aware chunking.

Rules:
1. Never mix two sections, so every chunk has one honest heading or page number.
2. Fill a chunk with whole paragraphs; split a paragraph only if it is too long,
   first by line (tables, lists), then by sentence, then by word.
3. Repeat the last sentence or so in the next chunk, so a fact that sits on a
   boundary is complete in at least one chunk.
"""

import re
from dataclasses import dataclass

from app.parsers import Section


@dataclass
class Chunk:
    doc: str
    index: int
    text: str
    heading: str = ""
    page: int | None = None

    @property
    def location(self) -> str:
        where = self.heading or (f"page {self.page}" if self.page else "")
        return f"{self.doc} > {where}" if where else self.doc

    @property
    def search_text(self) -> str:
        """What we index. The heading gives a short chunk the context it lacks."""
        return f"{self.location}\n{self.text}"


def _words(text: str) -> int:
    return len(text.split())


def _split_long(text: str, limit: int) -> list[str]:
    """Break text into pieces of at most `limit` words at the gentlest border."""
    if _words(text) <= limit:
        return [text]
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) > 1:
        return _pack(lines, "\n", limit)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 1:
        return _pack(sentences, " ", limit)
    words = text.split()
    return [" ".join(words[i : i + limit]) for i in range(0, len(words), limit)]


def _pack(parts: list[str], separator: str, limit: int) -> list[str]:
    """Join neighbouring parts for as long as they fit."""
    packed: list[str] = []
    for part in (piece for p in parts for piece in _split_long(p, limit)):
        if packed and _words(packed[-1]) + _words(part) <= limit:
            packed[-1] += separator + part
        else:
            packed.append(part)
    return packed


def _tail(text: str, limit: int) -> str:
    """The last whole sentences of text, up to `limit` words."""
    kept: list[str] = []
    for sentence in reversed(re.split(r"(?<=[.!?])\s+|\n+", text)):
        if _words(" ".join([sentence, *kept])) > limit:
            break
        kept.insert(0, sentence)
    return " ".join(kept).strip()


def chunk_sections(
    doc: str, sections: list[Section], chunk_words: int, overlap_words: int
) -> list[Chunk]:
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")

    chunks: list[Chunk] = []
    piece_limit = chunk_words - overlap_words  # leaves room for the overlap
    for section in sections:
        pieces = [
            piece
            for paragraph in re.split(r"\n\s*\n", section.text)
            if paragraph.strip()
            for piece in _split_long(paragraph.strip(), piece_limit)
        ]
        current: list[str] = []

        def emit() -> None:
            text = "\n\n".join(current)
            chunks.append(Chunk(doc, len(chunks), text, section.heading, section.page))

        for piece in pieces:
            if current and _words(" ".join([*current, piece])) > chunk_words:
                emit()
                tail = _tail(current[-1], overlap_words)
                current = [tail] if tail else []
            current.append(piece)
        if current:
            emit()
    return chunks
