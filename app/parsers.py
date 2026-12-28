"""Turn files into sections: text plus where it came from (heading path, page)."""

import re
from dataclasses import dataclass
from pathlib import Path

import docx
from pypdf import PdfReader

SUPPORTED = {".md", ".txt", ".pdf", ".docx"}


@dataclass
class Section:
    text: str
    heading: str = ""  # e.g. "Travel policy > Hotels"
    page: int | None = None  # PDFs only


class HeadingTracker:
    """Remembers the current heading path as we walk through a document."""

    def __init__(self) -> None:
        self.stack: list[tuple[int, str]] = []

    def push(self, level: int, title: str) -> None:
        self.stack = [(lvl, t) for lvl, t in self.stack if lvl < level]
        self.stack.append((level, title))

    @property
    def path(self) -> str:
        return " > ".join(title for _, title in self.stack)


def _parse_lines(items) -> list[Section]:
    """items yields (heading_level or 0, text)."""
    tracker, sections, buffer = HeadingTracker(), [], []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append(Section(text=text, heading=tracker.path))
        buffer.clear()

    for level, text in items:
        if level:
            flush()
            tracker.push(level, text)
        else:
            buffer.append(text)
    flush()
    return sections


def parse_markdown(path: Path) -> list[Section]:
    def items():
        in_code = False
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lstrip().startswith("```"):
                in_code = not in_code
            match = None if in_code else re.match(r"^(#{1,6})\s+(.+?)\s*#*$", line)
            yield (len(match[1]), match[2]) if match else (0, line)

    return _parse_lines(items())


def parse_docx(path: Path) -> list[Section]:
    def items():
        for block in docx.Document(str(path)).iter_inner_content():
            if hasattr(block, "rows"):  # a table: one line per row
                rows = [" | ".join(c.text.strip() for c in r.cells) for r in block.rows]
                yield 0, "\n".join(rows) + "\n"
                continue
            style = block.style.name if block.style is not None else ""
            match = re.match(r"Heading (\d)", style)
            if match and block.text.strip():
                yield int(match[1]), block.text.strip()
            elif style == "Title" and block.text.strip():
                yield 1, block.text.strip()
            else:
                yield 0, block.text + "\n"

    return _parse_lines(items())


def parse_pdf(path: Path) -> list[Section]:
    sections = []
    for number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section(text=text, page=number))
    return sections


def parse_file(path: Path) -> list[Section]:
    suffix = path.suffix.lower()
    if suffix == ".md":
        return parse_markdown(path)
    if suffix == ".docx":
        return parse_docx(path)
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        return [Section(text=text)] if text else []
    raise ValueError(f"Unsupported file type: {suffix}")
