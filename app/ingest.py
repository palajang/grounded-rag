"""Keep the index in step with the docs folder.

sync() can be run as often as you like: unchanged files are skipped, edited
files are replaced, and files you deleted disappear from the index.
"""

import hashlib
import logging
from pathlib import Path

from app.chunking import chunk_sections
from app.config import Settings
from app.models import Embedder
from app.parsers import SUPPORTED, parse_file
from app.store import Store

log = logging.getLogger(__name__)


def _version(path: Path, settings: Settings) -> str:
    """Changes when the file changes OR when the settings that shape chunks do."""
    recipe = f"{settings.embedding_model}|{settings.chunk_words}|{settings.overlap_words}"
    return hashlib.sha256(path.read_bytes() + recipe.encode()).hexdigest()[:16]


def sync(settings: Settings, store: Store, embedder: Embedder) -> dict:
    root = settings.docs_dir
    if not root.is_dir():
        # Stop here: treating a wrong path as "no files" would wipe the index.
        raise FileNotFoundError(f"Docs folder not found: {root.resolve()}")
    files = {
        p.relative_to(root).as_posix(): p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith(("~$", "."))
    }
    indexed = store.documents()
    report = {"indexed": {}, "unchanged": [], "removed": [], "failed": {}}

    for doc, path in files.items():
        version = _version(path, settings)
        if doc in indexed and indexed[doc]["versions"] == {version}:
            report["unchanged"].append(doc)
            continue
        try:
            sections = parse_file(path)
            chunks = chunk_sections(
                doc, sections, settings.chunk_words, settings.overlap_words
            )
            if not chunks:
                raise ValueError("no text found (a scanned PDF needs OCR first)")
        except Exception as error:  # one bad file must not stop the rest
            log.warning("Could not read %s: %s", doc, error)
            report["failed"][doc] = str(error)
            continue
        vectors = embedder.embed_documents([c.search_text for c in chunks])
        store.replace_document(doc, version, chunks, vectors)
        report["indexed"][doc] = len(chunks)

    for doc in indexed.keys() - files.keys():
        store.delete_document(doc)
        report["removed"].append(doc)
    return report
