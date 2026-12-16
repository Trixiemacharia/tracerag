"""Load single files or whole directories into ParsedDocument objects."""
import hashlib
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from tracerag.ingestion.models import (
    DuplicateSkip,
    IngestionError,
    LoadFailure,
    LoadResult,
    ParsedDocument,
    ParsedPage,
    UnsupportedDocumentError,
)
from tracerag.ingestion.parsers import parse_markdown, parse_pdf

logger = logging.getLogger(__name__)

PARSERS: dict[str, Callable[[Path], list[ParsedPage]]] = {
    ".pdf": parse_pdf,
    ".md": parse_markdown,
    ".markdown": parse_markdown,
}


def compute_document_id(path: Path) -> str:
    """Hash of the file's bytes (first 16 hex chars of SHA-256).

    Depends only on content, so ingestion is reproducible and duplicates are
    detectable even when files are renamed or moved.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _timestamp(now: datetime | None) -> str:
    return (now or datetime.now(UTC)).isoformat(timespec="seconds")


def load_document(
    path: str | Path,
    *,
    source_root: Path | None = None,
    now: datetime | None = None,
) -> ParsedDocument:
    """Parse one file. Raises FileNotFoundError or an IngestionError subclass."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    parser = PARSERS.get(suffix)
    if parser is None:
        raise UnsupportedDocumentError(str(path), f"unsupported file type '{suffix}'")

    pages = parser(path)
    source = path.relative_to(source_root).as_posix() if source_root else str(path)
    document = ParsedDocument(
        document_id=compute_document_id(path),
        document_name=path.name,
        source=source,
        file_type=suffix.lstrip("."),
        pages=tuple(pages),
        ingestion_timestamp=_timestamp(now),
    )
    # Log identifiers and counts only, never document text.
    logger.info(
        "loaded document id=%s name=%s pages=%d",
        document.document_id,
        document.document_name,
        len(document.pages),
    )
    return document


def load_directory(directory: str | Path, *, now: datetime | None = None) -> LoadResult:
    """Load every file under a directory without letting one bad file stop the batch.

    Files are processed in sorted order so results (including which copy of a
    duplicate is kept) are deterministic. Hidden files are ignored.
    """
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(root)

    batch_time = now or datetime.now(UTC)  # one timestamp per batch
    result = LoadResult(documents=[], failures=[], duplicates=[])
    seen: dict[str, str] = {}  # document_id -> source of the copy we kept

    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        try:
            document = load_document(path, source_root=root, now=batch_time)
        except IngestionError as exc:
            logger.warning("skipped %s: %s", relative.as_posix(), exc.reason)
            result.failures.append(LoadFailure(path=relative.as_posix(), reason=exc.reason))
            continue

        if document.document_id in seen:
            logger.info("duplicate content skipped: %s", relative.as_posix())
            result.duplicates.append(
                DuplicateSkip(skipped=document.source, kept=seen[document.document_id])
            )
            continue
        seen[document.document_id] = document.source
        result.documents.append(document)

    return result
