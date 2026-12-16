"""Data models and errors for document ingestion.

Ingestion deliberately does NOT depend on LangChain. It produces plain,
immutable objects; the chunker (Step 2) converts them into whatever the
splitter needs. That keeps parsing testable on its own and keeps us free to
swap frameworks later.
"""
from dataclasses import dataclass


class IngestionError(Exception):
    """Base class for expected, per-file ingestion problems."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


class UnsupportedDocumentError(IngestionError):
    """File type we do not parse."""


class EmptyDocumentError(IngestionError):
    """File parsed fine but contains no extractable text (e.g. scanned PDF)."""


class MalformedDocumentError(IngestionError):
    """File is corrupt, encrypted, or not decodable."""


@dataclass(frozen=True)
class ParsedPage:
    text: str
    page_number: int | None  # 1-based PHYSICAL index for PDFs; None for Markdown
    page_label: str | None = None  # printed label found in the header/footer (e.g. "2", "iv")


@dataclass(frozen=True)
class ParsedDocument:
    document_id: str  # content hash: identical bytes -> identical id, regardless of filename
    document_name: str
    source: str
    file_type: str
    pages: tuple[ParsedPage, ...]
    ingestion_timestamp: str  # ISO-8601 UTC


@dataclass(frozen=True)
class LoadFailure:
    path: str
    reason: str


@dataclass(frozen=True)
class DuplicateSkip:
    skipped: str
    kept: str


@dataclass
class LoadResult:
    documents: list[ParsedDocument]
    failures: list[LoadFailure]
    duplicates: list[DuplicateSkip]
