from dataclasses import dataclass


class ChunkingError(Exception):
    """Raised when chunks cannot be traced back to their source text."""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<document_id>-<index>", deterministic for identical content + settings
    text: str
    document_id: str
    document_name: str
    source: str
    chunk_index: int  # position within the document
    token_count: int
    ingestion_timestamp: str
    page_number: int | None  # physical page where the chunk starts (None for Markdown)
    page_end: int | None  # physical page where it ends (== page_number if single page)
    page_label: str | None  # printed label of the start page, when known

    def to_metadata(self) -> dict[str, str | int]:
        """Flat metadata for the vector store.

        Chroma rejects None values, so absent fields (e.g. Markdown page numbers)
        are omitted rather than stored as null.
        """
        values = {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "source": self.source,
            "chunk_index": self.chunk_index,
            "token_count": self.token_count,
            "ingestion_timestamp": self.ingestion_timestamp,
            "page_number": self.page_number,
            "page_end": self.page_end,
            "page_label": self.page_label,
        }
        return {key: value for key, value in values.items() if value is not None}
