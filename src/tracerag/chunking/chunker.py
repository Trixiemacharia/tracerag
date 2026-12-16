"""Recursive, sentence-aware chunking with page-range tracking."""
import logging
from bisect import bisect_right
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from tracerag.chunking.models import Chunk, ChunkingError
from tracerag.chunking.tokens import TokenCounter
from tracerag.config.settings import Settings
from tracerag.ingestion.models import ParsedDocument, ParsedPage

logger = logging.getLogger(__name__)

# Tried in order; the splitter only moves to the next (finer) separator when a
# piece is still too big. Regexes, because PDF text has hard line wraps in the
# MIDDLE of sentences, so a plain "\n" separator would cut sentences in half.
SEPARATORS = [
    r"\n\s*\n",  # paragraph break
    r"\n(?=(?:[•●▪◦*-]|\d+\.|#{1,6})\s)",  # line break before a bullet / numbered item / heading
    r"(?<=[.!?])\s+",  # sentence end (whitespace may be a wrapped newline)
    r"\s+",  # any whitespace (last resort before characters)
    "",  # characters (guarantees we never exceed chunk_size)
]
PAGE_JOINER = "\n"  # single newline: a sentence continuing onto the next page stays intact


@dataclass(frozen=True)
class _PageSpan:
    start: int
    end: int  # exclusive
    page: ParsedPage


def _assemble(document: ParsedDocument) -> tuple[str, list[_PageSpan]]:
    """Join page texts into one string, remembering where each page lives in it."""
    parts: list[str] = []
    spans: list[_PageSpan] = []
    cursor = 0
    for page in document.pages:
        if parts:
            cursor += len(PAGE_JOINER)
        spans.append(_PageSpan(start=cursor, end=cursor + len(page.text), page=page))
        parts.append(page.text)
        cursor += len(page.text)
    return PAGE_JOINER.join(parts), spans


class Chunker:
    def __init__(self, chunk_size: int, chunk_overlap: int, token_counter: TokenCounter) -> None:
        if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
            raise ValueError("need chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._count = token_counter
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=token_counter,
            separators=SEPARATORS,
            is_separator_regex=True,
            keep_separator=True,
            strip_whitespace=True,
        )

    @classmethod
    def from_settings(cls, settings: Settings, token_counter: TokenCounter) -> "Chunker":
        return cls(settings.chunk_size, settings.chunk_overlap, token_counter)

    def chunk_document(self, document: ParsedDocument) -> list[Chunk]:
        text, spans = _assemble(document)
        pieces = self._splitter.split_text(text)
        starts = [span.start for span in spans]

        chunks: list[Chunk] = []
        cursor = 0
        for index, piece in enumerate(pieces):
            # Chunks appear in order, so each one starts after the previous start.
            start = text.find(piece, cursor)
            if start == -1:
                raise ChunkingError(
                    f"{document.document_name}: chunk {index} not found in source text"
                )
            cursor = start + 1
            first = spans[bisect_right(starts, start) - 1].page
            last = spans[bisect_right(starts, start + len(piece) - 1) - 1].page
            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}-{index:04d}",
                    text=piece,
                    document_id=document.document_id,
                    document_name=document.document_name,
                    source=document.source,
                    chunk_index=index,
                    token_count=self._count(piece),
                    ingestion_timestamp=document.ingestion_timestamp,
                    page_number=first.page_number,
                    page_end=last.page_number,
                    page_label=first.page_label,
                )
            )
        logger.info(
            "chunked document id=%s name=%s chunks=%d",
            document.document_id,
            document.document_name,
            len(chunks),
        )
        return chunks
