"""Format-specific parsers. Each returns pages with text, or raises an IngestionError."""
import logging
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

from pypdf import PdfReader

from tracerag.ingestion.models import (
    EmptyDocumentError,
    IngestionError,
    MalformedDocumentError,
    ParsedPage,
)

logger = logging.getLogger(__name__)

# Page "furniture" = running headers, footers and printed page numbers.
EDGE_LINES = 3  # only the first/last N non-empty lines of a page are candidates
MIN_PAGES_FOR_BOILERPLATE = 4  # too little evidence to call anything "repeated" below this
BOILERPLATE_FRACTION = 0.5  # a header/footer line must appear on at least this share of pages
# Printed labels: 1-4 digits, or lowercase roman numerals up to 39 (front matter).
# Capping roman numerals at 39 keeps ordinary words like "mix" from being read as labels.
_LABEL_RE = re.compile(r"^(\d{1,4}|(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3}))$")


def _clean(text: str) -> str:
    return text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()


def _line_key(line: str) -> str:
    """Normalise a line for repeat detection: collapse spaces, mask digits."""
    return re.sub(r"\d+", "#", " ".join(line.split()))


def _edge_indexes(lines: list[str]) -> set[int]:
    non_empty = [i for i, line in enumerate(lines) if line.strip()]
    return set(non_empty[:EDGE_LINES]) | set(non_empty[-EDGE_LINES:])


def strip_page_furniture(pages: list[ParsedPage]) -> list[ParsedPage]:
    """Remove repeated headers/footers and printed page numbers; capture the label.

    Why: a header repeated on every page would be embedded into every chunk and
    would make its words useless for keyword search.

    Heuristic, deliberately conservative:
    - only the first/last EDGE_LINES lines of a page are examined;
    - a line is boilerplate if it (with digits masked) appears at the edges of at
      least BOILERPLATE_FRACTION of pages, and the document has enough pages;
    - a lone page number / short roman numeral at an edge is the page label.
    Pages left with no text are dropped (page numbers of the others are untouched).
    """
    split = [[line.rstrip() for line in page.text.split("\n")] for page in pages]
    edges = [_edge_indexes(lines) for lines in split]

    counts: Counter[str] = Counter()
    for lines, idx in zip(split, edges, strict=True):
        counts.update({_line_key(lines[i]) for i in idx})
    enough_pages = len(pages) >= MIN_PAGES_FOR_BOILERPLATE
    boilerplate = {
        key
        for key, count in counts.items()
        if enough_pages and count / len(pages) >= BOILERPLATE_FRACTION
    }

    cleaned: list[ParsedPage] = []
    removed = 0
    for page, lines, idx in zip(pages, split, edges, strict=True):
        label: str | None = None
        drop: set[int] = set()
        for i in sorted(idx):
            stripped = lines[i].strip()
            if _LABEL_RE.match(stripped):
                label = label or stripped
                drop.add(i)
            elif _line_key(lines[i]) in boilerplate:
                drop.add(i)
        removed += len(drop)
        text = "\n".join(line for i, line in enumerate(lines) if i not in drop).strip()
        if text:
            cleaned.append(replace(page, text=text, page_label=label))
    logger.info("furniture stripping: removed %d lines over %d pages", removed, len(pages))
    return cleaned


def parse_markdown(path: Path) -> list[ParsedPage]:
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise MalformedDocumentError(str(path), "file is not valid UTF-8") from exc
    text = _clean(raw)
    if not text:
        raise EmptyDocumentError(str(path), "file contains no text")
    return [ParsedPage(text=text, page_number=None)]


def parse_pdf(path: Path) -> list[ParsedPage]:
    """Extract text page by page.

    Pages with no extractable text are skipped, but page numbers are NEVER
    renumbered: if page 2 is blank, the next page is still page 3. Citations
    must match the page a human sees in a PDF viewer.
    """
    pages: list[ParsedPage] = []
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise MalformedDocumentError(str(path), "PDF is encrypted")
        for number, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text() or "")
            if text:
                pages.append(ParsedPage(text=text, page_number=number))
    except IngestionError:
        raise
    except Exception as exc:  # pypdf raises many different types on bad input
        raise MalformedDocumentError(
            str(path), f"could not read PDF ({type(exc).__name__})"
        ) from exc

    pages = strip_page_furniture(pages)
    if not pages:
        raise EmptyDocumentError(
            str(path), "no extractable text (scanned PDF? OCR is not supported)"
        )
    return pages
