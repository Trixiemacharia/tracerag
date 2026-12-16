"""Load a corpus directory and print what ingestion sees. Prints no document text.

Usage: python scripts/inspect_corpus.py [data/corpus]
"""
import sys
from pathlib import Path

from tracerag.ingestion import load_directory
from tracerag.observability.logging import configure_logging


def main() -> int:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "data/corpus")
    configure_logging("WARNING")
    result = load_directory(directory)

    print(f"{'source':50} {'type':5} {'pages':>5} {'chars':>9}  document_id")
    for doc in result.documents:
        chars = sum(len(page.text) for page in doc.pages)
        print(f"{doc.source:50} {doc.file_type:5} {len(doc.pages):>5} {chars:>9}  {doc.document_id}")

    print(f"\nloaded: {len(result.documents)}  failed: {len(result.failures)}"
          f"  duplicates: {len(result.duplicates)}")
    for failure in result.failures:
        print(f"  FAILED    {failure.path}: {failure.reason}")
    for dup in result.duplicates:
        print(f"  DUPLICATE {dup.skipped} (same content as {dup.kept})")
    return 0 if result.documents else 1


if __name__ == "__main__":
    raise SystemExit(main())
