"""Chunk the corpus and report statistics, or show one chunk.

Usage:
  python scripts/inspect_chunks.py                         # stats for data/corpus
  python scripts/inspect_chunks.py --chunk-size 300 --chunk-overlap 50
  python scripts/inspect_chunks.py --show NIST_SP_800-61r3.pdf:12
  python scripts/inspect_chunks.py --approx                # offline: word counts, not real tokens

Prints document text only for --show, to your terminal.
"""
import argparse
import statistics
from pathlib import Path

from tracerag.chunking import Chunker, huggingface_token_counter, whitespace_token_counter
from tracerag.config.settings import Settings
from tracerag.ingestion import load_directory
from tracerag.observability.logging import configure_logging

TERMINAL = (".", "!", "?", ":")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("directory", nargs="?", default="data/corpus")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--show", metavar="DOCUMENT_NAME:INDEX")
    parser.add_argument("--approx", action="store_true", help="use word counts (no tokenizer download)")
    args = parser.parse_args()

    configure_logging("WARNING")
    overrides = {}
    if args.chunk_size is not None:
        overrides["chunk_size"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    settings = Settings(**overrides)

    if args.approx:
        counter = whitespace_token_counter
    else:
        counter = huggingface_token_counter(settings.embedding_model)
    chunker = Chunker.from_settings(settings, counter)
    result = load_directory(Path(args.directory))

    if args.show:
        name, _, index = args.show.rpartition(":")
        for document in result.documents:
            if document.document_name == name:
                chunk = chunker.chunk_document(document)[int(index)]
                print({k: v for k, v in chunk.to_metadata().items()})
                print("-" * 60)
                print(chunk.text)
                return 0
        print(f"No document named {name!r}")
        return 1

    print(f"chunk_size={settings.chunk_size} overlap={settings.chunk_overlap} "
          f"counter={'words (approx)' if args.approx else settings.embedding_model}\n")
    header = f"{'document':32} {'chunks':>6} {'min':>4} {'med':>4} {'max':>4} {'ends.':>6} {'>size':>5} {'xpage':>5}"
    print(header)
    total = 0
    for document in result.documents:
        chunks = chunker.chunk_document(document)
        total += len(chunks)
        sizes = [c.token_count for c in chunks]
        ends = sum(c.text.rstrip().endswith(TERMINAL) for c in chunks) / len(chunks)
        over = sum(s > settings.chunk_size for s in sizes)
        cross = sum(c.page_number != c.page_end for c in chunks)
        print(f"{document.document_name[:32]:32} {len(chunks):>6} {min(sizes):>4} "
              f"{int(statistics.median(sizes)):>4} {max(sizes):>4} {ends:>6.0%} {over:>5} {cross:>5}")
    print(f"\ntotal chunks: {total}   (ends.=share ending at sentence/clause end, "
          f"xpage=chunks spanning pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
