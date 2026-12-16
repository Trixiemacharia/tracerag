"""Show how ingestion sees one PDF page, for manual comparison with a PDF viewer.

Usage: python scripts/show_page.py data/corpus/NIST_SP_800-61r3.pdf 10
Prints document text to your terminal; use only on documents you are allowed to view.
"""
import sys

from tracerag.ingestion import load_document


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    document = load_document(sys.argv[1])
    wanted = int(sys.argv[2])
    page = next((p for p in document.pages if p.page_number == wanted), None)
    if page is None:
        print(f"No text for physical page {wanted} (blank, header-only, or out of range).")
        return 1
    print(f"--- physical page {page.page_number} | printed label {page.page_label} "
          f"| {len(page.text)} chars ---")
    print(page.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
