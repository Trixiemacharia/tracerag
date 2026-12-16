# ADR 001: PDF page numbers and header/footer handling

**Status:** accepted (Phase 1, Step 1)

## Context
Real NIST PDFs showed (a) running headers and printed page numbers embedded in extracted
text and (b) physical page 10 carrying printed label "2".

## Decision
- `page_number` is the physical 1-based index (what a PDF viewer's page box shows). It is
  never renumbered when a page is dropped.
- `page_label` stores the printed label when one is found at the page edge. Citations can
  show both ("p. 10, printed 2").
- Repeated header/footer lines are removed with a conservative frequency heuristic
  (see `strip_page_furniture`), because repeated text pollutes embeddings and BM25.

## Consequences
- Heuristic can misfire on documents whose body legitimately repeats a line at page edges
  on >=50% of pages. Covered by tests; revisit if evaluation shows retrieval problems.
- Documents under 4 text pages keep repeated lines (not enough evidence).
