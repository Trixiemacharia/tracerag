# Implementation checklist

Legend: Implemented = code exists. Tested = automated tests pass. Verified = I ran it end to end and saw expected output.

| Phase | Component | Implemented | Tested | Verified |
|---|---|---|---|---|
| 1 | Step 0: scaffold, settings, logging | [x] | [x] | [x] |
| 1 | Step 1: ingestion (PDF, Markdown) | [x] | [x] | [x] (Rev. 3 page 10 checked by hand) |
| 1 | Step 2: chunking | [x] | [x] | [ ] |
| 1 | Step 3: embeddings | [ ] | [ ] | [ ] |
| 1 | Step 4: vector store | [ ] | [ ] | [ ] |
| 1 | Step 5: basic retrieval + cited answer | [ ] | [ ] | [ ] |
| 2 | Hybrid retrieval (BM25 + RRF) | [ ] | [ ] | [ ] |
| 2 | Cross-encoder reranker | [ ] | [ ] | [ ] |
| 2 | Citation enforcement | [ ] | [ ] | [ ] |
| 2 | LangGraph workflow | [ ] | [ ] | [ ] |
| 2 | Prompt/config management | [ ] | [ ] | [ ] |
| 2 | Production safeguards | [ ] | [ ] | [ ] |
| 3 | Golden dataset (human verified) | [ ] | n/a | [ ] |
| 3 | evaluate_rag.py + RAGAS | [ ] | [ ] | [ ] |
| 3 | Quality gate + CI | [ ] | [ ] | [ ] |
| 3 | Reports + regression attribution | [ ] | [ ] | [ ] |
