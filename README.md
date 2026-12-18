# TracerAG — Engineering a Reliable Retrieval-Augmented Generation Pipeline

TracerAG is a research and engineering project focused on building a reliable Retrieval-Augmented Generation (RAG) system for technical and cybersecurity documentation.

The project explores the foundations of document ingestion, text extraction, token-aware chunking, semantic retrieval, reranking and evidence-grounded responses. Its central objective is to make retrieved information traceable to its original source rather than relying on unsupported model-generated answers.

## Project Goals

- Build a structured ingestion pipeline for PDF and Markdown documents.
- Preserve document metadata and source references during processing.
- Implement token-aware text chunking with configurable overlap.
- Develop semantic and hybrid retrieval capabilities.
- Introduce reranking to improve retrieval relevance.
- Enforce source-grounded answers and evaluate response faithfulness.
- Establish automated quality checks for retrieval performance.

## Current Implementation

The repository currently includes:

- **Document ingestion:** PDF and Markdown processing.
- **Text processing:** Document cleaning and structured extraction.
- **Chunking:** Configurable chunk sizes, overlap and token counting.
- **Metadata handling:** Document-level and page-level source information.
- **Configuration:** Centralized settings using Pydantic.
- **Inspection utilities:** Scripts for examining source documents and generated chunks.
- **Testing foundation:** Pytest configuration and test structure.

The implementation checklist tracks completed, tested and verified components separately.

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.11+ |
| Document processing | pypdf |
| Text splitting | LangChain Text Splitters |
| Embeddings foundation | Sentence Transformers |
| Tokenization | Transformers |
| Configuration | Pydantic, PyYAML |
| Testing | Pytest |
| Code quality | Ruff |

## Repository Structure

```text
tracerag/
├── data/
│   ├── corpus/
│   └── golden/
├── docs/
│   ├── CHECKLIST.md
│   └── decisions/
├── reports/
├── scripts/
│   ├── embed_smoke.py
│   ├── inspect_chunks.py
│   ├── inspect_corpus.py
│   └── show_page.py
├── src/
│   └── tracerag/
│       ├── chunking/
│       ├── config/
│       └── embeddings/
├── tests/
├── .env.example
└── pyproject.toml
```
 Getting Started

Prerequisites

- Python 3.11 or later
- Git
- pip

1. Clone the repository

```bash
git clone https://github.com/Trixiemacharia/tracerag.git
cd tracerag
```
2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

3. Install the project

```bash
pip install -e ".[dev]"
```
4. Inspect the document corpus

```bash
python scripts/inspect_corpus.py
```

5. Inspect generated chunks

```bash
python scripts/inspect_chunks.py
```

Use approximate word counting when you want to avoid downloading a tokenizer:

```bash
python scripts/inspect_chunks.py --approx
```

To inspect a particular chunk:

```bash
python scripts/inspect_chunks.py --show NIST_SP_800-61r3.pdf:0
```

6. Run tests

```bash
pytest
```

Research Corpus

The current corpus includes technical references such as:

- NIST Cybersecurity Framework 2.0
- NIST SP 800-61 Revision 2 and Revision 3
- OWASP authentication guidance
- OWASP input validation guidance
- OWASP logging guidance
- OWASP password storage guidance
- OWASP session management guidance

Development Roadmap

The project is being developed in stages:

1. Document ingestion and preprocessing.
2. Token-aware chunking and embedding generation.
3. Vector storage and semantic retrieval.
4. Hybrid retrieval and reranking.
5. Citation enforcement and grounded response generation.
6. Retrieval evaluation and quality gates.
7. Regression testing and performance reporting.

**Project status:** Active development. Document ingestion and chunking are implemented; subsequent retrieval, generation and evaluation stages remain in progress.

Engineering Focus

This project demonstrates practical work in:

- Retrieval pipeline architecture.
- Document processing and data preparation.
- Embedding and semantic search foundations.
- Source traceability.
- Evaluation-driven AI engineering.
- Reproducible Python development.

Author

**Stacy Macharia**

GitHub: https://github.com/Trixiemacharia

LinkedIn: https://linkedin.com/in/stacy-macharia-3bb908412
