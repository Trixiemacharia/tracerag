import logging
from datetime import UTC, datetime

import pytest

from tracerag.ingestion import (
    EmptyDocumentError,
    MalformedDocumentError,
    UnsupportedDocumentError,
    compute_document_id,
    load_directory,
    load_document,
)

pytestmark = pytest.mark.unit

FIXED_NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


# ---------- Markdown ----------

def test_markdown_metadata(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("# Title\n\nSome body text.\n", encoding="utf-8")

    doc = load_document(path, now=FIXED_NOW)

    assert doc.document_name == "guide.md"
    assert doc.file_type == "md"
    assert len(doc.document_id) == 16
    assert doc.ingestion_timestamp == "2026-01-01T12:00:00+00:00"
    assert len(doc.pages) == 1
    assert doc.pages[0].page_number is None  # Markdown has no pages
    assert "Some body text." in doc.pages[0].text


def test_empty_markdown_rejected(tmp_path):
    path = tmp_path / "empty.md"
    path.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        load_document(path)


def test_non_utf8_markdown_rejected(tmp_path):
    path = tmp_path / "bad.md"
    path.write_bytes(b"\xff\xfe\xfa not utf8 \x80")
    with pytest.raises(MalformedDocumentError):
        load_document(path)


# ---------- PDF ----------

def test_pdf_pages_and_numbers(make_pdf):
    path = make_pdf("doc.pdf", ["Alpha content", "Bravo content", "Charlie content"])

    doc = load_document(path)

    assert [p.page_number for p in doc.pages] == [1, 2, 3]
    assert "Alpha" in doc.pages[0].text
    assert "Charlie" in doc.pages[2].text


def test_pdf_blank_page_does_not_shift_page_numbers(make_pdf):
    path = make_pdf("gap.pdf", ["First page", "", "Third page"])

    doc = load_document(path)

    assert [p.page_number for p in doc.pages] == [1, 3]
    assert "Third" in doc.pages[1].text


def test_pdf_without_text_is_empty_error(make_pdf):
    path = make_pdf("blank.pdf", ["", ""])
    with pytest.raises(EmptyDocumentError):
        load_document(path)


def test_corrupt_pdf_is_malformed_error(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is definitely not a pdf")
    with pytest.raises(MalformedDocumentError):
        load_document(path)


def test_zero_byte_pdf_is_malformed_error(tmp_path):
    path = tmp_path / "zero.pdf"
    path.write_bytes(b"")
    with pytest.raises(MalformedDocumentError):
        load_document(path)


# ---------- Dispatch / errors ----------

def test_unsupported_extension(tmp_path):
    path = tmp_path / "notes.docx"
    path.write_bytes(b"whatever")
    with pytest.raises(UnsupportedDocumentError):
        load_document(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "nope.md")


# ---------- document_id ----------

def test_document_id_depends_on_content_not_name(tmp_path):
    a = tmp_path / "a.md"
    b = tmp_path / "renamed.md"
    c = tmp_path / "c.md"
    a.write_text("same content", encoding="utf-8")
    b.write_text("same content", encoding="utf-8")
    c.write_text("different content", encoding="utf-8")

    assert compute_document_id(a) == compute_document_id(b)
    assert compute_document_id(a) != compute_document_id(c)


def test_document_id_is_stable_across_runs(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("stable", encoding="utf-8")
    first = load_document(path, now=FIXED_NOW)
    second = load_document(path, now=datetime(2030, 5, 5, tzinfo=UTC))
    assert first.document_id == second.document_id  # timestamp must not affect identity


# ---------- Directory loading ----------

def test_directory_isolates_failures_and_reports_them(tmp_path, make_pdf):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "good.md").write_text("good content", encoding="utf-8")
    (corpus / "empty.md").write_text("", encoding="utf-8")
    (corpus / "image.png").write_bytes(b"\x89PNG")
    (corpus / "broken.pdf").write_bytes(b"garbage")
    make_pdf("corpus/ok.pdf", ["pdf text here"])

    result = load_directory(corpus, now=FIXED_NOW)

    assert sorted(d.document_name for d in result.documents) == ["good.md", "ok.pdf"]
    failed = {f.path for f in result.failures}
    assert failed == {"empty.md", "image.png", "broken.pdf"}


def test_directory_skips_duplicate_content_deterministically(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a_original.md").write_text("identical text", encoding="utf-8")
    (corpus / "b_copy.md").write_text("identical text", encoding="utf-8")

    result = load_directory(corpus)

    assert [d.document_name for d in result.documents] == ["a_original.md"]
    assert len(result.duplicates) == 1
    assert result.duplicates[0].skipped == "b_copy.md"
    assert result.duplicates[0].kept == "a_original.md"


def test_directory_uses_relative_source_and_ignores_hidden(tmp_path):
    corpus = tmp_path / "corpus"
    (corpus / "nist").mkdir(parents=True)
    (corpus / "nist" / "guide.md").write_text("text", encoding="utf-8")
    (corpus / ".gitkeep").write_text("", encoding="utf-8")

    result = load_directory(corpus)

    assert [d.source for d in result.documents] == ["nist/guide.md"]
    assert result.failures == []  # hidden file ignored, not reported as failure


def test_directory_uses_single_timestamp_per_batch(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text("one", encoding="utf-8")
    (corpus / "b.md").write_text("two", encoding="utf-8")

    result = load_directory(corpus)

    assert len({d.ingestion_timestamp for d in result.documents}) == 1


def test_not_a_directory(tmp_path):
    with pytest.raises(NotADirectoryError):
        load_directory(tmp_path / "missing")


# ---------- Logging hygiene ----------

def test_logs_never_contain_document_text(tmp_path, caplog):
    path = tmp_path / "secret.md"
    path.write_text("TOP-SECRET-PASSAGE-12345", encoding="utf-8")

    with caplog.at_level(logging.DEBUG):
        load_document(path)

    assert "TOP-SECRET-PASSAGE-12345" not in caplog.text
    assert "secret.md" in caplog.text  # identifiers ARE logged
