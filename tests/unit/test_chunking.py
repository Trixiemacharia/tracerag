import itertools
import re
import sys
import types

import pytest

from tracerag.chunking import Chunker, whitespace_token_counter
from tracerag.chunking.tokens import huggingface_token_counter
from tracerag.config.settings import Settings
from tracerag.ingestion.models import ParsedDocument, ParsedPage

pytestmark = pytest.mark.unit

count = whitespace_token_counter


def make_doc(pages, name="doc.pdf", document_id="abc123def4567890"):
    return ParsedDocument(
        document_id=document_id,
        document_name=name,
        source=f"corpus/{name}",
        file_type=name.rsplit(".", 1)[-1],
        pages=tuple(pages),
        ingestion_timestamp="2026-01-01T00:00:00+00:00",
    )


def sentences(n, start=1):
    # each sentence is exactly 6 whitespace tokens
    return " ".join(f"Sentence number {i} is here." for i in range(start, start + n))


def test_short_document_is_one_chunk_with_metadata():
    doc = make_doc([ParsedPage("Just one short sentence.", 4, "iv")])
    chunks = Chunker(50, 10, count).chunk_document(doc)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.text == "Just one short sentence."
    assert chunk.chunk_id == "abc123def4567890-0000"
    assert (chunk.document_id, chunk.document_name) == ("abc123def4567890", "doc.pdf")
    assert chunk.source == "corpus/doc.pdf"
    assert chunk.ingestion_timestamp == "2026-01-01T00:00:00+00:00"
    assert (chunk.page_number, chunk.page_end, chunk.page_label) == (4, 4, "iv")
    assert chunk.token_count == 4


def test_chunks_respect_size_limit():
    doc = make_doc([ParsedPage(sentences(60), 1)])
    chunks = Chunker(20, 6, count).chunk_document(doc)
    assert len(chunks) > 5
    assert all(c.token_count <= 20 for c in chunks)


def test_sentences_are_not_split():
    doc = make_doc([ParsedPage(sentences(60), 1)])
    chunks = Chunker(20, 6, count).chunk_document(doc)
    assert all(c.text.endswith("here.") for c in chunks)
    assert all(c.text.startswith("Sentence") for c in chunks)


def test_overlap_repeats_the_end_of_the_previous_chunk():
    doc = make_doc([ParsedPage(sentences(60), 1)])
    chunks = Chunker(20, 6, count).chunk_document(doc)  # overlap budget fits exactly one sentence
    assert len(chunks) > 5
    for previous, current in itertools.pairwise(chunks):
        previous_sentences = re.split(r"(?<=\.)\s+", previous.text)
        current_sentences = re.split(r"(?<=\.)\s+", current.text)
        assert current_sentences[0] == previous_sentences[-1]  # last sentence is repeated
        assert len(current_sentences) > 1  # and the chunk also contains new content


def test_zero_overlap_means_no_repetition():
    doc = make_doc([ParsedPage(sentences(30), 1)])
    chunks = Chunker(20, 0, count).chunk_document(doc)
    joined = " ".join(c.text for c in chunks)
    assert joined == sentences(30)


def test_wrapped_lines_do_not_cause_mid_sentence_splits():
    wrapped = "\n".join(
        ["Within this document, an event is any observable occurrence that involves"]
        + ["computing assets, including physical and virtual platforms. Examples of events"]
        + ["are user login attempts. Many events focus on security or have security"]
        + ["implications. Adverse events are any events with a negative consequence."]
    )
    chunks = Chunker(18, 0, count).chunk_document(make_doc([ParsedPage(wrapped, 1)]))
    assert all(c.text.rstrip().endswith(".") for c in chunks)


def test_bullets_start_new_chunk_boundaries():
    text = "Examples include:\n• First bullet without period\n• Second bullet without period"
    chunks = Chunker(6, 0, count).chunk_document(make_doc([ParsedPage(text, 1)]))
    assert [c.text for c in chunks] == [
        "Examples include:",
        "• First bullet without period",
        "• Second bullet without period",
    ]


def test_sentence_crossing_page_break_stays_intact_and_spans_pages():
    page1 = sentences(3) + " This sentence starts on page one and"
    page2 = "finishes on page two. " + sentences(3, start=10)
    doc = make_doc([ParsedPage(page1, 10, "2"), ParsedPage(page2, 11, "3")])

    chunks = Chunker(40, 0, count).chunk_document(doc)

    crossing = [c for c in chunks if "starts on page one and\nfinishes on page two." in c.text]
    assert len(crossing) == 1
    assert (crossing[0].page_number, crossing[0].page_end) == (10, 11)
    assert crossing[0].page_label == "2"


def test_chunk_inside_one_page_has_equal_start_and_end():
    doc = make_doc([ParsedPage(sentences(5), 7), ParsedPage(sentences(5, start=50), 8)])
    chunks = Chunker(15, 0, count).chunk_document(doc)
    assert any(c.page_number == 7 == c.page_end for c in chunks)
    assert any(c.page_number == 8 == c.page_end for c in chunks)


def test_physical_page_numbers_survive_gaps():
    doc = make_doc([ParsedPage(sentences(3), 10), ParsedPage(sentences(3, start=20), 12)])
    chunks = Chunker(18, 0, count).chunk_document(doc)
    pages = {(c.page_number, c.page_end) for c in chunks}
    assert pages <= {(10, 10), (10, 12), (12, 12)}
    assert (12, 12) in pages


def test_markdown_chunks_have_no_page_fields():
    doc = make_doc([ParsedPage("# Title\n\n" + sentences(20), None)], name="guide.md")
    chunks = Chunker(20, 0, count).chunk_document(doc)
    assert all(c.page_number is None and c.page_end is None for c in chunks)
    for chunk in chunks:
        meta = chunk.to_metadata()
        assert "page_number" not in meta and "page_end" not in meta


def test_metadata_has_no_none_values_and_core_fields():
    doc = make_doc([ParsedPage(sentences(10), 3)])
    meta = Chunker(20, 0, count).chunk_document(doc)[0].to_metadata()
    assert None not in meta.values()
    for key in ("chunk_id", "document_id", "document_name", "source", "page_number",
                "ingestion_timestamp"):
        assert key in meta


def test_chunk_ids_unique_sequential_and_deterministic():
    doc = make_doc([ParsedPage(sentences(60), 1)])
    chunker = Chunker(20, 6, count)
    first = chunker.chunk_document(doc)
    second = chunker.chunk_document(doc)

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)
    assert [c.chunk_index for c in first] == list(range(len(first)))
    assert [c.text for c in first] == [c.text for c in second]


def test_unbreakable_text_is_split_not_oversized():
    doc = make_doc([ParsedPage("x" * 500, 1)])
    chunks = Chunker(50, 5, len).chunk_document(doc)  # len = character counter
    assert len(chunks) >= 10
    assert all(c.token_count <= 50 for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, 11), (10, -1)])
def test_invalid_chunker_arguments(size, overlap):
    with pytest.raises(ValueError):
        Chunker(size, overlap, count)


def test_from_settings_uses_configured_values():
    settings = Settings(_env_file=None, chunk_size=123, chunk_overlap=12)
    chunker = Chunker.from_settings(settings, count)
    assert (chunker.chunk_size, chunker.chunk_overlap) == (123, 12)


def test_settings_reject_chunk_size_beyond_embedding_limit():
    with pytest.raises(ValueError, match="truncated"):
        Settings(_env_file=None, chunk_size=800, chunk_overlap=100)
    ok = Settings(_env_file=None, chunk_size=800, chunk_overlap=100, embedding_max_tokens=8192)
    assert ok.chunk_size == 800


def test_huggingface_counter_counts_without_special_tokens(monkeypatch):
    calls = {}

    class FakeTokenizer:
        model_max_length = 512

        def encode(self, text, add_special_tokens=True):
            calls["add_special_tokens"] = add_special_tokens
            return text.split()

    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: FakeTokenizer())
    monkeypatch.setitem(sys.modules, "transformers", fake)
    huggingface_token_counter.cache_clear()

    counter = huggingface_token_counter("some/model")

    assert counter("three little words") == 3
    assert calls["add_special_tokens"] is False
    huggingface_token_counter.cache_clear()
