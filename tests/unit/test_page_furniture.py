import pytest

from tracerag.ingestion import load_document
from tracerag.ingestion.models import ParsedPage
from tracerag.ingestion.parsers import _LABEL_RE, strip_page_furniture

pytestmark = pytest.mark.unit

NIST_HEADER = (
    "NIST SP 800-61r3  Incident Response Recommendations and \n"
    "April 2025  Considerations for Cyber Risk Management \n"
    " \n"
)


def make_pages(bodies, first_page=10, header=NIST_HEADER, label_start=2):
    return [
        ParsedPage(text=f"{header}{label_start + i} \n{body}", page_number=first_page + i)
        for i, body in enumerate(bodies)
    ]


def test_real_nist_header_and_label_are_removed():
    """Modelled on the real page 10 output of NIST SP 800-61r3 (printed page 2)."""
    bodies = [
        "1. Introduction\nWithin this document, an event is any observable occurrence.",
        "More body text about incidents.",
        "Even more body text about response.",
        "Final body text on recovery.",
    ]
    cleaned = strip_page_furniture(make_pages(bodies))

    assert [p.page_number for p in cleaned] == [10, 11, 12, 13]  # physical numbers untouched
    assert [p.page_label for p in cleaned] == ["2", "3", "4", "5"]  # printed labels captured
    for page in cleaned:
        assert "NIST SP 800-61r3" not in page.text
        assert "April 2025" not in page.text
    assert cleaned[0].text.startswith("1. Introduction")  # section heading preserved


def test_short_documents_keep_repeated_lines():
    pages = [ParsedPage(text=f"Repeated header\nbody {i}", page_number=i) for i in (1, 2, 3)]
    cleaned = strip_page_furniture(pages)
    assert all("Repeated header" in p.text for p in cleaned)


def test_line_on_minority_of_pages_is_kept():
    texts = ["Shared note\nbody"] * 2 + [f"unique {i}\nbody" for i in range(4)]
    pages = [ParsedPage(text=t, page_number=i + 1) for i, t in enumerate(texts)]
    cleaned = strip_page_furniture(pages)
    assert "Shared note" in cleaned[0].text


def test_header_only_page_is_dropped_without_renumbering():
    pages = [
        ParsedPage(text="HEADER\nalpha", page_number=1),
        ParsedPage(text="HEADER", page_number=2),
        ParsedPage(text="HEADER\ncharlie", page_number=3),
        ParsedPage(text="HEADER\ndelta", page_number=4),
    ]
    cleaned = strip_page_furniture(pages)
    assert [p.page_number for p in cleaned] == [1, 3, 4]


def test_roman_numeral_labels_detected():
    bodies = ["Preface words", "Acknowledgements words", "Abstract words", "Contents words"]
    pages = [
        ParsedPage(text=f"{body}\n{roman}", page_number=i + 1)
        for i, (body, roman) in enumerate(zip(bodies, ["i", "ii", "iii", "iv"], strict=True))
    ]
    cleaned = strip_page_furniture(pages)
    assert [p.page_label for p in cleaned] == ["i", "ii", "iii", "iv"]
    assert [p.text for p in cleaned] == bodies


def test_lines_differing_only_by_digits_count_as_repeated():
    """Documents the digit-masking trade-off: 'Page 3 of 9' style footers are removed."""
    pages = [
        ParsedPage(text=f"unique body {word}\nPage {i} of 9", page_number=i)
        for i, word in zip(range(1, 5), ["alpha", "bravo", "charlie", "delta"], strict=True)
    ]
    cleaned = strip_page_furniture(pages)
    assert all("of 9" not in p.text for p in cleaned)


@pytest.mark.parametrize("word", ["mix", "mild", "civil", "dim", "Page", "Introduction", "xl"])
def test_ordinary_words_are_not_labels(word):
    assert not _LABEL_RE.match(word)


@pytest.mark.parametrize("label", ["2", "10", "1234", "i", "iv", "ix", "xxxix"])
def test_real_labels_match(label):
    assert _LABEL_RE.match(label)


def test_end_to_end_pdf_with_header_footer_and_offset_labels(make_pdf):
    path = make_pdf(
        "handbook.pdf",
        ["Alpha body", "Bravo body", "Charlie body", "Delta body"],
        header="ACME Security Handbook v2",
        footer="{label}",
        label_offset=-8,
    )
    # physical pages 1-4 carry printed labels -7..-4 -> not valid labels; use positive offset
    path2 = make_pdf(
        "handbook2.pdf",
        ["Alpha body", "Bravo body", "Charlie body", "Delta body"],
        header="ACME Security Handbook v2",
        footer="{label}",
        label_offset=8,
    )
    assert load_document(path) is not None  # negative labels are simply not recognised

    doc = load_document(path2)
    assert [p.page_number for p in doc.pages] == [1, 2, 3, 4]
    assert [p.page_label for p in doc.pages] == ["9", "10", "11", "12"]
    for page in doc.pages:
        assert "ACME" not in page.text
    assert "Alpha body" in doc.pages[0].text
