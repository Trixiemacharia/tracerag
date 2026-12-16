import pytest
from reportlab.pdfgen import canvas


@pytest.fixture
def make_pdf(tmp_path):
    """Factory: make_pdf("dir/name.pdf", ["page 1 text", "", "page 3 text"]).

    An empty string produces a blank body. header/footer may contain {n} (physical
    page) and {label} (physical page + label_offset), to mimic printed page numbers.
    """

    def _make(name, pages, header=None, footer=None, label_offset=0):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pdf = canvas.Canvas(str(path))
        for number, text in enumerate(pages, start=1):
            fields = {"n": number, "label": number + label_offset}
            if header:
                pdf.drawString(72, 765, header.format(**fields))
            if text:
                pdf.drawString(72, 700, text)
            if footer:
                pdf.drawString(72, 40, footer.format(**fields))
            pdf.showPage()
        pdf.save()
        return path

    return _make
