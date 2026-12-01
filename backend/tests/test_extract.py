"""Text extraction from uploads (Part A): formats, and errors the user can act on."""

import io

import docx
import pytest

from app.parsing import DocumentError, extract_text, normalize_text

RESUME = "Jordan Lee\nData Scientist at ShopCo. Built churn models in Python and SQL, deployed with Docker."


def make_pdf(lines: list[str]) -> bytes:
    """A minimal one-page PDF with real, selectable text."""
    ops = "\n".join(f"BT /F1 11 Tf 50 {750 - 20 * i} Td ({t}) Tj ET" for i, t in enumerate(lines)).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(ops) + ops + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    pdf += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(pdf)


def test_pdf():
    text = extract_text(make_pdf(RESUME.split("\n")), "cv.pdf")
    assert "Jordan Lee" in text and "Docker" in text


def test_docx_reads_header_paragraphs_and_tables():
    d = docx.Document()
    d.sections[0].header.paragraphs[0].text = "Jordan Lee | jordan@example.com"
    d.add_paragraph("Data Scientist at ShopCo, building churn models and SQL pipelines.")
    table = d.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Python", "PyTorch"
    buf = io.BytesIO()
    d.save(buf)
    text = extract_text(buf.getvalue(), "cv.docx")
    assert "Jordan Lee" in text and "ShopCo" in text and "Python | PyTorch" in text


def test_plain_text_and_pasted_text():
    assert extract_text(RESUME.encode(), "cv.txt").startswith("Jordan Lee")
    assert extract_text(RESUME.encode(), None).startswith("Jordan Lee")  # no filename = pasted


@pytest.mark.parametrize(
    "data,filename,message",
    [
        (b"", "cv.pdf", "empty"),
        (b"%PDF-1.4\nnot really a pdf", "cv.pdf", "couldn't be read"),
        (b"just some text pretending to be a pdf file, long enough to pass", "cv.pdf", "valid PDF"),
        (b"anything", "cv.doc", ".docx or PDF"),
        (b"short", "cv.txt", "enough text"),
        (b"\x00\x01binary" * 20, "cv.txt", "isn't plain text"),
        (b"some content here", "cv.exe", "aren't supported"),
    ],
)
def test_unusable_uploads_give_a_user_facing_message(data, filename, message):
    with pytest.raises(DocumentError, match=message):
        extract_text(data, filename)


def test_scanned_pdf_with_no_text_is_explained():
    with pytest.raises(DocumentError, match="scanned image"):
        extract_text(make_pdf([]), "scan.pdf")


def test_normalize_text_fixes_ligatures_and_blank_runs():
    assert normalize_text("ﬁnance\r\n\r\n\r\n\r\nteam   lead") == "finance\n\nteam lead"
