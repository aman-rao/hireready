"""Plain-text extraction from uploaded resumes (spec 7.1, owner: A).

extract_text() turns the bytes of a PDF, DOCX or plain-text file into clean
text for the LLM extraction step. normalize_text() applies the same cleanup to
text that arrives as a string, such as the pasted job description.

Problems the user can fix (wrong file type, scanned PDF, empty file) raise
DocumentError, a ValueError whose message is written to be shown in the UI.
"""

import io
import re
import unicodedata
import zipfile
from pathlib import PurePath

import docx
import pdfplumber
from docx.table import Table
from docx.text.paragraph import Paragraph
from pdfplumber.utils.exceptions import PdfminerException

MAX_BYTES = 10 * 1024 * 1024  # reject uploads above 10 MB
MAX_PDF_PAGES = 20  # resumes are 1-3 pages; ignore anything past this
MAX_CHARS = 30_000  # cap on extracted text sent on to the LLM
MIN_CHARS = 50  # less than this means there is no usable text

PASTE_HINT = "Paste your resume text instead."

TEXT_SUFFIXES = {".txt", ".text", ".md"}
UNSUPPORTED_HINTS = {
    ".doc": "Old Word .doc files aren't supported. Save it as .docx or PDF and upload again.",
    ".rtf": "RTF files aren't supported. Save it as .docx or PDF and upload again.",
    ".odt": "OpenDocument files aren't supported. Save it as .docx or PDF and upload again.",
    ".pages": "Pages files aren't supported. Export it as PDF or .docx and upload again.",
}


class DocumentError(ValueError):
    """The upload can't be turned into text. The message is safe to show the user."""


# --- Public API -------------------------------------------------------------


def extract_text(data: bytes, filename: str | None = None) -> str:
    """Return the normalised text of a PDF, DOCX or plain-text upload.

    The format comes from the file's leading bytes, with the extension used to
    give a helpful message when they disagree. A missing filename is treated as
    pasted text. Raises DocumentError if no usable text can be extracted.
    """
    if not data:
        raise DocumentError(f"The file is empty. {PASTE_HINT}")
    if len(data) > MAX_BYTES:
        raise DocumentError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB. Upload a smaller file.")

    kind = _detect_format(data, _suffix(filename))
    if kind == "pdf":
        raw = _pdf_text(data)
    elif kind == "docx":
        raw = _docx_text(data)
    else:
        raw = _plain_text(data)

    text = normalize_text(raw)
    if len(text) < MIN_CHARS:
        if kind == "pdf":
            raise DocumentError(f"This PDF has no selectable text; it may be a scanned image. {PASTE_HINT}")
        raise DocumentError(f"The file doesn't contain enough text to read. {PASTE_HINT}")
    return text


def normalize_text(text: str, max_chars: int = MAX_CHARS) -> str:
    """Clean extracted text: unify characters and whitespace, drop blank runs, cap length.

    NFKC turns PDF ligatures (e.g. "ﬁ") and full-width characters into their
    plain forms. Line breaks are kept because resume structure lives in them.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Drop control characters except newline and tab.
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    lines = [re.sub(r"[ \t ]+", " ", line).strip() for line in text.split("\n")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return _truncate(text, max_chars)


# --- Format detection -------------------------------------------------------


def _suffix(filename: str | None) -> str:
    return PurePath(filename).suffix.lower() if filename else ""


def _detect_format(data: bytes, suffix: str) -> str:
    """Return "pdf", "docx" or "text", or raise DocumentError for anything else."""
    if b"%PDF-" in data[:1024]:  # the PDF spec allows the header anywhere in the first 1 KB
        return "pdf"
    if data.startswith(b"PK\x03\x04"):  # a zip archive, which is what .docx is
        if suffix in ("", ".docx"):
            return "docx"
        raise DocumentError(UNSUPPORTED_HINTS.get(suffix, _unsupported(suffix)))

    if suffix in UNSUPPORTED_HINTS:
        raise DocumentError(UNSUPPORTED_HINTS[suffix])
    if suffix in (".pdf", ".docx"):
        raise DocumentError(f"This doesn't look like a valid {suffix[1:].upper()} file. It may be damaged.")
    if data.startswith(b"{\\rtf"):
        raise DocumentError(UNSUPPORTED_HINTS[".rtf"])
    if suffix in TEXT_SUFFIXES or suffix == "":
        if b"\x00" in data[:4096]:
            raise DocumentError(f"This file isn't plain text. Upload a PDF or .docx, or {PASTE_HINT.lower()}")
        return "text"
    raise DocumentError(_unsupported(suffix))


def _unsupported(suffix: str) -> str:
    return f"{suffix or 'This'} files aren't supported. Upload a PDF, .docx or .txt file, or {PASTE_HINT.lower()}"


# --- Extractors -------------------------------------------------------------


def _pdf_text(data: bytes) -> str:
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages[:MAX_PDF_PAGES]]
    except PdfminerException as e:
        raise DocumentError("This PDF couldn't be read; it may be damaged or password-protected. " + PASTE_HINT) from e
    return "\n\n".join(pages)


def _docx_text(data: bytes) -> str:
    try:
        document = docx.Document(io.BytesIO(data))
    except (zipfile.BadZipFile, KeyError, ValueError) as e:
        raise DocumentError("This .docx file couldn't be read; it may be damaged. " + PASTE_HINT) from e

    parts: list[str] = []
    # Resumes often keep the name and contact details in the page header.
    seen_headers: set[str] = set()
    for section in document.sections:
        header = "\n".join(p.text for p in section.header.paragraphs).strip()
        if header and header not in seen_headers:
            seen_headers.add(header)
            parts.append(header)

    # Body paragraphs and tables in document order; skills are often laid out in tables.
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            parts.append(block.text)
        elif isinstance(block, Table):
            parts.extend(_table_rows(block))
    return "\n".join(parts)


def _table_rows(table: Table) -> list[str]:
    rows = []
    for row in table.rows:
        cells, seen = [], set()
        for cell in row.cells:
            # A merged cell appears once per grid column it spans; keep it once.
            if id(cell._tc) in seen:
                continue
            seen.add(id(cell._tc))
            if cell.text.strip():
                cells.append(cell.text.strip())
        if cells:
            rows.append(" | ".join(cells))
    return rows


def _plain_text(data: bytes) -> str:
    # utf-8-sig drops a byte-order mark if there is one.
    return data.decode("utf-8-sig", errors="replace")


def _truncate(text: str, max_chars: int) -> str:
    """Cut to max_chars, at the last line break before the limit when there is one."""
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n", 0, max_chars)
    return text[: cut if cut > max_chars // 2 else max_chars].rstrip()
