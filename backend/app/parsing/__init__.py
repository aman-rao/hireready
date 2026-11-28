"""Document parsing (owner: A)."""

from app.parsing.extract import DocumentError, extract_text, normalize_text
from app.parsing.profile import extract_candidate, extract_job, parse_documents

__all__ = [
    "DocumentError",
    "extract_candidate",
    "extract_job",
    "extract_text",
    "normalize_text",
    "parse_documents",
]
