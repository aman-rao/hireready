"""Document parsing and skill gap (owner: A)."""

from app.parsing.extract import DocumentError, extract_text, normalize_text
from app.parsing.profile import extract_candidate, extract_job, parse_documents
from app.parsing.skill_gap import compute_skill_gap

__all__ = [
    "DocumentError",
    "compute_skill_gap",
    "extract_candidate",
    "extract_job",
    "extract_text",
    "normalize_text",
    "parse_documents",
]
