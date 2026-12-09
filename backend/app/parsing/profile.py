"""Resume and job description -> CandidateProfile / JobProfile via Claude (owner: A).

Transient LLM failures fall back to rule-based extraction; LLMConfigError is re-raised.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field

from app.agent.llm import LLMConfigError, LLMError, complete_json
from app.parsing import prompts
from app.parsing.extract import MIN_CHARS, DocumentError, extract_text, normalize_text
from app.parsing.skills import dedupe, find_skills, normalize_skills
from app.schemas import CandidateProfile, Experience, JobProfile

log = logging.getLogger(__name__)

MAX_SKILLS = 40
MAX_JOB_SKILLS = 30
MAX_EXPERIENCE = 10
MAX_HIGHLIGHTS = 4
MAX_EDUCATION = 6


# LLM output formats: the profile fields minus raw_text.


class _ResumeOut(BaseModel):
    # First, so the model classifies the document before extracting.
    is_resume: bool = True
    document_type: str | None = None  # e.g. "invoice"; used in the rejection message
    name: str | None = None
    skills: list[str] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)


class _JobOut(BaseModel):
    is_job_description: bool = True
    document_type: str | None = None
    title: str
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)


# Guardrails: user-facing messages for the wrong kind of document.

NOT_RESUME = (
    "This doesn't look like a resume{kind}. Upload your resume or CV, or paste its text."
)
EMPTY_RESUME = (
    "We couldn't find any skills or work experience in this resume. Check you uploaded the "
    "right file, or paste the text of your resume instead."
)
NOT_JOB = (
    "The job description box doesn't look like a job posting{kind}. Paste the full job "
    "description, including its requirements."
)
EMPTY_JOB = (
    "We couldn't find any skill requirements in the job description. Paste the full posting, "
    "including the requirements or qualifications section."
)


def _kind(document_type: str | None) -> str:
    """ ' (it looks like an invoice)', or '' when the model didn't say."""
    t = (document_type or "").strip().rstrip(".")
    if not t or len(t) > 60 or t.lower() in {"resume", "cv", "job description", "job posting", "unknown"}:
        return ""
    article = "an" if t[0].lower() in "aeiou" else "a"
    return f" (it looks like {article} {t.lower()})"


# Rule-based fallbacks


def _first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def _guess_name(text: str) -> str | None:
    """The first line, if it looks like a name: 2-4 words, letters only."""
    line = _first_line(text)
    words = line.split()
    if 2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Za-z][A-Za-z.'-]*", w) for w in words):
        return line
    return None


def _rule_based_resume(text: str) -> _ResumeOut:
    return _ResumeOut(name=_guess_name(text), skills=find_skills(text))


def _rule_based_job(text: str) -> _JobOut:
    line = _first_line(text)
    title = line if 0 < len(line.split()) <= 8 else "Unspecified role"
    return _JobOut(title=title[:80], required_skills=find_skills(text))


def _complete_or_fallback(system: str, user: str, schema, fallback, what: str):
    try:
        return complete_json(system, user, schema)
    except LLMConfigError:
        raise  # bad/missing key must surface, not be hidden by the fallback
    except LLMError:
        log.exception("%s extraction failed; using rule-based extraction", what)
        return fallback()


def extract_candidate(text: str) -> CandidateProfile:
    """Raises DocumentError if the text isn't a resume or has no skills and no experience."""
    out = _complete_or_fallback(
        prompts.RESUME_SYSTEM,
        prompts.RESUME_USER.format(text=text),
        _ResumeOut,
        lambda: _rule_based_resume(text),
        "resume",
    )
    if not out.is_resume:
        log.info("rejected resume upload: looks like %r", out.document_type)
        raise DocumentError(NOT_RESUME.format(kind=_kind(out.document_type)))

    experience = [
        e.model_copy(update={"highlights": e.highlights[:MAX_HIGHLIGHTS]})
        for e in out.experience[:MAX_EXPERIENCE]
        if e.title.strip() or e.company.strip()
    ]
    skills = normalize_skills(out.skills)[:MAX_SKILLS]
    if not skills and not experience:
        # Nothing to build an interview from.
        raise DocumentError(EMPTY_RESUME)
    return CandidateProfile(
        name=(out.name or "").strip() or None,
        skills=skills,
        experience=experience,
        education=dedupe(out.education)[:MAX_EDUCATION],
        raw_text=text,
    )


def extract_job(text: str) -> JobProfile:
    """Raises DocumentError if the text isn't a job description or names no skills."""
    out = _complete_or_fallback(
        prompts.JOB_SYSTEM,
        prompts.JOB_USER.format(text=text),
        _JobOut,
        lambda: _rule_based_job(text),
        "job description",
    )
    if not out.is_job_description:
        log.info("rejected job description: looks like %r", out.document_type)
        raise DocumentError(NOT_JOB.format(kind=_kind(out.document_type)))

    required = normalize_skills(out.required_skills)[:MAX_JOB_SKILLS]
    required_keys = {s.lower() for s in required}
    # A skill listed as both required and nice-to-have counts as required.
    nice = [s for s in normalize_skills(out.nice_to_have) if s.lower() not in required_keys][:MAX_JOB_SKILLS]
    if not required and not nice:
        # Technical topics come from the job's skills.
        raise DocumentError(EMPTY_JOB)
    return JobProfile(
        title=out.title.strip() or "Unspecified role",
        required_skills=required,
        nice_to_have=nice,
        raw_text=text,
    )


def parse_documents(
    resume_bytes: bytes, resume_filename: str | None, jd_text: str
) -> tuple[CandidateProfile, JobProfile]:
    """Parse both inputs (LLM calls in parallel). Raises DocumentError on unusable input."""
    resume_text = extract_text(resume_bytes, resume_filename)
    job_text = normalize_text(jd_text or "")
    if len(job_text) < MIN_CHARS:
        raise DocumentError("The job description is too short. Paste the full job posting.")

    with ThreadPoolExecutor(max_workers=2) as pool:
        candidate = pool.submit(extract_candidate, resume_text)
        job = pool.submit(extract_job, job_text)
        return candidate.result(), job.result()
