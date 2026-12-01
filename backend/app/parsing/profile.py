"""Structured profile extraction (spec 6.2 / 7.1, owner: A).

parse_documents() turns an uploaded resume and a pasted job description into a
CandidateProfile and a JobProfile. Text comes from extract.py; the structure
comes from the LLM via app.agent.llm.complete_json (validated output, one retry
on a validation failure, and an offline "fake" mode). Every skill is then
mapped to its canonical name by skills.normalize_skills.

If the LLM is unavailable, a rule-based extractor fills in what it can (name
and known skills), so the rest of the app keeps working.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field

from app.agent.llm import LLMError, complete_json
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


# --- LLM output formats -----------------------------------------------------
# The profile fields without raw_text, which is filled in from the source text.


class _ResumeOut(BaseModel):
    name: str | None = None
    skills: list[str] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)


class _JobOut(BaseModel):
    title: str
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)


# --- Rule-based fallbacks ---------------------------------------------------


def _first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def _guess_name(text: str) -> str | None:
    """The first line, if it looks like a name: 2-4 words, letters only."""
    line = _first_line(text)
    words = line.split()
    if 2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Za-z][A-Za-z.'-]*", w) for w in words):
        return line
    return None


def _fake_resume(text: str) -> _ResumeOut:
    return _ResumeOut(name=_guess_name(text), skills=find_skills(text))


def _fake_job(text: str) -> _JobOut:
    line = _first_line(text)
    title = line if 0 < len(line.split()) <= 8 else "Unspecified role"
    return _JobOut(title=title[:80], required_skills=find_skills(text))


# --- Extraction -------------------------------------------------------------


def _complete_or_fallback(system: str, user: str, schema, fake, what: str):
    try:
        return complete_json(system, user, schema, fake=fake)
    except LLMError:
        log.exception("%s extraction failed; using rule-based extraction", what)
        return fake()


def extract_candidate(text: str) -> CandidateProfile:
    """Structured profile from normalised resume text."""
    out = _complete_or_fallback(
        prompts.RESUME_SYSTEM,
        prompts.RESUME_USER.format(text=text),
        _ResumeOut,
        lambda: _fake_resume(text),
        "resume",
    )
    experience = [
        e.model_copy(update={"highlights": e.highlights[:MAX_HIGHLIGHTS]})
        for e in out.experience[:MAX_EXPERIENCE]
        if e.title.strip() or e.company.strip()
    ]
    return CandidateProfile(
        name=(out.name or "").strip() or None,
        skills=normalize_skills(out.skills)[:MAX_SKILLS],
        experience=experience,
        education=dedupe(out.education)[:MAX_EDUCATION],
        raw_text=text,
    )


def extract_job(text: str) -> JobProfile:
    """Structured requirements from normalised job-description text."""
    out = _complete_or_fallback(
        prompts.JOB_SYSTEM,
        prompts.JOB_USER.format(text=text),
        _JobOut,
        lambda: _fake_job(text),
        "job description",
    )
    required = normalize_skills(out.required_skills)[:MAX_JOB_SKILLS]
    required_keys = {s.lower() for s in required}
    # A skill listed as both required and nice-to-have counts as required.
    nice = [s for s in normalize_skills(out.nice_to_have) if s.lower() not in required_keys][:MAX_JOB_SKILLS]
    return JobProfile(
        title=out.title.strip() or "Unspecified role",
        required_skills=required,
        nice_to_have=nice,
        raw_text=text,
    )


def parse_documents(
    resume_bytes: bytes, resume_filename: str | None, jd_text: str
) -> tuple[CandidateProfile, JobProfile]:
    """Spec 6.2. Parse the uploaded resume and the pasted job description.

    Raises DocumentError (a ValueError) with a user-facing message if either
    input has no usable text. The two LLM calls run in parallel.
    """
    resume_text = extract_text(resume_bytes, resume_filename)
    job_text = normalize_text(jd_text or "")
    if len(job_text) < MIN_CHARS:
        raise DocumentError("The job description is too short. Paste the full job posting.")

    with ThreadPoolExecutor(max_workers=2) as pool:
        candidate = pool.submit(extract_candidate, resume_text)
        job = pool.submit(extract_job, job_text)
        return candidate.result(), job.result()
