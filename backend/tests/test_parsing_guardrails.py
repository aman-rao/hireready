"""Guardrails on uploaded documents: wrong document type, or nothing usable in it."""

import pytest

import app.parsing.profile as profile
from app.parsing import DocumentError, extract_candidate, extract_job
from app.schemas import Experience

RESUME_TEXT = "Jordan Lee\nData Scientist at ShopCo. Python, SQL, PyTorch."
JD_TEXT = "Machine Learning Engineer. Required: Python, PyTorch, Docker."


def llm_returns(monkeypatch, value):
    """Make the extraction LLM call return value (a _ResumeOut or _JobOut)."""
    monkeypatch.setattr(profile, "complete_json", lambda *args, **kwargs: value)


def test_non_resume_is_rejected_with_its_type(monkeypatch):
    llm_returns(monkeypatch, profile._ResumeOut(is_resume=False, document_type="Invoice"))
    with pytest.raises(DocumentError, match=r"doesn't look like a resume \(it looks like an invoice\)"):
        extract_candidate("Invoice #123 ...")


def test_resume_without_skills_or_experience_is_rejected(monkeypatch):
    llm_returns(monkeypatch, profile._ResumeOut(is_resume=True, document_type="resume"))
    with pytest.raises(DocumentError, match="couldn't find any skills or work experience"):
        extract_candidate(RESUME_TEXT)


def test_resume_with_experience_but_no_skills_is_accepted(monkeypatch):
    out = profile._ResumeOut(experience=[Experience(title="Analyst", company="Acme")])
    llm_returns(monkeypatch, out)
    assert extract_candidate(RESUME_TEXT).experience[0].company == "Acme"


def test_resume_pasted_as_job_description_is_rejected(monkeypatch):
    llm_returns(monkeypatch, profile._JobOut(is_job_description=False, document_type="resume", title="none"))
    with pytest.raises(DocumentError, match=r"doesn't look like a job posting\.") as e:
        extract_job(RESUME_TEXT)
    assert "it looks like" not in str(e.value)  # "resume" adds nothing the user needs


def test_job_description_without_skills_is_rejected(monkeypatch):
    llm_returns(monkeypatch, profile._JobOut(title="Engineer"))
    with pytest.raises(DocumentError, match="couldn't find any skill requirements"):
        extract_job(JD_TEXT)


def test_valid_documents_pass(monkeypatch):
    llm_returns(monkeypatch, profile._ResumeOut(skills=["python3", "SQL"]))
    assert extract_candidate(RESUME_TEXT).skills == ["Python", "SQL"]
    llm_returns(monkeypatch, profile._JobOut(title="ML Engineer", required_skills=["PyTorch"]))
    assert extract_job(JD_TEXT).required_skills == ["PyTorch"]


def test_rule_based_fallback_rejects_text_with_no_known_skills():
    # Claude briefly unavailable (conftest stand-in): the rule-based fallback finds no skills in a recipe.
    with pytest.raises(DocumentError):
        extract_candidate("Banana bread. Mash three bananas, add flour and sugar, bake for an hour.")
