"""Claude status check and error handling (B). No test here reaches the real API."""

import pytest
from pydantic import BaseModel

import app.agent.graph as graph
import app.agent.llm as llm
import app.parsing.profile as profile
from app.agent import new_interview_state, next_question, submit_answer
from app.schemas import CandidateProfile, Chunk, FitPrediction, JobProfile, SkillGap


@pytest.fixture
def no_key(monkeypatch):
    """No Anthropic credentials at all: the SDK fails before making any network call."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_PROFILE", raising=False)
    monkeypatch.setattr(llm, "_test_responder", None)  # let complete_json reach the SDK
    llm._client.cache_clear()
    yield
    llm._client.cache_clear()
    llm._status = None  # don't leak this check's result into other tests


def test_missing_key_is_reported_as_a_setup_problem(no_key):
    status = llm.check_llm(force=True)
    assert status["ready"] is False and status["kind"] == "config"
    assert "No Anthropic API key" in status["reason"]


def test_calls_without_a_key_raise_config_error(no_key):
    class Out(BaseModel):
        text: str

    with pytest.raises(llm.LLMConfigError, match="No Anthropic API key"):
        llm.complete_json("system", "user", Out)


def test_parsing_does_not_hide_a_missing_key(no_key):
    # A temporary failure falls back to rule-based parsing; a missing key must not.
    with pytest.raises(llm.LLMConfigError):
        profile.extract_candidate("Jordan Lee\nData Scientist. Python, SQL, PyTorch, Docker.")


def test_failed_grading_records_nothing_so_the_user_can_retry(monkeypatch):
    monkeypatch.setattr(graph, "retrieve", lambda query, filters, k=5: [
        Chunk(id="c1", text="Sample question", source="test", metadata={"kind": "question"}, score=1.0)])
    state = new_interview_state(
        "retry-test",
        CandidateProfile(skills=["Python"], experience=[], raw_text="x"),
        JobProfile(title="ML Engineer", required_skills=["Python"], raw_text="x"),
        SkillGap(matched=["Python"], missing=[], extra=[]),
        FitPrediction(predicted_role="Data Science", confidence=0.5, top_roles=[("Data Science", 0.5)]),
    )
    q = next_question(state)
    working_claude = llm._test_responder

    def outage(*args, **kwargs):
        raise llm.LLMError("Could not reach the Anthropic API.")

    monkeypatch.setattr(llm, "_test_responder", outage)
    with pytest.raises(llm.LLMError):
        submit_answer(state, q.id, "an answer")
    assert state["answers"] == [] and state["feedback"] == []

    monkeypatch.setattr(llm, "_test_responder", working_claude)
    assert submit_answer(state, q.id, "an answer").score == 2  # the same answer goes through on retry
