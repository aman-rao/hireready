"""Shared test setup: tests never call the real Claude API or spend money.

A stand-in replaces Claude via app.agent.llm._test_responder, a hook that only
the test suite sets (the app has no offline or fake mode). Its answers are
simple and predictable:
- questions and follow-ups: fixed text naming the skill
- grading: score by answer length (under 15 words: 2, under 60: 3, else 4)
- resume / job extraction: raises LLMError, so the parser's rule-based
  fallback runs (that path is what those tests exercise)
"""

import re

import pytest

import app.agent.llm as llm


def stand_in_claude(system: str, user: str, schema: type):
    name = schema.__name__
    if name == "_QuestionOut":
        skill = re.search(r"Target skill: (.+)", user)
        return schema(text=f"Test question about {skill.group(1) if skill else 'the topic'}?", context_chunk_ids=[])
    if name == "_FollowUpOut":
        return schema(text="Test follow-up: could you expand on that?")
    if name == "_EvalOut":
        answer = re.search(r"<answer>\n(.*?)\n</answer>", user, re.S)
        words = len(answer.group(1).split()) if answer else 0
        score = 2 if words < 15 else 3 if words < 60 else 4
        return schema(score=score, strengths=[], improvements=["Test improvement."], model_answer_outline="- test")
    if name == "_ReportOut":
        return schema(prep_plan=["Test prep step."])
    if name in ("_ResumeOut", "_JobOut"):
        raise llm.LLMError("no Claude in tests")
    raise AssertionError(f"stand-in Claude got an unexpected schema: {name}")


@pytest.fixture(autouse=True)
def no_real_claude(monkeypatch):
    monkeypatch.setattr(llm, "_test_responder", stand_in_claude)
