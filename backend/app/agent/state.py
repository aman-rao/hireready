"""LangGraph interview state and per-session locks (owner: B)."""

import threading
from typing import Literal, TypedDict

from app.schemas import (
    CandidateProfile,
    Chunk,
    Difficulty,
    Feedback,
    FitPrediction,
    InterviewType,
    JobProfile,
    Question,
    SkillGap,
)

QuestionType = Literal["technical", "behavioral"]

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def session_lock(session_id: str) -> threading.Lock:
    """Parallel API threads could otherwise generate two questions for one session."""
    with _locks_guard:
        return _locks.setdefault(session_id, threading.Lock())


class Topic(TypedDict):
    skill: str
    type: QuestionType


class InterviewState(TypedDict):
    session_id: str
    candidate: CandidateProfile
    job: JobProfile
    skill_gap: SkillGap
    fit: FitPrediction
    interview_type: InterviewType
    asked: list[Question]
    answers: list[str]
    feedback: list[Feedback]
    current_difficulty: Difficulty
    follow_ups_used: int
    max_questions: int
    context: dict[str, list[Chunk]]  # question_id -> retrieved chunks
    topic: Topic | None  # these two are for the question being generated
    retrieved: list[Chunk]


def new_interview_state(
    session_id: str,
    candidate: CandidateProfile,
    job: JobProfile,
    skill_gap: SkillGap,
    fit: FitPrediction,
    interview_type: InterviewType = "mixed",
    max_questions: int = 5,
    starting_difficulty: Difficulty = "medium",
) -> InterviewState:
    return InterviewState(
        session_id=session_id,
        candidate=candidate,
        job=job,
        skill_gap=skill_gap,
        fit=fit,
        interview_type=interview_type,
        asked=[],
        answers=[],
        feedback=[],
        current_difficulty=starting_difficulty,
        follow_ups_used=0,
        max_questions=max_questions,
        context={},
        topic=None,
        retrieved=[],
    )
