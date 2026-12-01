"""Mock implementations of the spec 6.2 functions (shared; maintained by C).

Same signatures and state shape as the real modules, with no heavy imports
(no torch, Chroma, LangGraph or LLM), so the frontend can be built on a light
install. services.py decides per owner whether these or the real ones are used.

A's mocks: parse_documents, predict_fit, compute_skill_gap.
B's mocks: new_interview_state, next_question, submit_answer, build_report,
matching app.agent's routing rules, with simple length-based scoring
(under 15 words -> 2 and a follow-up, 15-59 -> 3, 60+ -> 4). For frontend
development only; the UI shows a "Mock mode" banner while they're in use.
"""

import os
import time
import uuid

from app.schemas import (
    CandidateProfile, Chunk, Experience, Feedback, FitPrediction,
    InterviewReport, JobProfile, Question, SkillGap,
)

_LATENCY = float(os.getenv("MOCK_LATENCY") or 0)  # seconds; exercises loading states
_LEVELS = ["easy", "medium", "hard"]


class LLMError(RuntimeError):
    """Stand-in for app.agent.llm.LLMError when B's code is mocked."""


class LLMConfigError(LLMError):
    """Stand-in for app.agent.llm.LLMConfigError when B's code is mocked."""


def check_llm(force: bool = False) -> dict:
    """Stand-in for app.agent.llm.check_llm: mocks need no LLM."""
    return {"provider": "mock", "model": None, "ready": True, "kind": "mock",
            "reason": "Mock mode: sample data, no models or AI are running."}


class DocumentError(ValueError):
    """Stand-in for app.parsing.DocumentError when A's code is mocked."""


def _wait() -> None:
    if _LATENCY:
        time.sleep(_LATENCY)


# ---------------------------------------------------------------- A (mocked)

def parse_documents(resume_bytes: bytes, resume_filename: str, jd_text: str) -> tuple[CandidateProfile, JobProfile]:
    _wait()
    candidate = CandidateProfile(
        name="Alex Rivera",
        skills=["Python", "Machine Learning", "SQL", "Statistics", "Pandas"],
        experience=[
            Experience(title="Data Analyst", company="Northwind Analytics", duration="2 years",
                       highlights=["Built churn model in scikit-learn", "Automated SQL reporting"]),
        ],
        education=["BSc Computer Science"],
        raw_text=resume_bytes.decode("utf-8", errors="ignore")[:5000],
    )
    job = JobProfile(
        title="Machine Learning Engineer",
        required_skills=["Python", "Machine Learning", "Deep Learning", "Docker"],
        nice_to_have=["System Design"],
        raw_text=jd_text,
    )
    return candidate, job


def predict_fit(profile: CandidateProfile) -> FitPrediction:
    _wait()
    top = [("Data Science", 0.58), ("ML Engineer", 0.31), ("Data Engineering", 0.07)]
    return FitPrediction(predicted_role=top[0][0], confidence=top[0][1], top_roles=top)


def compute_skill_gap(c: CandidateProfile, j: JobProfile) -> SkillGap:
    cs, js = {s.lower() for s in c.skills}, {s.lower() for s in j.required_skills}
    return SkillGap(
        matched=[s for s in j.required_skills if s.lower() in cs],
        missing=[s for s in j.required_skills if s.lower() not in cs],
        extra=[s for s in c.skills if s.lower() not in js],
    )


# ---------------------------------------------------------------- B (mocked)

_TECH = {
    "Deep Learning": "What causes vanishing gradients, and how do modern architectures avoid them?",
    "Python": "How does the Global Interpreter Lock affect multithreaded Python programs?",
    "Docker": "What goes into a small, production-ready Docker image for a model-serving API?",
    "Machine Learning": "How do you decide whether a model is overfitting, and what do you do about it?",
}
_BEHAVIORAL = [
    ("Teamwork", "Tell me about a time you had to rely on a teammate to deliver something important."),
    ("Conflict Resolution", "Describe a technical disagreement with a colleague and how it was resolved."),
    ("Handling Failure", "Tell me about a project that didn't go as planned. What did you learn?"),
]


def new_interview_state(session_id, candidate, job, skill_gap, fit, interview_type="mixed",
                        max_questions=5, starting_difficulty="medium") -> dict:
    return dict(session_id=session_id, candidate=candidate, job=job, skill_gap=skill_gap, fit=fit,
                interview_type=interview_type, asked=[], answers=[], feedback=[],
                current_difficulty=starting_difficulty, follow_ups_used=0,
                max_questions=max_questions, context={}, topic=None, retrieved=[])


def _chunks(skill: str, qtype: str, difficulty: str) -> list[Chunk]:
    # Pre-rerank ranks are deliberately shuffled so the UI can show reordering.
    pre = [6, 1, 14, 3, 9]
    kinds = ["question", "question", "question", "doc", "doc"]
    return [
        Chunk(
            id=uuid.uuid4().hex[:12],
            text=f"Sample {kinds[i]} #{i + 1} about {skill}: reference material the interviewer used.",
            source="mock",
            metadata={"kind": kinds[i], "skill": skill, "interview_type": qtype,
                      "difficulty": difficulty, "pre_rerank_rank": pre[i]},
            score=round(4.2 - i * 1.1, 2),  # cross-encoder logits, not 0-1
        )
        for i in range(5)
    ]


def next_question(state: dict) -> Question | None:
    if len(state["asked"]) > len(state["answers"]):  # pending: same question again
        return state["asked"][-1]
    if len(state["asked"]) >= state["max_questions"]:
        return None
    _wait()

    if state["feedback"]:
        last_q, last_fb = state["asked"][-1], state["feedback"][-1]
        if last_fb.score <= 2 and not last_q.is_follow_up:
            q = Question(id=uuid.uuid4().hex[:12], type=last_q.type, skill=last_q.skill,
                         difficulty=last_q.difficulty, is_follow_up=True,
                         context_chunk_ids=last_q.context_chunk_ids,
                         text=f"Let's dig a little deeper. Could you expand on this: {last_fb.improvements[0]}")
            state["asked"].append(q)
            state["context"][q.id] = state["context"].get(last_q.id, [])
            state["follow_ups_used"] += 1
            return q
        i = _LEVELS.index(state["current_difficulty"])
        if last_fb.score >= 4:
            state["current_difficulty"] = _LEVELS[min(i + 1, 2)]
        elif last_fb.score <= 2:
            state["current_difficulty"] = _LEVELS[max(i - 1, 0)]

    n = len([q for q in state["asked"] if not q.is_follow_up])
    itype = state["interview_type"]
    qtype = ("technical" if n % 2 == 0 else "behavioral") if itype == "mixed" else itype
    index = n // 2 if itype == "mixed" else n
    if qtype == "technical":
        skills = list(state["skill_gap"].missing) + list(state["skill_gap"].matched) or ["Python"]
        skill = skills[index % len(skills)]
        text = _TECH.get(skill, f"Walk me through how you have used {skill} in a real project.")
    else:
        skill, text = _BEHAVIORAL[index % len(_BEHAVIORAL)]

    chunks = _chunks(skill, qtype, state["current_difficulty"])
    q = Question(id=uuid.uuid4().hex[:12], text=text, type=qtype, skill=skill,
                 difficulty=state["current_difficulty"], context_chunk_ids=[c.id for c in chunks[:2]])
    state["asked"].append(q)
    state["context"][q.id] = chunks
    return q


def submit_answer(state: dict, question_id: str, answer: str) -> Feedback:
    if len(state["asked"]) <= len(state["answers"]):
        raise ValueError("no question is waiting for an answer")
    current = state["asked"][-1]
    if current.id != question_id:
        raise ValueError(f"question {question_id} is not the current question ({current.id})")
    _wait()
    words = len(answer.split())
    score = 1 if words == 0 else 2 if words < 15 else 3 if words < 60 else 4
    fb = Feedback(
        question_id=current.id, score=score,
        strengths=["Answered the question directly."] if words >= 15 else [],
        improvements=["Add a concrete example from your own experience."]
        + (["Explain the reasoning in more depth."] if words < 60 else []),
        model_answer_outline="- Situation\n- Task\n- Action\n- Result, with a measurable outcome"
        if current.type == "behavioral" else
        f"- Define the key idea behind {current.skill}\n- Explain how it works\n- Give an example\n- Mention a trade-off",
    )
    state["answers"].append(answer)
    state["feedback"].append(fb)
    return fb


def build_report(state: dict) -> InterviewReport:
    _wait()
    scores = [fb.score for fb in state["feedback"]]
    return InterviewReport(
        session_id=state["session_id"],
        overall_score=round(sum(scores) / len(scores), 2) if scores else 0.0,
        per_question=list(state["feedback"]),
        skill_gap=state["skill_gap"],
        fit=state["fit"],
        prep_plan=[f"Study {s}: it is required for the role but missing from your resume."
                   for s in state["skill_gap"].missing[:3]]
        + ["Practise answering out loud, using the STAR structure for behavioral questions."],
    )
