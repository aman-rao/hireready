"""Final interview report (owner: B)."""

from pydantic import BaseModel

from app.agent import prompts
from app.agent.llm import complete_json
from app.agent.state import InterviewState, session_lock
from app.schemas import InterviewReport

# session_id -> (answer count, report): page reloads don't re-call the LLM.
_cache: dict[str, tuple[int, InterviewReport]] = {}


class _ReportOut(BaseModel):
    prep_plan: list[str]


def build_report(state: InterviewState) -> InterviewReport:
    """Cached until a new answer is recorded. Raises LLMConfigError / LLMError (nothing cached then)."""
    with session_lock(state["session_id"]):
        cached = _cache.get(state["session_id"])
        if cached and cached[0] == len(state["feedback"]):
            return cached[1]
        report = _build(state)
        _cache[state["session_id"]] = (len(state["feedback"]), report)
        return report


def _build(state: InterviewState) -> InterviewReport:
    scores = [fb.score for fb in state["feedback"]]
    overall = round(sum(scores) / len(scores), 2) if scores else 0.0

    per_question_summary = "\n".join(
        f"- [{q.skill or q.type}] {q.text}\n  score {fb.score}; gaps: {'; '.join(fb.improvements) or 'none'}"
        for q, fb in zip(state["asked"], state["feedback"])
    )
    plan = complete_json(
        prompts.REPORT_SYSTEM,
        prompts.REPORT_USER.format(
            job_title=state["job"].title,
            missing_skills=", ".join(state["skill_gap"].missing) or "(none)",
            per_question_summary=per_question_summary or "(no answers)",
        ),
        _ReportOut,
    )

    return InterviewReport(
        session_id=state["session_id"],
        overall_score=overall,
        per_question=list(state["feedback"]),
        skill_gap=state["skill_gap"],
        fit=state["fit"],
        prep_plan=plan.prep_plan,
    )
