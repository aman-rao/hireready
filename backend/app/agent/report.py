"""Final interview report (spec 6.2, owner: B)."""

from pydantic import BaseModel

from app.agent import prompts
from app.agent.llm import complete_json
from app.agent.state import InterviewState, session_lock
from app.schemas import InterviewReport

# session_id -> (number of answers it was built from, report). Reloading the
# report page then returns the same report instead of a new LLM call.
_cache: dict[str, tuple[int, InterviewReport]] = {}


class _ReportOut(BaseModel):
    prep_plan: list[str]


def build_report(state: InterviewState) -> InterviewReport:
    """Spec 6.2. overall_score is the mean per-question score on the same 1-5 scale.

    Cached per session: calling it again returns the same report until another
    answer is recorded. Raises LLMConfigError / LLMError if Claude can't write
    the prep plan; nothing is cached then, so the report can be requested again.
    """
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
