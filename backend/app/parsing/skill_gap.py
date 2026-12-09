"""Skill gap between a resume and a job description, by canonical skill name (owner: A).

Order matters: the agent asks in list order, so lists follow the JD, required first.
"""

from app.parsing.skills import alternatives, normalize_skills
from app.schemas import CandidateProfile, JobProfile, SkillGap


def compute_skill_gap(c: CandidateProfile, j: JobProfile) -> SkillGap:
    """An "A or B" job skill is matched by either, listed under the one the candidate has."""
    resume = normalize_skills(c.skills)
    required = normalize_skills(j.required_skills)
    required_keys = {s.lower() for s in required}
    # A skill in both job lists counts as required.
    nice = [s for s in normalize_skills(j.nice_to_have) if s.lower() not in required_keys]

    have = {s.lower(): s for s in resume}
    matched, missing, mentioned = [], [], set()
    for skill in required + nice:
        options = alternatives(skill)
        mentioned.update(o.lower() for o in options)
        held = [have[o.lower()] for o in options if o.lower() in have]
        if held:
            matched.extend(h for h in held if h not in matched)
        else:
            missing.append(skill)

    return SkillGap(
        matched=matched,
        missing=missing,
        extra=[s for s in resume if s.lower() not in mentioned],
    )
