"""Skill gap between a resume and a job description (spec 6.2, owner: A).

Plain set logic on canonical skill names (see skills.py), so the result is
deterministic and easy to explain on the dashboard.

Order matters: the interview agent (app/agent/topics.py) asks about missing
skills first, then matched ones, in list order. Lists therefore follow the
job description's order, with required skills before nice-to-have ones.

A job skill can name alternatives ("PyTorch or TensorFlow"). It counts as
matched if the candidate has any of them, and is listed under matched by the
one they have.
"""

from app.parsing.skills import alternatives, normalize_skills
from app.schemas import CandidateProfile, JobProfile, SkillGap


def compute_skill_gap(c: CandidateProfile, j: JobProfile) -> SkillGap:
    """Spec 6.2. Compare the candidate's skills with the job's.

    - matched: job skills (required, then nice-to-have) the candidate has
    - missing: required skills the candidate lacks, then nice-to-have ones
    - extra:   candidate skills the job doesn't mention, in resume order

    Skills are compared by canonical name, case-insensitively, so "JS" on the
    resume matches "JavaScript" in the job description.
    """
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
