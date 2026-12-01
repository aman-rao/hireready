"""Skill normalisation and skill gap (Part A)."""

import json
from pathlib import Path

import pytest

from app.parsing import compute_skill_gap
from app.parsing.skills import KB_SKILLS, alternatives, find_skills, normalize_skill, normalize_skills
from app.schemas import CandidateProfile, JobProfile

KB_DIR = Path(__file__).resolve().parents[1] / "data" / "kb"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("JS", ["JavaScript"]),
        ("python3", ["Python"]),
        ("Python 3.10", ["Python"]),
        ("k8s", ["Kubernetes"]),
        ("PostgreSQL", ["SQL"]),
        ("deep-learning", ["Deep Learning"]),
        ("Data Structures and Algorithms", ["Data Structures", "Algorithms"]),
        ("sklearn", ["scikit-learn"]),
        ("some niche tool", ["Some Niche Tool"]),  # unknown, lowercase -> capitalised
        ("FastAPI", ["FastAPI"]),  # unknown, mixed case -> kept
        ("", []),
    ],
)
def test_normalize_skill(raw, expected):
    assert normalize_skill(raw) == expected


def test_alternatives_are_normalised_and_kept_together():
    assert normalize_skill("pytorch or tensorflow") == ["PyTorch or TensorFlow"]
    assert normalize_skill("AWS or Amazon Web Services") == ["AWS"]  # both parts are the same skill
    assert alternatives("AWS or GCP or Azure") == ["AWS", "GCP", "Azure"]
    assert alternatives("Python") == ["Python"]


def test_normalize_skills_dedupes_in_order():
    assert normalize_skills(["JS", "javascript", "Python", "python3"]) == ["JavaScript", "Python"]


def test_find_skills_avoids_false_matches():
    found = find_skills("Built React apps in JavaScript; versioned with GitHub; deployed on k8s.")
    assert found == ["React", "JavaScript", "Git", "Kubernetes"]
    assert "Java" not in found  # not inside "JavaScript"
    assert find_skills("I like to react quickly and rest on weekends.") == []  # case-sensitive words


def test_kb_skills_match_the_knowledge_base_exactly():
    kb = {
        json.loads(line)["skill"]
        for path in KB_DIR.glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["interview_type"] == "technical"
    }
    assert set(KB_SKILLS) == kb
    assert all(normalize_skill(s) == [s] for s in KB_SKILLS)


def _gap(resume, required, nice=()):
    c = CandidateProfile(skills=list(resume), experience=[], raw_text="x")
    j = JobProfile(title="Role", required_skills=list(required), nice_to_have=list(nice), raw_text="x")
    return compute_skill_gap(c, j)


def test_skill_gap_uses_canonical_names_and_job_order():
    gap = _gap(["JS", "python3", "SQL"], ["Python", "Docker", "JavaScript"], ["Kubernetes"])
    assert gap.matched == ["Python", "JavaScript"]
    assert gap.missing == ["Docker", "Kubernetes"]  # required first, then nice-to-have
    assert gap.extra == ["SQL"]


def test_skill_gap_alternatives():
    gap = _gap(["PyTorch", "SQL"], ["PyTorch or TensorFlow", "Docker"])
    assert gap.matched == ["PyTorch"]  # listed by the option the candidate has
    assert gap.missing == ["Docker"]
    assert gap.extra == ["SQL"]

    gap = _gap(["SQL"], ["PyTorch or TensorFlow"])
    assert gap.missing == ["PyTorch or TensorFlow"]


def test_skill_in_both_job_lists_counts_as_required():
    gap = _gap([], ["Python"], ["Python", "Docker"])
    assert gap.missing == ["Python", "Docker"]
