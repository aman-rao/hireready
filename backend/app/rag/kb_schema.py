"""Schema of data/kb/*.jsonl lines; the fields become Chroma metadata (owner: B)."""

import hashlib
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas import Difficulty

KBKind = Literal["question", "doc"]
# A single question is either technical or behavioral; "mixed" is a session setting.
KBInterviewType = Literal["technical", "behavioral"]


class KBEntry(BaseModel):
    kind: KBKind
    text: str = Field(min_length=10)
    source: str = Field(min_length=1)  # e.g. "seed-handwritten", "llm-generated-reviewed"
    skill: str = Field(min_length=1)  # canonical name, e.g. "Python"; behavioral uses a theme
    interview_type: KBInterviewType
    difficulty: Difficulty | None = None
    title: str | None = None  # docs only

    @model_validator(mode="after")
    def _check_kind_fields(self) -> "KBEntry":
        if self.kind == "question" and self.difficulty is None:
            raise ValueError("questions must have a difficulty")
        if self.kind == "doc" and not self.title:
            raise ValueError("docs must have a title")
        return self

    @property
    def id(self) -> str:
        """Content-derived, so re-running ingestion never duplicates entries."""
        key = f"{self.kind}|{self.skill}|{self.text.strip().lower()}"
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
