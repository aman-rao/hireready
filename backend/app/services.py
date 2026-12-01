"""Chooses mock or real implementations, separately for A's and B's modules.

Set in the repo-root .env:
  MOCK_A=0, MOCK_B=0  the real app: A's parsing/FNN and B's agent. Needs
            `pip install -r requirements.txt` and `python scripts/ingest.py`.
            With LLM_PROVIDER=fake it runs offline with no API key.
  MOCK_A=1 / MOCK_B=1  mocks for a light install (no torch/Chroma), e.g. frontend-only work.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

MOCK_A = os.getenv("MOCK_A", "1") == "1"
MOCK_B = os.getenv("MOCK_B", "1") == "1"

if MOCK_A:
    from app.mocks import DocumentError, compute_skill_gap, parse_documents, predict_fit  # noqa: F401
else:
    from app.fnn import predict_fit  # noqa: F401
    from app.parsing import DocumentError, compute_skill_gap, parse_documents  # noqa: F401

if MOCK_B:
    from app.mocks import (  # noqa: F401
        LLMError, build_report, new_interview_state, next_question, submit_answer,
    )
else:
    from app.agent import build_report, new_interview_state, next_question, submit_answer  # noqa: F401
    from app.agent.llm import LLMError  # noqa: F401
