"""Chooses mock or real implementations, separately for A's and B's modules.

Set in the repo-root .env:
  MOCK_A=0, MOCK_B=0  the real app: A's parsing/FNN and B's agent. Needs
            `pip install -r requirements.txt`, `python scripts/ingest.py` and an
            ANTHROPIC_API_KEY.
  MOCK_A=1 / MOCK_B=1  developer mocks for a light install (no torch/Chroma), e.g.
            frontend-only work. The UI shows a "Mock mode" banner when they're on.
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
        LLMConfigError, LLMError, build_report, check_llm, new_interview_state, next_question, submit_answer,
    )
else:
    from app.agent import build_report, new_interview_state, next_question, submit_answer  # noqa: F401
    from app.agent.llm import LLMConfigError, LLMError, check_llm  # noqa: F401
