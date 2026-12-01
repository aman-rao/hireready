"""Chooses mock or real implementations, separately for A's and B's modules.

Set in the repo-root .env:
  MOCK_A=1  until A's parsing/, fnn/ and skill-gap code land (they're empty now)
  MOCK_B=1  for a light install (no torch/Chroma); MOCK_B=0 uses B's real agent,
            which needs `pip install -r requirements.txt` and `python scripts/ingest.py`.
            With MOCK_B=0 and LLM_PROVIDER=fake it runs offline with no API key.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

MOCK_A = os.getenv("MOCK_A", "1") == "1"
MOCK_B = os.getenv("MOCK_B", "1") == "1"

if MOCK_A:
    from app.mocks import compute_skill_gap, parse_documents, predict_fit  # noqa: F401
else:
    # Confirm these import paths with A when their code lands.
    from app.fnn import predict_fit  # noqa: F401
    from app.parsing import compute_skill_gap, parse_documents  # noqa: F401

if MOCK_B:
    from app.mocks import (  # noqa: F401
        LLMError, build_report, new_interview_state, next_question, submit_answer,
    )
else:
    from app.agent import build_report, new_interview_state, next_question, submit_answer  # noqa: F401
    from app.agent.llm import LLMError  # noqa: F401
