"""HireReady backend. Loads the repo-root .env once, before any module reads its settings."""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
