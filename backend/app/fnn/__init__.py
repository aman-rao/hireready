"""Role classifier: a feedforward network over resume embeddings (owner: A)."""

from app.fnn.predict import SHORT_RESUME_CHARS, load_fit_model, predict_fit, resume_too_short

__all__ = ["SHORT_RESUME_CHARS", "load_fit_model", "predict_fit", "resume_too_short"]
