"""Role classifier: a feedforward network over resume embeddings (owner: A)."""

from app.fnn.predict import load_fit_model, predict_fit

__all__ = ["load_fit_model", "predict_fit"]
