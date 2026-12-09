"""FNN input features: resume text -> embedding, shared by training and prediction (owner: A)."""

import re

import numpy as np

from app.encoders import EMBEDDING_MODEL, embed_documents, pooling_description
from app.parsing import normalize_text

BATCH_TEXTS = 128  # keeps memory flat on large datasets


def prepare_text(text: str) -> str:
    """normalize_text, then drop lines with no letters/digits (OCR leftovers like "____")."""
    lines = normalize_text(text).split("\n")
    kept = [line for line in lines if re.search(r"[^\W_]", line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def resume_vectors(texts: list[str], progress=None) -> np.ndarray:
    """Unit-length float32 embeddings, shape (len(texts), dim); progress(done, total) per batch."""
    prepared = [prepare_text(t) for t in texts]
    out = []
    for start in range(0, len(prepared), BATCH_TEXTS):
        out.extend(embed_documents(prepared[start : start + BATCH_TEXTS]))
        if progress:
            progress(min(start + BATCH_TEXTS, len(prepared)), len(prepared))
    return np.asarray(out, dtype=np.float32)


def feature_metadata() -> dict:
    """Saved with the model so a feature mismatch is caught at load time."""
    return {"embedding_model": EMBEDDING_MODEL, "pooling": pooling_description(), "text_prep": "normalize_text + drop non-alphanumeric lines"}
