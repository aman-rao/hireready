"""FNN input features: resume text -> one embedding (spec 7.3, owner: A).

Training (app/fnn/data.py) and prediction (predict_fit) must turn text into
vectors in exactly the same way, so both go through this module.
"""

import re

import numpy as np

from app.encoders import EMBEDDING_MODEL, embed_documents, pooling_description
from app.parsing import normalize_text

BATCH_TEXTS = 128  # texts embedded per call, to keep memory use flat on large datasets


def prepare_text(text: str) -> str:
    """Clean resume text the same way for training data and uploaded resumes.

    Applies the app's normal cleanup (normalize_text, which parse_documents also
    uses), then drops lines with no letters or digits, such as OCR leftovers
    like "________".
    """
    lines = normalize_text(text).split("\n")
    kept = [line for line in lines if re.search(r"[^\W_]", line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def resume_vectors(texts: list[str], progress=None) -> np.ndarray:
    """One unit-length embedding per resume, as a float32 array of shape (len(texts), dim).

    progress, if given, is called as progress(done, total) after each batch.
    """
    prepared = [prepare_text(t) for t in texts]
    out = []
    for start in range(0, len(prepared), BATCH_TEXTS):
        out.extend(embed_documents(prepared[start : start + BATCH_TEXTS]))
        if progress:
            progress(min(start + BATCH_TEXTS, len(prepared)), len(prepared))
    return np.asarray(out, dtype=np.float32)


def feature_metadata() -> dict:
    """Describes how features are made. Saved with the model so a mismatch is caught at load time."""
    return {"embedding_model": EMBEDDING_MODEL, "pooling": pooling_description(), "text_prep": "normalize_text + drop non-alphanumeric lines"}
