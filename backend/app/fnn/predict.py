"""Role prediction for the dashboard, plus the VAE "unusual resume" flag (owner: A).

Call load_fit_model() at startup so the first request doesn't wait for the model.
"""

import logging
import threading

import numpy as np
import torch

from app.fnn.artifacts import MODELS_DIR, load_model
from app.fnn.features import resume_vectors
from app.schemas import CandidateProfile, FitPrediction

log = logging.getLogger(__name__)

TOP_ROLES = 3
SHORT_RESUME_CHARS = 1200  # only 2% of training resumes are shorter; predictions below this are unreliable

_lock = threading.Lock()
_loaded = None  # (model, labels)


def load_fit_model(models_dir=MODELS_DIR):
    """(model, labels), loaded once; thread-safe."""
    global _loaded
    if _loaded is None:
        with _lock:
            if _loaded is None:
                model, labels, info = load_model(models_dir)
                log.info("loaded FNN: %d roles, test macro-F1 %.3f", len(labels), info["test_metrics"]["macro_f1"])
                _loaded = (model, labels)
    return _loaded


def resume_text(profile: CandidateProfile) -> str:
    """The raw resume text, or the extracted fields if it's empty."""
    if profile.raw_text.strip():
        return profile.raw_text
    parts = [", ".join(profile.skills)]
    for job in profile.experience:
        parts.append(" ".join([job.title, job.company, *job.highlights]))
    parts.extend(profile.education)
    return "\n".join(p for p in parts if p.strip())


def resume_too_short(profile: CandidateProfile) -> bool:
    return len(resume_text(profile).strip()) < SHORT_RESUME_CHARS


def predict_fit(profile: CandidateProfile) -> FitPrediction:
    """Top role, its probability and the top 3 roles. Raises ValueError if the profile has no text."""
    text = resume_text(profile)
    if not text.strip():
        raise ValueError("Can't predict a role: the profile has no resume text, skills or experience.")
    if resume_too_short(profile):
        log.info("short resume (%d characters): role prediction may be unreliable", len(text.strip()))

    from app.vae.predict import unusual_vectors  # lazy: app.vae imports app.fnn

    model, labels = load_fit_model()
    vectors = resume_vectors([text])  # shared by the FNN and the VAE
    with torch.inference_mode():
        probs = torch.softmax(model(torch.from_numpy(vectors)), dim=1)[0].numpy()
    unusual = bool(unusual_vectors(vectors)[0])

    top = np.argsort(-probs)[:TOP_ROLES]
    top_roles = [(labels[i], round(float(probs[i]), 4)) for i in top]
    return FitPrediction(predicted_role=top_roles[0][0], confidence=top_roles[0][1], top_roles=top_roles,
                         unusual=unusual)
