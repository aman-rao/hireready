"""Role prediction for the dashboard (spec 6.2 / 7.3, owner: A).

predict_fit() embeds the resume exactly as the training data was embedded
(features.resume_vectors) and runs the saved role classifier on it. The model
is loaded once per process; call load_fit_model() at app startup so the first
request doesn't wait for it.

Short resumes: very short text is unlike the training data (only 2% of
training resumes are under SHORT_RESUME_CHARS characters), and predictions on
it are unreliable. The FitPrediction schema has no field for that, so the API
layer can call resume_too_short() and show a hint such as "add more detail
for a better prediction".

Unusual resumes: the resume VAE (app/vae) scores the same embedding, and
FitPrediction.unusual is True when the resume is unlike the training resumes.
"""

import logging
import threading

import numpy as np
import torch

from app.fnn.artifacts import MODELS_DIR, load_model
from app.fnn.features import resume_vectors
from app.schemas import CandidateProfile, FitPrediction

log = logging.getLogger(__name__)

TOP_ROLES = 3  # the dashboard shows the three most likely roles
SHORT_RESUME_CHARS = 1200

_lock = threading.Lock()
_loaded = None  # (model, labels)


def load_fit_model(models_dir=MODELS_DIR):
    """Load the saved model (once) and return (model, labels). Safe to call from several threads."""
    global _loaded
    if _loaded is None:
        with _lock:
            if _loaded is None:
                model, labels, info = load_model(models_dir)
                log.info("loaded FNN: %d roles, test macro-F1 %.3f", len(labels), info["test_metrics"]["macro_f1"])
                _loaded = (model, labels)
    return _loaded


def resume_text(profile: CandidateProfile) -> str:
    """The text the prediction is made from: the resume itself, or the extracted fields if it's empty."""
    if profile.raw_text.strip():
        return profile.raw_text
    parts = [", ".join(profile.skills)]
    for job in profile.experience:
        parts.append(" ".join([job.title, job.company, *job.highlights]))
    parts.extend(profile.education)
    return "\n".join(p for p in parts if p.strip())


def resume_too_short(profile: CandidateProfile) -> bool:
    """True if the resume is too short for a reliable role prediction."""
    return len(resume_text(profile).strip()) < SHORT_RESUME_CHARS


def predict_fit(profile: CandidateProfile) -> FitPrediction:
    """Spec 6.2. The most likely role, its probability, and the top 3 roles with probabilities.

    Raises ValueError if the profile has no text at all.
    """
    text = resume_text(profile)
    if not text.strip():
        raise ValueError("Can't predict a role: the profile has no resume text, skills or experience.")
    if resume_too_short(profile):
        log.info("short resume (%d characters): role prediction may be unreliable", len(text.strip()))

    from app.vae.predict import unusual_vectors  # imported here, not at the top: app.vae imports app.fnn

    model, labels = load_fit_model()
    vectors = resume_vectors([text])  # one embedding, shared by the FNN and the VAE
    with torch.inference_mode():
        probs = torch.softmax(model(torch.from_numpy(vectors)), dim=1)[0].numpy()
    unusual = bool(unusual_vectors(vectors)[0])

    top = np.argsort(-probs)[:TOP_ROLES]
    top_roles = [(labels[i], round(float(probs[i]), 4)) for i in top]
    return FitPrediction(predicted_role=top_roles[0][0], confidence=top_roles[0][1], top_roles=top_roles,
                         unusual=unusual)


def _reset() -> None:
    """Forget the loaded model. For tests only."""
    global _loaded
    with _lock:
        _loaded = None
