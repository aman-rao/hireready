"""Is this resume unlike the training resumes? (owner: A)

The role classifier always picks one of its roles, even for a resume unlike
anything it was trained on, and its softmax confidence is often high on such
inputs (Hendrycks & Gimpel, 2017). The VAE models what training resumes look
like; a resume it reconstructs badly (score above the saved threshold) gets
FitPrediction.unusual = True, and the dashboard tells the user to treat the
role prediction with caution. Advisory only: it blocks nothing.

The model is loaded once per process; call load_vae() at app startup.
"""

import logging
import threading

import numpy as np
import torch

from app.fnn.artifacts import MODELS_DIR
from app.fnn.features import resume_vectors
from app.vae.artifacts import load_vae_files

log = logging.getLogger(__name__)

_lock = threading.Lock()
_loaded = None  # (model, threshold)


def load_vae(models_dir=MODELS_DIR):
    """Load the saved VAE (once) and return (model, threshold). Safe to call from several threads."""
    global _loaded
    if _loaded is None:
        with _lock:
            if _loaded is None:
                model, threshold, info = load_vae_files(models_dir)
                log.info("loaded VAE: latent %d, threshold %.4f", model.latent_dim, threshold)
                _loaded = (model, threshold)
    return _loaded


def unusual_vectors(X: np.ndarray) -> np.ndarray:
    """Boolean per row of X (resume embeddings from features.resume_vectors): True if above the threshold."""
    model, threshold = load_vae()
    with torch.inference_mode():
        scores = model.score(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))).numpy()
    return scores > threshold


def resume_is_unusual(text: str) -> bool:
    """True if the resume text is unlike the resumes the role classifier was trained on."""
    return bool(unusual_vectors(resume_vectors([text]))[0])


def _reset() -> None:
    """Forget the loaded model. For tests only."""
    global _loaded
    with _lock:
        _loaded = None
