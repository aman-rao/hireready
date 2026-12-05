"""Is this resume unlike the training resumes? Saving, loading and scoring the VAE (owner: A).

The role classifier always picks one of its roles, even for a resume unlike
anything it was trained on, and its softmax confidence is often high on such
inputs (Hendrycks & Gimpel, 2017). The VAE models what training resumes look
like; a resume it reconstructs badly (score above the saved threshold) gets
FitPrediction.unusual = True, and the dashboard tells the user to treat the
role prediction with caution. Advisory only: it blocks nothing.

Files in backend/models/, committed next to fnn.pt:
- vae.pt: the state_dict (weights plus input standardisation), loaded with weights_only=True
- vae_meta.json: network shape, novelty threshold, feature metadata, training settings, metrics

Loading refuses a model whose features don't match the current encoder, the
same check as app/fnn/artifacts.load_model(). Call load_vae() at app startup.
"""

import json
import logging
import threading
from datetime import date
from pathlib import Path

import numpy as np
import torch

from app.fnn.artifacts import MODELS_DIR, ModelMismatchError
from app.fnn.features import feature_metadata, resume_vectors
from app.vae.model import ResumeVAE

log = logging.getLogger(__name__)

WEIGHTS_FILE = "vae.pt"
META_FILE = "vae_meta.json"

_lock = threading.Lock()
_loaded = None  # (model, threshold)


def save_vae(model: ResumeVAE, threshold: float, training: dict, metrics: dict, data_info: dict,
             models_dir: Path = MODELS_DIR) -> None:
    """Write vae.pt and vae_meta.json."""
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), models_dir / WEIGHTS_FILE)
    info = {
        "model": {"class": type(model).__name__, "input_dim": model.input_dim,
                  "hidden_dim": model.hidden_dim, "latent_dim": model.latent_dim},
        "threshold": threshold,
        "features": feature_metadata(),
        "training": training,
        "metrics": metrics,
        "data": data_info,
        "created": date.today().isoformat(),
        "torch_version": torch.__version__,
    }
    (models_dir / META_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def load_vae(models_dir: Path = MODELS_DIR) -> tuple[ResumeVAE, float]:
    """Load the saved VAE (once) and return (model in eval mode, threshold). Safe to call from several threads.

    Raises FileNotFoundError if the files are missing, and ModelMismatchError if
    the model was trained on differently made features (retrain it).
    """
    global _loaded
    if _loaded is None:
        with _lock:
            if _loaded is None:
                info = json.loads((models_dir / META_FILE).read_text(encoding="utf-8"))
                current = feature_metadata()
                if info["features"] != current:
                    raise ModelMismatchError(
                        f"The saved VAE was trained on different features (saved {info['features']}, "
                        f"current {current}). Retrain it with `python -m app.vae.train`."
                    )
                shape = info["model"]
                model = ResumeVAE(shape["input_dim"], shape["hidden_dim"], shape["latent_dim"])
                model.load_state_dict(torch.load(models_dir / WEIGHTS_FILE, weights_only=True))
                model.eval()
                log.info("loaded VAE: latent %d, threshold %.4f", model.latent_dim, info["threshold"])
                _loaded = (model, float(info["threshold"]))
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
