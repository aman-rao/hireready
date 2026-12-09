"""Save/load/score the resume VAE; sets FitPrediction.unusual (advisory only) (owner: A).

Softmax confidence is often high even on unfamiliar inputs, hence this separate check.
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
    """(model, threshold), loaded once; thread-safe. Raises FileNotFoundError or ModelMismatchError."""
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
    """Per-row bool for resume embeddings: True if the novelty score is above the threshold."""
    model, threshold = load_vae()
    with torch.inference_mode():
        scores = model.score(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))).numpy()
    return scores > threshold


def resume_is_unusual(text: str) -> bool:
    return bool(unusual_vectors(resume_vectors([text]))[0])
