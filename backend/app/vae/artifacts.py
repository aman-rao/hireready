"""Saving and loading the trained resume VAE (owner: A).

Two files in backend/models/, committed next to fnn.pt so teammates don't need to retrain:
- vae.pt: the model's state_dict (weights plus the input standardisation).
  Loading uses weights_only=True, so the file can't run code.
- vae_meta.json: network shape, the novelty threshold, how the input features
  are made, training settings and evaluation numbers.

load_vae_files() refuses a model whose features don't match the current
encoder and text preparation, the same check as app/fnn/artifacts.load_model().
"""

import json
from datetime import date
from pathlib import Path

import torch

from app.fnn.artifacts import MODELS_DIR, ModelMismatchError
from app.fnn.features import feature_metadata
from app.vae.model import ResumeVAE

WEIGHTS_FILE = "vae.pt"
META_FILE = "vae_meta.json"


def save_vae(model: ResumeVAE, threshold: float, training: dict, metrics: dict, data_info: dict,
             models_dir: Path = MODELS_DIR) -> Path:
    """Write vae.pt and vae_meta.json. Returns the directory."""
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
    return models_dir


def load_vae_files(models_dir: Path = MODELS_DIR) -> tuple[ResumeVAE, float, dict]:
    """(model in eval mode, novelty threshold, saved metadata).

    Raises FileNotFoundError if the files are missing, and ModelMismatchError
    if the model was trained on differently made features (retrain it).
    """
    info = json.loads((models_dir / META_FILE).read_text(encoding="utf-8"))
    current = feature_metadata()
    if info["features"] != current:
        differences = {k: (info["features"].get(k), current.get(k)) for k in current if info["features"].get(k) != current.get(k)}
        raise ModelMismatchError(
            f"The saved VAE was trained on different features (saved vs current: {differences}). "
            "Retrain it with `python -m app.vae.train`."
        )
    shape = info["model"]
    model = ResumeVAE(input_dim=shape["input_dim"], hidden_dim=shape["hidden_dim"], latent_dim=shape["latent_dim"])
    model.load_state_dict(torch.load(models_dir / WEIGHTS_FILE, weights_only=True))
    model.eval()
    return model, float(info["threshold"]), info
