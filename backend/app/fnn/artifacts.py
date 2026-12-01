"""Saving and loading the trained role classifier (spec 7.3, owner: A).

Two files in backend/models/, committed so teammates don't need to retrain:
- fnn.pt: the model's state_dict (weights plus the input standardisation),
  saved and loaded as in the PyTorch tutorial "Save and Load the Model".
  Loading uses weights_only=True, so the file can't run code.
- label_map.json: class index -> role name, plus everything needed to check
  the model is used correctly: how its input features are made, the network
  shape, training settings, the data it was trained on, and test metrics.

load_model() refuses a model whose features don't match the current encoder
and text preparation: the model's predictions would be wrong but would look normal.
"""

import json
from datetime import date
from pathlib import Path

import torch

from app.fnn.features import feature_metadata
from app.fnn.model import RoleClassifier

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
WEIGHTS_FILE = "fnn.pt"
LABELS_FILE = "label_map.json"


class ModelMismatchError(RuntimeError):
    """The saved model was trained on features made differently from the current ones."""


def save_model(result, test_metrics: dict, data_info: dict, models_dir: Path = MODELS_DIR) -> Path:
    """Write fnn.pt and label_map.json for a train.TrainResult. Returns the directory."""
    models_dir.mkdir(parents=True, exist_ok=True)
    model = result.model
    torch.save(model.state_dict(), models_dir / WEIGHTS_FILE)
    info = {
        "labels": result.labels,
        "model": {"class": type(model).__name__, "input_dim": model.input_dim, "n_classes": model.n_classes,
                  "dropout": result.config.dropout},
        "features": feature_metadata(),
        "training": result.summary(),
        "data": data_info,
        "test_metrics": test_metrics,
        "created": date.today().isoformat(),
        "torch_version": torch.__version__,
    }
    (models_dir / LABELS_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return models_dir


def load_model(models_dir: Path = MODELS_DIR) -> tuple[RoleClassifier, list[str], dict]:
    """(model in eval mode, class index -> role name, saved metadata).

    Raises FileNotFoundError if the files are missing, and ModelMismatchError
    if the model was trained on differently made features (retrain it).
    """
    info = json.loads((models_dir / LABELS_FILE).read_text(encoding="utf-8"))
    current = feature_metadata()
    if info["features"] != current:
        differences = {k: (info["features"].get(k), current.get(k)) for k in current if info["features"].get(k) != current.get(k)}
        raise ModelMismatchError(
            f"The saved FNN was trained on different features (saved vs current: {differences}). "
            "Retrain it with backend/notebooks/fnn_training.ipynb or `python -m app.fnn.train`."
        )
    shape = info["model"]
    model = RoleClassifier(input_dim=shape["input_dim"], n_classes=shape["n_classes"], dropout=shape["dropout"])
    model.load_state_dict(torch.load(models_dir / WEIGHTS_FILE, weights_only=True))
    model.eval()
    if len(info["labels"]) != model.n_classes:
        raise ModelMismatchError(f"label_map.json has {len(info['labels'])} labels but the model has {model.n_classes} outputs")
    return model, info["labels"], info
