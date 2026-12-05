"""Evaluating the role classifier (spec 7.3, owner: A).

Standard scikit-learn metrics, plus two checks for the dashboard:
- top-k accuracy: the dashboard shows the top 3 roles, not just one
- calibration: the dashboard shows a confidence, so it should be honest
  (expected calibration error, ECE)
"""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from app.fnn.model import RoleClassifier


def mlp_probabilities(model: RoleClassifier, X: np.ndarray) -> np.ndarray:
    """Softmax probabilities, shape (n, n_classes), columns in the model's label order."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))
        return torch.softmax(logits, dim=1).numpy()


def top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, labels: list[str], k: int) -> float:
    """Share of rows whose true label is among the k most probable."""
    top = np.argsort(-probs, axis=1)[:, :k]
    index = {label: i for i, label in enumerate(labels)}
    true = np.array([index[v] for v in y_true])
    return float((top == true[:, None]).any(axis=1).mean())


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, labels: list[str], bins: int = 10) -> float:
    """Gap between confidence and accuracy, averaged over confidence bins (0 = perfectly calibrated)."""
    confidence = probs.max(axis=1)
    correct = np.array(labels)[probs.argmax(axis=1)] == y_true
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def summary(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None = None, labels: list[str] | None = None) -> dict:
    """Accuracy and macro-F1, plus top-3 accuracy, calibration and mean confidence when probabilities are given."""
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "n": int(len(y_true)),
    }
    if probs is not None:
        out["top3_accuracy"] = top_k_accuracy(y_true, probs, labels, 3)
        out["ece"] = expected_calibration_error(y_true, probs, labels)
        out["mean_confidence"] = float(probs.max(axis=1).mean())
    return out
