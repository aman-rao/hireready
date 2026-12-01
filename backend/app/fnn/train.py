"""Training the role classifier (spec 7.3, owner: A).

Follows the PyTorch tutorials "Datasets & DataLoaders" and "Optimizing Model
Parameters": a DataLoader over the cached embeddings, CrossEntropyLoss, the
Adam optimiser, and the tutorial's train and evaluation loops.

PyTorch has no built-in early stopping, so train() uses the standard pattern:
check the validation loss after every epoch, keep a copy of the best weights,
stop after `patience` epochs without improvement, and restore the best weights.

The encoder is frozen: only the MLP is trained, on embeddings computed once by
app/fnn/data.py.
"""

import copy
import random
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.fnn.model import RoleClassifier


@dataclass
class TrainConfig:
    """Defaults were chosen on the validation set (macro-F1, mean of 3 seeds); see the training notebook."""

    learning_rate: float = 3e-4
    weight_decay: float = 1e-3  # L2 penalty through Adam
    label_smoothing: float = 0.1  # softens targets so the model doesn't become overconfident early
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 10  # epochs without validation-loss improvement before stopping
    dropout: float = 0.3  # spec 7.3
    standardize: bool = True  # standardise inputs with training-set mean and spread (see model.py)
    class_weights: bool = False  # inverse-frequency loss weights; didn't help on validation
    seed: int = 42


@dataclass
class EpochStats:
    epoch: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    val_macro_f1: float


@dataclass
class TrainResult:
    model: RoleClassifier  # with the best weights restored
    labels: list[str]  # class index -> role name
    config: TrainConfig
    best_epoch: int
    history: list[EpochStats] = field(default_factory=list)

    @property
    def best(self) -> EpochStats:
        return self.history[self.best_epoch - 1]

    def summary(self) -> dict:
        return {"config": asdict(self.config), "best_epoch": self.best_epoch, "epochs_run": len(self.history),
                "best": asdict(self.best)}


# --- Helpers ----------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_labels(y: np.ndarray, labels: list[str]) -> torch.Tensor:
    """Role names -> class indices, using the order of `labels`."""
    index = {label: i for i, label in enumerate(labels)}
    return torch.tensor([index[v] for v in y], dtype=torch.long)


def inverse_frequency_weights(targets: torch.Tensor, n_classes: int) -> torch.Tensor:
    """weight_c = N / (n_classes * count_c): rare classes count more, and the mean weight is 1."""
    counts = torch.bincount(targets, minlength=n_classes).float()
    return len(targets) / (n_classes * counts.clamp(min=1))


def _loader(X: np.ndarray, targets: torch.Tensor, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)), targets)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def train_loop(loader: DataLoader, model: nn.Module, loss_fn: nn.Module, optimizer: torch.optim.Optimizer) -> float:
    """One epoch of training; returns the mean loss over the epoch."""
    model.train()
    total, n = 0.0, 0
    for X, y in loader:
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def evaluate(loader: DataLoader, model: nn.Module, loss_fn: nn.Module) -> tuple[float, np.ndarray, np.ndarray]:
    """Mean loss, true classes and predicted classes over a data loader (no gradient tracking)."""
    model.eval()
    total, n, true, pred = 0.0, 0, [], []
    with torch.no_grad():
        for X, y in loader:
            logits = model(X)
            total += loss_fn(logits, y).item() * len(y)
            n += len(y)
            true.append(y.numpy())
            pred.append(logits.argmax(dim=1).numpy())
    return total / n, np.concatenate(true), np.concatenate(pred)


# --- Training ---------------------------------------------------------------


def train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    labels: list[str],
    config: TrainConfig | None = None,
    log=None,
) -> TrainResult:
    """Train a RoleClassifier with Adam and early stopping on validation loss.

    labels fixes the class order (index -> role name). log, if given, is called
    with each epoch's EpochStats.
    """
    config = config or TrainConfig()
    set_seed(config.seed)
    t_train, t_val = encode_labels(y_train, labels), encode_labels(y_val, labels)
    train_loader = _loader(X_train, t_train, config.batch_size, shuffle=True, seed=config.seed)
    val_loader = _loader(X_val, t_val, config.batch_size, shuffle=False, seed=config.seed)

    model = RoleClassifier(input_dim=X_train.shape[1], n_classes=len(labels), dropout=config.dropout)
    if config.standardize:
        model.fit_standardization(X_train)  # training split only, so validation and test stay unseen
    weights = inverse_frequency_weights(t_train, len(labels)) if config.class_weights else None
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=config.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    history: list[EpochStats] = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, config.max_epochs + 1):
        train_loss = train_loop(train_loader, model, loss_fn, optimizer)
        val_loss, true, pred = evaluate(val_loader, model, loss_fn)
        stats = EpochStats(
            epoch, train_loss, val_loss,
            accuracy_score(true, pred), f1_score(true, pred, average="macro", zero_division=0),
        )
        history.append(stats)
        if log:
            log(stats)

        if not np.isfinite(val_loss):
            raise RuntimeError(f"training diverged at epoch {epoch} (validation loss is {val_loss}); try a lower learning rate")
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model=model, labels=list(labels), config=config, best_epoch=best_epoch, history=history)


def predict_classes(model: RoleClassifier, X: np.ndarray) -> np.ndarray:
    """Most likely class index for each row of X."""
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))).argmax(dim=1).numpy()


def train_baseline(X_train: np.ndarray, y_train: np.ndarray, C: float = 1.0, seed: int = 42) -> Pipeline:
    """The linear baseline the MLP has to beat: logistic regression on the same embeddings.

    Inputs are standardised like the MLP's, so the comparison is fair. C is the
    inverse regularisation strength; choose it on the validation set.
    """
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=seed))
    return model.fit(X_train, y_train)


def main() -> None:
    """Train with the default settings, evaluate once on the test set, and save the model files."""
    from app.fnn import evaluate
    from app.fnn.artifacts import MODELS_DIR, save_model
    from app.fnn.data import load_prepared

    def report(done: int, total: int) -> None:
        print(f"\r  embedded {done}/{total} resumes", end="" if done < total else "\n", flush=True)

    data = load_prepared(progress=report)
    result = train(data.X_train, data.y_train, data.X_val, data.y_val, data.labels)
    probs = evaluate.mlp_probabilities(result.model, data.X_test)
    test_metrics = evaluate.summary(data.y_test, np.array(result.labels)[probs.argmax(axis=1)], probs, result.labels)
    save_model(result, test_metrics, data.describe())
    print(f"best epoch {result.best_epoch} of {len(result.history)}; validation macro-F1 {result.best.val_macro_f1:.3f}")
    print("test:", {k: round(v, 3) if isinstance(v, float) else v for k, v in test_metrics.items()})
    print(f"saved {MODELS_DIR / 'fnn.pt'} and {MODELS_DIR / 'label_map.json'}")


if __name__ == "__main__":
    main()
