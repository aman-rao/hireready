"""Training the resume VAE (owner: A).

Trains on the role classifier's training embeddings (app.fnn.data.load_prepared),
without labels, and uses the same loop pattern as app/fnn/train.py: a
DataLoader, Adam, and early stopping on validation loss with the best weights
restored.

The novelty threshold is the THRESHOLD_PERCENTILE-th percentile of validation
scores, so about 5% of normal resumes are flagged. It's saved with the model.

Run from backend/:  python -m app.vae.train
"""

import copy
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from app.fnn.train import set_seed
from app.vae.model import ResumeVAE, vae_loss

THRESHOLD_PERCENTILE = 95.0


@dataclass
class VAEConfig:
    hidden_dim: int = 128
    latent_dim: int = 16
    beta: float = 1.0  # weight on the KL term; 1 is the standard ELBO
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    max_epochs: int = 300
    patience: int = 15  # epochs without validation-loss improvement before stopping
    seed: int = 42


@dataclass
class VAEEpochStats:
    epoch: int
    train_loss: float
    train_recon: float
    train_kl: float
    val_loss: float
    val_recon: float
    val_kl: float


@dataclass
class VAETrainResult:
    model: ResumeVAE  # with the best weights restored, in eval mode
    config: VAEConfig
    best_epoch: int
    history: list[VAEEpochStats] = field(default_factory=list)

    @property
    def best(self) -> VAEEpochStats:
        return self.history[self.best_epoch - 1]

    def summary(self) -> dict:
        return {"config": asdict(self.config), "best_epoch": self.best_epoch, "epochs_run": len(self.history),
                "best": asdict(self.best)}


def _loader(X: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=torch.Generator().manual_seed(seed))


def _run_epoch(loader: DataLoader, model: ResumeVAE, beta: float, optimizer=None) -> tuple[float, float, float]:
    """Mean (total, reconstruction, KL) loss over one pass; trains when an optimizer is given."""
    model.train(optimizer is not None)
    sums, n = np.zeros(3), 0
    with torch.set_grad_enabled(optimizer is not None):
        for (X,) in loader:
            total, rec, kl = vae_loss(model, X, beta)
            if optimizer is not None:
                total.backward()
                optimizer.step()
                optimizer.zero_grad()
            sums += np.array([total.item(), rec.item(), kl.item()]) * len(X)
            n += len(X)
    return tuple(float(v) for v in sums / n)


def train_vae(X_train: np.ndarray, X_val: np.ndarray, config: VAEConfig | None = None, log=None) -> VAETrainResult:
    """Train a ResumeVAE with Adam and early stopping on validation loss.

    log, if given, is called with each epoch's VAEEpochStats.
    """
    config = config or VAEConfig()
    set_seed(config.seed)
    train_loader = _loader(X_train, config.batch_size, shuffle=True, seed=config.seed)
    val_loader = _loader(X_val, config.batch_size, shuffle=False, seed=config.seed)

    model = ResumeVAE(input_dim=X_train.shape[1], hidden_dim=config.hidden_dim, latent_dim=config.latent_dim)
    model.fit_standardization(X_train)  # training split only
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    history: list[VAEEpochStats] = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, config.max_epochs + 1):
        train_stats = _run_epoch(train_loader, model, config.beta, optimizer)
        val_stats = _run_epoch(val_loader, model, config.beta)  # eval mode: z = mu, so it's deterministic
        stats = VAEEpochStats(epoch, *train_stats, *val_stats)
        history.append(stats)
        if log:
            log(stats)

        if not np.isfinite(stats.val_loss):
            raise RuntimeError(f"VAE training diverged at epoch {epoch}; try a lower learning rate")
        if stats.val_loss < best_loss:
            best_loss, best_epoch, best_state = stats.val_loss, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    return VAETrainResult(model=model, config=config, best_epoch=best_epoch, history=history)


def novelty_scores(model: ResumeVAE, X: np.ndarray) -> np.ndarray:
    """ResumeVAE.score for each row of X (deterministic)."""
    model.eval()
    with torch.no_grad():
        return model.score(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))).numpy()


def fit_threshold(model: ResumeVAE, X_val: np.ndarray, percentile: float = THRESHOLD_PERCENTILE) -> float:
    """Score above which a resume is flagged: the given percentile of validation scores."""
    return float(np.percentile(novelty_scores(model, X_val), percentile))


def main() -> None:
    """Train with the default settings, set the threshold on validation, check on test, and save."""
    from app.fnn.data import load_prepared
    from app.vae.artifacts import META_FILE, MODELS_DIR, WEIGHTS_FILE, save_vae

    def report(done: int, total: int) -> None:
        print(f"\r  embedded {done}/{total} resumes", end="" if done < total else "\n", flush=True)

    def log(s: VAEEpochStats) -> None:
        if s.epoch % 10 == 0 or s.epoch == 1:
            print(f"  epoch {s.epoch:3d}  train {s.train_loss:.1f}  val {s.val_loss:.1f} "
                  f"(recon {s.val_recon:.1f}, KL {s.val_kl:.1f})")

    data = load_prepared(progress=report)
    result = train_vae(data.X_train, data.X_val, log=log)
    threshold = fit_threshold(result.model, data.X_val)
    test_scores = novelty_scores(result.model, data.X_test)
    metrics = {
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "val_flag_rate": float((novelty_scores(result.model, data.X_val) > threshold).mean()),
        "test_flag_rate": float((test_scores > threshold).mean()),
        "test_mean_score": float(test_scores.mean()),
    }
    save_vae(result.model, threshold, result.summary(), metrics, data.describe())
    print(f"best epoch {result.best_epoch} of {len(result.history)}; validation loss {result.best.val_loss:.2f}")
    print(f"threshold {threshold:.4f} (validation {THRESHOLD_PERCENTILE:g}th percentile); "
          f"test resumes flagged: {metrics['test_flag_rate']:.1%}")
    print(f"saved {MODELS_DIR / WEIGHTS_FILE} and {MODELS_DIR / META_FILE}")


if __name__ == "__main__":
    main()
