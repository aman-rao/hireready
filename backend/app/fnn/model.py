"""Role classifier MLP: 384 -> 256 -> ReLU -> Dropout -> 128 -> ReLU -> n_classes logits (owner: A).

Inputs are standardised with training-set mean/scale buffers (raw embedding values are tiny, which slows training).
"""

import numpy as np
import torch
from torch import Tensor, nn


class RoleClassifier(nn.Module):
    def __init__(self, input_dim: int = 384, n_classes: int = 43, dropout: float = 0.3):
        super().__init__()
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("scale", torch.ones(input_dim))
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def fit_standardization(self, X: np.ndarray) -> None:
        """Set mean/scale from training inputs; constant features are left unscaled."""
        std = X.std(axis=0)
        self.mean.copy_(torch.from_numpy(X.mean(axis=0).astype(np.float32)))
        self.scale.copy_(torch.from_numpy(np.where(std < 1e-6, 1.0, std).astype(np.float32)))

    def forward(self, x: Tensor) -> Tensor:
        """(batch, input_dim) -> (batch, n_classes) logits; no softmax (CrossEntropyLoss applies it)."""
        return self.layers((x - self.mean) / self.scale)
