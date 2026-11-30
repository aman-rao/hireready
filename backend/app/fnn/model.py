"""The role classifier network (spec 7.3, owner: A).

A feedforward network (multilayer perceptron) over a resume embedding:

    Linear(384 -> 256) -> ReLU -> Dropout(0.3) -> Linear(256 -> 128) -> ReLU -> Linear(128 -> n_classes)

It returns logits (unnormalised scores). There is no softmax layer:
nn.CrossEntropyLoss applies log-softmax itself during training, and
prediction applies softmax to get probabilities. This follows the PyTorch
tutorial "Build the Neural Network".

Inputs are standardised first: (x - mean) / scale, using statistics from the
training set. Unit-length 384-d embeddings have tiny per-feature values
(spread around 0.04), which slows MLP training. mean and scale are buffers,
not trained parameters, so they are saved and loaded with the weights.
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
        """Set mean and scale from training inputs. Features with no spread are left unscaled."""
        std = X.std(axis=0)
        self.mean.copy_(torch.from_numpy(X.mean(axis=0).astype(np.float32)))
        self.scale.copy_(torch.from_numpy(np.where(std < 1e-6, 1.0, std).astype(np.float32)))

    def forward(self, x: Tensor) -> Tensor:
        """x: (batch, input_dim) embeddings -> (batch, n_classes) logits."""
        return self.layers((x - self.mean) / self.scale)
