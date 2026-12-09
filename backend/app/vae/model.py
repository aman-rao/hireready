"""Resume VAE over 384-d embeddings: 384 -> 128 -> (mu, logvar) in 16-d -> 128 -> 384 (owner: A).

High reconstruction error = unlike the training resumes. Errors are measured in standardised space.
"""

import numpy as np
import torch
from torch import Tensor, nn


class ResumeVAE(nn.Module):
    def __init__(self, input_dim: int = 384, hidden_dim: int = 128, latent_dim: int = 16):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("scale", torch.ones(input_dim))
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim))

    def fit_standardization(self, X: np.ndarray) -> None:
        """Set mean/scale from training inputs; constant features are left unscaled."""
        std = X.std(axis=0)
        self.mean.copy_(torch.from_numpy(X.mean(axis=0).astype(np.float32)))
        self.scale.copy_(torch.from_numpy(np.where(std < 1e-6, 1.0, std).astype(np.float32)))

    def standardize(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.scale

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Raw (batch, input_dim) -> (mu, logvar), each (batch, latent_dim)."""
        h = self.encoder(self.standardize(x))
        return self.to_mu(h), self.to_logvar(h)

    def decode(self, z: Tensor) -> Tensor:
        """Latent codes -> reconstructions in standardised space."""
        return self.decoder(z)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(reconstruction, mu, logvar); reparameterised sample of z in training mode, z = mu in eval."""
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return self.decode(z), mu, logvar

    def score(self, x: Tensor) -> Tensor:
        """Per-row novelty: MSE of decode(mu) vs standardised input (deterministic; higher = more unusual)."""
        mu, _ = self.encode(x)
        return ((self.decode(mu) - self.standardize(x)) ** 2).mean(dim=1)


def vae_loss(model: ResumeVAE, x: Tensor, beta: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
    """(total, recon, KL), batch-averaged: summed squared error + beta * closed-form KL to N(0, I) (negative ELBO)."""
    recon, mu, logvar = model(x)
    rec = ((recon - model.standardize(x)) ** 2).sum(dim=1).mean()
    kl = (-0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(dim=1)).mean()
    return rec + beta * kl, rec, kl
