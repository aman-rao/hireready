"""The resume variational autoencoder (owner: A).

A VAE (Kingma & Welling, 2014) over the same 384-d resume embeddings the role
classifier uses:

    Encoder: Linear(384 -> 128) -> ReLU -> {Linear(128 -> 16) = mu, Linear(128 -> 16) = logvar}
    Sample:  z = mu + exp(0.5 * logvar) * eps,  eps ~ N(0, I)   (reparameterisation trick)
    Decoder: Linear(16 -> 128) -> ReLU -> Linear(128 -> 384)

It learns what training resumes look like in embedding space. A resume it
reconstructs badly is unlike the training data, so the role prediction for it
deserves less trust (see app/vae/predict.py).

Inputs are standardised with training-set mean and scale, stored as buffers,
exactly as in app/fnn/model.py. Reconstruction is compared in that
standardised space, so every embedding dimension counts equally.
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
        """Set mean and scale from training inputs. Features with no spread are left unscaled."""
        std = X.std(axis=0)
        self.mean.copy_(torch.from_numpy(X.mean(axis=0).astype(np.float32)))
        self.scale.copy_(torch.from_numpy(np.where(std < 1e-6, 1.0, std).astype(np.float32)))

    def standardize(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.scale

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Raw embeddings (batch, input_dim) -> (mu, logvar), each (batch, latent_dim)."""
        h = self.encoder(self.standardize(x))
        return self.to_mu(h), self.to_logvar(h)

    def decode(self, z: Tensor) -> Tensor:
        """Latent codes (batch, latent_dim) -> reconstructions in standardised space (batch, input_dim)."""
        return self.decoder(z)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(reconstruction in standardised space, mu, logvar). Samples z, so it is random in training mode."""
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return self.decode(z), mu, logvar

    def score(self, x: Tensor) -> Tensor:
        """Novelty score per row: mean squared error of decode(mu) against the standardised input.

        Uses the latent mean, not a sample, so the same resume always gets the
        same score. Higher means less like the training resumes.
        """
        mu, _ = self.encode(x)
        return ((self.decode(mu) - self.standardize(x)) ** 2).mean(dim=1)


def vae_loss(model: ResumeVAE, x: Tensor, beta: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
    """(total, reconstruction, KL) loss, each averaged over the batch.

    Reconstruction: squared error summed over the input dimensions (a Gaussian
    likelihood with fixed variance). KL: KL(q(z|x) || N(0, I)) in closed form,
    summed over the latent dimensions. Total = reconstruction + beta * KL, the
    negative ELBO up to a constant when beta = 1.
    """
    recon, mu, logvar = model(x)
    rec = ((recon - model.standardize(x)) ** 2).sum(dim=1).mean()
    kl = (-0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(dim=1)).mean()
    return rec + beta * kl, rec, kl
