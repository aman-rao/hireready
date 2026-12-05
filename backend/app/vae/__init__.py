"""Resume VAE: flags resumes unlike the role classifier's training data (owner: A)."""

from app.vae.predict import load_vae, resume_is_unusual, unusual_vectors

__all__ = ["load_vae", "resume_is_unusual", "unusual_vectors"]
