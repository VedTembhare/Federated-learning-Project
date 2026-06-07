
import torch.nn as nn


class Autoencoder(nn.Module):
    """
    Two-layer encoder → two-layer decoder.

    Encoder: input_dim → mid → latent_dim  (with LayerNorm + Dropout)
    Decoder: latent_dim → mid → input_dim  (reconstruction path)

    Returns (latent_vector, reconstructed_input) in forward().
    Use encode() for inference when reconstruction is not needed.
    """

    def __init__(self, input_dim: int, latent_dim: int = 128):
        super().__init__()
        mid = max((input_dim + latent_dim) // 2, latent_dim + 1)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, mid),
            nn.LayerNorm(mid),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(mid, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, mid),
            nn.ReLU(),
            nn.Linear(mid, input_dim),
        )

    def forward(self, x):
        z    = self.encoder(x)
        recon = self.decoder(z)
        return z, recon

    def encode(self, x):
        """Encode only — no reconstruction."""
        return self.encoder(x)
