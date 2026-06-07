
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConcatFusion(nn.Module):
    """
    Concatenates text and image latent vectors, then projects back.
    Output: (B, dim*2)
    """

    def __init__(self, dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(self, text: torch.Tensor, img: torch.Tensor):
        return self.proj(torch.cat([text, img], dim=-1))


class AttentionFusion(nn.Module):
    """
    Soft-attention fusion — learns which modality matters more.
    Output: (B, dim)
    """

    def __init__(self, dim: int = 128):
        super().__init__()
        self.score_text  = nn.Linear(dim, 1)   # importance score for text
        self.score_image = nn.Linear(dim, 1)   # importance score for image
        self.gate        = nn.Linear(dim * 2, dim)  # gating mechanism
        self.norm        = nn.LayerNorm(dim)

    def forward(self, text: torch.Tensor, img: torch.Tensor):
        # Compute attention weights over the two modalities
        scores = torch.cat([self.score_text(text),
                             self.score_image(img)], dim=-1)   # (B, 2)
        w      = F.softmax(scores, dim=-1)                     # (B, 2)

        # Weighted sum
        fused = w[:, 0:1] * text + w[:, 1:2] * img            # (B, dim)

        # Gated projection — controls information flow per dimension
        gate  = torch.sigmoid(
            self.gate(torch.cat([text, img], dim=-1)))         # (B, dim)

        return self.norm(gate * fused)                         # (B, dim)
