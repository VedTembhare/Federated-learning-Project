
import torch.nn as nn


def _conv_block(in_ch: int, out_ch: int, stride: int = 2) -> nn.Sequential:
    """Conv2d → GroupNorm → ReLU building block."""
    num_groups = min(32, out_ch)   # safe for small channel counts
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3,
                  stride=stride, padding=1, bias=False),
        nn.GroupNorm(num_groups, out_ch),
        nn.ReLU(inplace=True),
    )


class ImageEncoder(nn.Module):
    """
    Lightweight 3-block CNN for 64×64 simulated item images.

    Architecture:
      Input  (B, 3, 64, 64)
        ↓ conv_block(3  → 64,  stride=2)   64 → 32
        ↓ conv_block(64 → 128, stride=2)   32 → 16
        ↓ conv_block(128→ 256, stride=2)   16 →  8
        ↓ AdaptiveAvgPool2d(1)              8 →  1   →  (B, 256, 1, 1)
        ↓ flatten                                       (B, 256)
        ↓ Linear(256 → 512) → LayerNorm → ReLU → Dropout
      Output (B, 512)

    freeze_resnet parameter kept for API compatibility — has no effect.
    """

    def __init__(self, freeze_resnet: bool = True):
        super().__init__()

        self.backbone = nn.Sequential(
            _conv_block(3,    64,  stride=2),   # 64 → 32
            _conv_block(64,  128,  stride=2),   # 32 → 16
            _conv_block(128, 256,  stride=2),   # 16 →  8
            nn.AdaptiveAvgPool2d(1),             #  8 →  1
        )

        # LayerNorm instead of BatchNorm1d — safe at batch size 1
        self.proj = nn.Sequential(
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(self, images):
        x = self.backbone(images)      # (B, 256, 1, 1)
        x = x.view(x.size(0), -1)     # (B, 256)
        return self.proj(x)            # (B, 512)
