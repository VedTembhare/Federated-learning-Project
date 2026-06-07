
import os
import torch
import torch.nn as nn
from transformers import BertModel

EMBED_PATH = "data/text_embeddings.npy"

try:
    from configs.config import BERT_UNFREEZE_LAYERS
except ImportError:
    BERT_UNFREEZE_LAYERS = 0


class TextEncoder(nn.Module):
    def __init__(self, freeze_bert=True):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")

        # Freeze all BERT params first
        for p in self.bert.parameters():
            p.requires_grad = False

        # Unfreeze last N layers if configured
        if BERT_UNFREEZE_LAYERS > 0:
            total = len(self.bert.encoder.layer)
            for layer in self.bert.encoder.layer[total - BERT_UNFREEZE_LAYERS:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.bert.pooler.parameters():
                p.requires_grad = True

        # Trainable projection head — always active
        self.proj = nn.Sequential(
            nn.Linear(768, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        use_fast = os.path.exists(EMBED_PATH)
        if use_fast:
            print(f"  [TextEncoder] Pre-computed embeddings found → fast mode")

    def forward(self, token_ids, attn_mask, bert_embed=None):
        """
        bert_embed : (B, 768) pre-computed vector — if provided, skip BERT
        Returns    : (B, 256)
        """
        # Fast path — use pre-computed embedding
        if (bert_embed is not None
                and bert_embed.shape[-1] == 768
                and bert_embed.abs().sum() > 0):
            return self.proj(bert_embed)

        # Slow path — run BERT
        out = self.bert(input_ids=token_ids, attention_mask=attn_mask)
        cls = out.last_hidden_state[:, 0, :]   # (B, 768)
        return self.proj(cls)                  # (B, 256)