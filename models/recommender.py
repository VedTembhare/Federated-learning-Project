
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.text_encoder  import TextEncoder
from models.image_encoder import ImageEncoder
from models.autoencoder   import Autoencoder
from models.fusion        import AttentionFusion, ConcatFusion
from configs.config       import (LATENT_DIM, USER_EMB_DIM, ITEM_EMB_DIM,
                                   GENRE_EMB_DIM, DROPOUT_RATE, NUM_GENRES)


class RecommenderModel(nn.Module):
    def __init__(self, num_users: int, num_items: int,
                 num_genres: int = NUM_GENRES,
                 fusion_type: str = "attention"):
        super().__init__()

        self.text_encoder  = TextEncoder()
        self.image_encoder = ImageEncoder()

        self.text_ae = Autoencoder(input_dim=256, latent_dim=LATENT_DIM // 2)
        self.img_ae = Autoencoder(input_dim=512, latent_dim=LATENT_DIM // 2)

        dim = LATENT_DIM // 2
        if fusion_type == "attention":
            self.fusion   = AttentionFusion(dim=dim)
            fused_dim     = dim
        else:
            self.fusion   = ConcatFusion(dim=dim)
            fused_dim     = dim * 2

        self.user_emb  = nn.Embedding(num_users,  USER_EMB_DIM)
        self.item_emb  = nn.Embedding(num_items,  ITEM_EMB_DIM)
        self.genre_emb = nn.Embedding(num_genres, GENRE_EMB_DIM)

        mlp_in = fused_dim + USER_EMB_DIM + ITEM_EMB_DIM + GENRE_EMB_DIM

        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, 512), nn.BatchNorm1d(512),
            nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(512, 256),  nn.BatchNorm1d(256),
            nn.ReLU(), nn.Dropout(DROPOUT_RATE),
            nn.Linear(256, 128),  nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.res = nn.Linear(mlp_in, 256)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, token_ids, attn_mask, images,
                user_ids, item_ids, genre_ids=None, bert_embed=None):
        """
        bert_embed: (B, 768) optional pre-computed BERT vector
                    If provided, TextEncoder skips BERT forward pass
        """
        # Text encoding — fast path if bert_embed provided
        text_feat = self.text_encoder(token_ids, attn_mask, bert_embed)
        img_feat  = self.image_encoder(images)

        text_z, text_recon = self.text_ae(text_feat)
        img_z,  img_recon  = self.img_ae(img_feat)

        fused = self.fusion(text_z, img_z)

        u = self.user_emb(user_ids)
        i = self.item_emb(item_ids)
        if genre_ids is None:
            genre_ids = torch.zeros(user_ids.size(0),
                                    dtype=torch.long, device=user_ids.device)
        g = self.genre_emb(genre_ids)

        x   = torch.cat([fused, u, i, g], dim=-1)
        res = self.res(x)

        h = self.mlp[0](x); h = self.mlp[1](h); h = self.mlp[2](h)
        h = self.mlp[3](h)
        h = self.mlp[4](h); h = self.mlp[5](h); h = self.mlp[6](h)
        h = h + res
        h = self.mlp[7](h)
        h = self.mlp[8](h); h = self.mlp[9](h)
        score = self.mlp[10](h).squeeze(-1)

        return score, text_recon, text_feat, img_recon, img_feat