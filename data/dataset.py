
import os, warnings
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import BertTokenizer
from configs.config import TRAIN_RATIO, VAL_RATIO, IMG_SIZE

_IMG_MEAN  = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMG_STD   = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
EMBED_PATH = "data/text_embeddings.npy"
GENRE_MAP  = {"Action":0,"Adventure":1,"Animation":2,"Comedy":3,
              "Crime":4,"Drama":5,"Horror":6,"Romance":7,
              "Sci-Fi":8,"Thriller":9}
_DF_CACHE: dict = {}


def _load_poster(path, img_size):
    if path and os.path.isfile(path):
        try:
            img    = Image.open(path).convert("RGB")
            img    = img.resize((img_size, img_size), Image.BILINEAR)
            arr    = np.array(img, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1)
            return (tensor - _IMG_MEAN) / _IMG_STD
        except Exception:
            warnings.warn(f"Cannot read poster: {path}")
    return torch.zeros(3, img_size, img_size, dtype=torch.float32)


def _get_shuffled(csv_path):
    if csv_path not in _DF_CACHE:
        df = pd.read_csv(csv_path)
        if "rating"       in df.columns: df["label"] = (df["rating"] >= 4).astype(float)
        else:                             df["label"] = 0.0
        if "genre"        not in df.columns: df["genre"]       = "Drama"
        if "text"         not in df.columns: df["text"]        = "no plot available"
        if "poster_path"  not in df.columns: df["poster_path"] = ""
        _DF_CACHE[csv_path] = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return _DF_CACHE[csv_path]


class RecommendationDataset(Dataset):
    """
    Loads mmimdb_dataset.csv.
    Uses pre-computed BERT embeddings if available (100x faster).
    Falls back to live BERT tokenisation if not.
    split: train | val | test | all
    """
    def __init__(self, csv_path, seq_len=64, img_size=IMG_SIZE, split="train"):
        df_full = _get_shuffled(csv_path)
        n       = len(df_full)
        n_train = int(n * TRAIN_RATIO)
        n_val   = int(n * (TRAIN_RATIO + VAL_RATIO))

        if   split == "train": self.df = df_full.iloc[:n_train].reset_index(drop=True);  self._idx = list(range(0, n_train))
        elif split == "val":   self.df = df_full.iloc[n_train:n_val].reset_index(drop=True); self._idx = list(range(n_train, n_val))
        elif split == "test":  self.df = df_full.iloc[n_val:].reset_index(drop=True);    self._idx = list(range(n_val, n))
        else:                  self.df = df_full.copy();                                   self._idx = list(range(n))

        self.seq_len      = seq_len
        self.img_size     = img_size
        self.poster_paths = self.df["poster_path"].fillna("").tolist()
        self.use_precomputed = os.path.exists(EMBED_PATH)

        if self.use_precomputed:
            if split == "train":
                print(f"[Dataset] Loading pre-computed embeddings → fast mode ✓")
            all_emb = np.load(EMBED_PATH)
            self.embeddings = torch.from_numpy(
                all_emb[self._idx].astype(np.float32))
            self.token_ids = None
            self.attn_mask = None
        else:
            if split == "train":
                print(f"[Dataset] Pre-tokenising {len(self.df):,} texts "
                      f"(run precompute_embeddings.py for 100x speedup)...")
            tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
            enc = tokenizer(
                self.df["text"].fillna("").astype(str).tolist(),
                max_length=seq_len, padding="max_length",
                truncation=True, return_tensors="pt")
            self.token_ids   = enc["input_ids"]
            self.attn_mask   = enc["attention_mask"]
            self.embeddings  = None

        mode = "fast-embed" if self.use_precomputed else "live-BERT"
        print(f"[Dataset:{split:5s}] {len(self.df):,} samples | "
              f"pos={self.df['label'].mean():.2%} | "
              f"users={self.df['user_id'].nunique():,} | "
              f"items={self.df['item_id'].nunique():,} | {mode}")

    def __len__(self): return len(self.df)


    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        image    = _load_poster(self.poster_paths[idx], self.img_size)
        genre_id = int(GENRE_MAP.get(str(row.get("genre","Drama")), 5))
        base = {
            "image":    image,
            "user_id":  torch.tensor(int(row["user_id"]),  dtype=torch.long),
            "item_id":  torch.tensor(int(row["item_id"]),  dtype=torch.long),
            "genre_id": torch.tensor(genre_id,             dtype=torch.long),
            "label":    torch.tensor(float(row["label"]),  dtype=torch.float),
        }
        if self.use_precomputed:
            base["bert_embed"] = self.embeddings[idx]
            base["token_ids"]  = torch.zeros(self.seq_len, dtype=torch.long)
            base["attn_mask"]  = torch.zeros(self.seq_len, dtype=torch.long)
        else:
            base["token_ids"]  = self.token_ids[idx]
            base["attn_mask"]  = self.attn_mask[idx]
            base["bert_embed"] = torch.zeros(768, dtype=torch.float)
        return base