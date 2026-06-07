
import os
import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
from tqdm import tqdm

DATA_PATH  = "data/mmimdb_dataset.csv"
OUT_EMBED  = "data/text_embeddings.npy"
SEQ_LEN    = 64
BATCH_SIZE = 128
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    print("\n" + "="*60)
    print("  Pre-computing BERT embeddings (runs BERT once only)")
    print("="*60)

    df    = pd.read_csv(DATA_PATH)
    texts = df["text"].fillna("").astype(str).tolist()
    print(f"  Texts    : {len(texts):,}")
    print(f"  Device   : {DEVICE}")
    print(f"  Output   : {OUT_EMBED}")

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model     = BertModel.from_pretrained("bert-base-uncased").to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    embeddings = []
    n_batches  = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"\n  Running BERT on {n_batches:,} batches...")
    print("  (This is the only time BERT runs — training will be fast after)\n")

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), BATCH_SIZE), total=n_batches):
            batch = texts[i: i + BATCH_SIZE]
            enc   = tokenizer(batch, max_length=SEQ_LEN, padding="max_length",
                              truncation=True, return_tensors="pt")
            out   = model(input_ids=enc["input_ids"].to(DEVICE),
                          attention_mask=enc["attention_mask"].to(DEVICE))
            cls   = out.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(cls)

    result = np.vstack(embeddings).astype(np.float32)
    os.makedirs("data", exist_ok=True)
    np.save(OUT_EMBED, result)

    print(f"\n  ✓ Saved: {OUT_EMBED}")
    print(f"    Shape : {result.shape}")
    print(f"    Size  : {result.nbytes/1e9:.2f} GB")
    print(f"\n  Now run: python main.py")
    print(f"  Each epoch will take 3-5 minutes instead of 90 minutes\n")


if __name__ == "__main__":
    main()
