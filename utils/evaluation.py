
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, roc_auc_score)
from configs.config import DEVICE, BATCH_SIZE, TOP_K


def get_all_scores(model, dataset):
    model.eval()
    loader = DataLoader(dataset, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=0)
    S, L, U, I = [], [], [], []
    with torch.no_grad():
        for b in loader:
            gid = b.get("genre_id",
                        torch.zeros(b["user_id"].size(0), dtype=torch.long)).to(DEVICE)
            logits, *_ = model(
                b["token_ids"].to(DEVICE), b["attn_mask"].to(DEVICE),
                b["image"].to(DEVICE),     b["user_id"].to(DEVICE),
                b["item_id"].to(DEVICE),   gid)
            S.append(torch.sigmoid(logits).cpu().numpy())
            L.append(b["label"].numpy())
            U.append(b["user_id"].numpy())
            I.append(b["item_id"].numpy())
    return (np.concatenate(S), np.concatenate(L),
            np.concatenate(U), np.concatenate(I))


def find_best_threshold(model, val_dataset):
    """
    Sweep thresholds on the VALIDATION set to find the one
    that maximises accuracy. This is then used for test evaluation.
    Never touches the test set during this search.
    """
    scores, labels, _, _ = get_all_scores(model, val_dataset)
    best_thr, best_acc = 0.5, 0.0
    for thr in np.arange(0.25, 0.80, 0.02):
        acc = accuracy_score(labels, (scores >= thr).astype(int))
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    print(f"  [Threshold] Best on val set: {best_thr:.2f}  "
          f"(val accuracy={best_acc:.4f})")
    return float(best_thr)


def compute_metrics(model, dataset, threshold=0.5, k=TOP_K):
    scores, labels, users, items = get_all_scores(model, dataset)
    preds = (scores >= threshold).astype(int)

    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec  = recall_score(labels, preds, zero_division=0)
    f1   = f1_score(labels, preds, zero_division=0)
    try:
        auc = roc_auc_score(labels, scores)
    except Exception:
        auc = 0.0

    disc = 1.0 / np.log2(np.arange(2, k + 2))
    hits, ndcgs = [], []
    for uid in np.unique(users):
        m  = users == uid
        sl = labels[m][np.argsort(scores[m])[::-1][:k]]
        hits.append(float(sl.sum() > 0))
        n_pos = int(labels[m].sum())
        dcg   = (sl * disc[:len(sl)]).sum()
        idcg  = disc[:min(n_pos, k)].sum() if n_pos > 0 else 1e-8
        ndcgs.append(dcg / max(idcg, 1e-8))

    return {"Accuracy": acc, "Precision": prec, "Recall": rec,
            "F1": f1, "AUC": auc,
            f"Hit@{k}": float(np.mean(hits)),
            f"NDCG@{k}": float(np.mean(ndcgs))}


def print_metrics(metrics, title="Evaluation", threshold=0.5):
    print(f"\n{'=' * 58}\n  {title}\n  (classification threshold = {threshold:.2f})\n{'=' * 58}")
    targets = {"Accuracy": 0.85, "AUC": 0.88, "F1": 0.85}
    for k, v in metrics.items():
        tgt  = targets.get(k)
        flag = (f" ✓" if tgt and v >= tgt
                else f" (target ≥ {tgt:.2f})" if tgt else "")
        print(f"  {k:<16} {v:.4f}{flag}")
    print("=" * 58 + "\n")


def top_n_recommendations(model, dataset, target_user_id, n=TOP_K, threshold=0.5):
    scores, labels, users, items = get_all_scores(model, dataset)
    mask = users == target_user_id
    if mask.sum() == 0:
        print(f"[!] User {target_user_id} not in this split"); return []
    idx  = np.argsort(scores[mask])[::-1][:n]
    rows = list(zip(items[mask][idx], scores[mask][idx], labels[mask][idx]))
    print(f"\n{'='*52}\n  Top-{n} for User {target_user_id}\n{'='*52}")
    for rank, (item, sc, gt) in enumerate(rows, 1):
        flag = "✓ Liked" if gt else "  ------"
        print(f"  {rank:<4} item={int(item):<8} score={sc:.4f}  {flag}")
    print("=" * 52)
    return rows
