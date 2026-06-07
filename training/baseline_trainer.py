
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from configs.config import (DEVICE, BATCH_SIZE, LEARNING_RATE,
                             AE_LOSS_WEIGHT, BERT_UNFREEZE_LAYERS,
                             EARLY_STOP_PATIENCE)

# Gradient accumulation steps — effective batch = BATCH_SIZE × ACCUM_STEPS
try:
    from configs.config import ACCUM_STEPS
except ImportError:
    ACCUM_STEPS = 8   # default if not in config


# ── Focal Loss ────────────────────────────────────────────────────────────────
class FocalBCELoss(nn.Module):
    """
    Focal Loss — handles class imbalance by down-weighting easy examples.
    alpha=0.5 : equal weight to positive and negative classes
    gamma=2.0 : standard focusing parameter
    """
    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce  = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none")
        p    = torch.sigmoid(logits)
        p_t  = p * targets + (1 - p) * (1 - targets)
        a_t  = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (a_t * (1 - p_t) ** self.gamma * bce).mean()


# ── BERT layer unfreezing ─────────────────────────────────────────────────────
def _setup_bert(model):
    """Freeze/unfreeze BERT layers based on config."""
    # First freeze everything
    for p in model.text_encoder.bert.parameters():
        p.requires_grad = False

    if BERT_UNFREEZE_LAYERS > 0:
        total = len(model.text_encoder.bert.encoder.layer)
        start = total - BERT_UNFREEZE_LAYERS
        for layer in model.text_encoder.bert.encoder.layer[start:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in model.text_encoder.bert.pooler.parameters():
            p.requires_grad = True
        n = sum(p.numel() for p in model.text_encoder.bert.parameters()
                if p.requires_grad)
        print(f"  BERT: {BERT_UNFREEZE_LAYERS}/{total} layers unfrozen "
              f"({n:,} params @ lr×0.01)")
    else:
        print(f"  BERT: fully frozen (fastest mode)")


# ── Parameter groups ──────────────────────────────────────────────────────────
def _param_groups(model):
    bert_ids = {id(p) for p in model.text_encoder.bert.parameters()
                if p.requires_grad}
    proj_ids = {id(p) for p in model.text_encoder.proj.parameters()}

    bert_p = [p for p in model.parameters()
              if id(p) in bert_ids and p.requires_grad]
    proj_p = [p for p in model.parameters()
              if id(p) in proj_ids and p.requires_grad]
    rest_p = [p for p in model.parameters()
              if id(p) not in bert_ids
              and id(p) not in proj_ids
              and p.requires_grad]
    return bert_p, proj_p, rest_p


# ── Validation loss ───────────────────────────────────────────────────────────
def _val_loss(model, val_ds, crit, mse):
    model.eval()
    loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2,
                        shuffle=False, num_workers=0)
    total = 0.0
    with torch.no_grad():
        for b in loader:
            tid  = b["token_ids"].to(DEVICE)
            mask = b["attn_mask"].to(DEVICE)
            img  = b["image"].to(DEVICE)
            uid  = b["user_id"].to(DEVICE)
            iid  = b["item_id"].to(DEVICE)
            gid  = b.get("genre_id",
                         torch.zeros(uid.size(0),
                                     dtype=torch.long)).to(DEVICE)
            lbl  = b["label"].to(DEVICE)
            emb  = b.get("bert_embed",
                         torch.zeros(uid.size(0), 768)).to(DEVICE)

            sc, tr, tf, ir, if_ = model(tid, mask, img, uid, iid, gid, emb)
            loss = (crit(sc, lbl)
                    + AE_LOSS_WEIGHT * (mse(tr, tf.detach())
                                       + mse(ir, if_.detach())))
            total += loss.item()
    model.train()
    return total / max(len(loader), 1)


# ── Main trainer ──────────────────────────────────────────────────────────────
def train_baseline(model, train_dataset, epochs=12,
                   val_dataset=None, patience=EARLY_STOP_PATIENCE):
    """
    Block-wise gradient accumulation trainer.

    Every ACCUM_STEPS mini-batches, gradients are averaged and
    weights updated once. Effective batch = BATCH_SIZE × ACCUM_STEPS.

    Overfitting output every epoch:
      train ↓ val ↓  → healthy
      train ↓ val →  → plateau
      train ↓ val ↑  → overfitting (auto-stops after patience epochs)
    """
    print("\n" + "=" * 65)
    print("  BASELINE CENTRALIZED TRAINING  (block-wise accumulation)")
    print("=" * 65)
    print(f"  Samples        : {len(train_dataset):,} train"
          + (f" | {len(val_dataset):,} val" if val_dataset else ""))
    print(f"  Mini-batch     : {BATCH_SIZE}")
    print(f"  Accum steps    : {ACCUM_STEPS}  "
          f"(effective batch = {BATCH_SIZE * ACCUM_STEPS})")
    print(f"  Epochs         : {epochs}  (patience={patience})")
    print()

    _setup_bert(model)

    bert_p, proj_p, rest_p = _param_groups(model)
    n_total = sum(p.numel() for p in model.parameters()
                  if p.requires_grad)
    n_bert  = sum(p.numel() for p in bert_p)
    print(f"  Trainable params : {n_total:,}  "
          f"(BERT: {n_bert:,} @ lr×0.01)\n")

    loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                        shuffle=True, drop_last=True, num_workers=0)

    optimizer = torch.optim.AdamW(
        [{"params": bert_p, "lr": LEARNING_RATE * 0.01},
         {"params": proj_p, "lr": LEARNING_RATE * 0.10},
         {"params": rest_p, "lr": LEARNING_RATE}],
        weight_decay=5e-4,
    )

    total_updates  = (len(loader) // ACCUM_STEPS) * epochs
    warmup_updates = max(1, total_updates // 8)

    def lr_lambda(step):
        if step < warmup_updates:
            return step / warmup_updates
        t = (step - warmup_updates) / max(1, total_updates - warmup_updates)
        return 0.5 * (1.0 + math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = FocalBCELoss(alpha=0.5, gamma=2.0)
    mse_loss  = nn.MSELoss()
    model     = model.to(DEVICE)

    best_val_loss  = float("inf")
    best_state     = None
    no_improve     = 0
    train_losses   = []
    val_losses     = []

    # Print header
    if val_dataset:
        print(f"  {'Epoch':>6}  {'Train':>8}  {'Val':>8}  "
              f"{'LR':>9}  Status")
        print("  " + "─" * 60)
    else:
        print(f"  {'Epoch':>6}  {'Loss':>8}  {'LR':>9}")
        print("  " + "─" * 30)

    for epoch in range(1, epochs + 1):
        model.train()
        running      = 0.0
        update_count = 0
        optimizer.zero_grad()

        for step, b in enumerate(loader):
            tid  = b["token_ids"].to(DEVICE)
            mask = b["attn_mask"].to(DEVICE)
            img  = b["image"].to(DEVICE)
            uid  = b["user_id"].to(DEVICE)
            iid  = b["item_id"].to(DEVICE)
            gid  = b.get("genre_id",
                         torch.zeros(uid.size(0),
                                     dtype=torch.long)).to(DEVICE)
            lbl  = b["label"].to(DEVICE)
            emb  = b.get("bert_embed",
                         torch.zeros(uid.size(0), 768)).to(DEVICE)

            # Forward pass
            sc, tr, tf, ir, if_ = model(tid, mask, img, uid, iid, gid, emb)
            loss = (criterion(sc, lbl)
                    + AE_LOSS_WEIGHT * (mse_loss(tr, tf.detach())
                                       + mse_loss(ir, if_.detach())))

            # Scale loss by accum steps (so gradient magnitude is correct)
            (loss / ACCUM_STEPS).backward()
            running += loss.item()

            # Update weights every ACCUM_STEPS batches
            if (step + 1) % ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                update_count += 1

        avg_train = running / len(loader)
        train_losses.append(avg_train)
        lr_now = scheduler.get_last_lr()[-1]

        if val_dataset:
            avg_val = _val_loss(model, val_dataset, criterion, mse_loss)
            val_losses.append(avg_val)

            if avg_val < best_val_loss - 1e-5:
                best_val_loss = avg_val
                best_state    = {k: v.clone()
                                 for k, v in model.state_dict().items()}
                no_improve    = 0
                status        = "✓ improved"
            else:
                no_improve += 1
                status = (f"✗ EARLY STOP" if no_improve >= patience
                          else f"⚠ plateau ({no_improve}/{patience})"
                          if no_improve >= patience // 2
                          else f"→ waiting  ({no_improve}/{patience})")

            print(f"  Epoch {epoch:>3}/{epochs}  "
                  f"{avg_train:.5f}  {avg_val:.5f}  "
                  f"{lr_now:.7f}  {status}")

            if no_improve >= patience:
                print(f"\n  [Early Stop] Stopped at epoch {epoch}. "
                      f"Best val: {best_val_loss:.5f}")
                break
        else:
            if avg_train < best_val_loss:
                best_val_loss = avg_train
                best_state    = {k: v.clone()
                                 for k, v in model.state_dict().items()}
            print(f"  Epoch {epoch:>3}/{epochs}  "
                  f"{avg_train:.5f}  {lr_now:.7f}")

    if best_state:
        model.load_state_dict(best_state)
        print(f"  [✓] Best weights restored (loss={best_val_loss:.5f})")

    print("[✓] Baseline training complete!\n")
    return model, {"train": train_losses, "val": val_losses}