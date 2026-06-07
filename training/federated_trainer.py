
import copy, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from configs.config import (DEVICE, BATCH_SIZE, LOCAL_EPOCHS,
                             LEARNING_RATE, AE_LOSS_WEIGHT,
                             LOCAL_LR_FACTOR, FL_MOMENTUM,
                             FL_FINETUNE_EPOCHS, MIN_CLUSTER_SIZE)

try:
    from configs.config import ACCUM_STEPS
except ImportError:
    ACCUM_STEPS = 4   # lighter accumulation for FL clients


class FocalBCELoss(nn.Module):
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


def _train_client(model, loader, epochs, lr):
    """Train one FL client with gradient accumulation."""
    model = model.to(DEVICE).train()
    crit  = FocalBCELoss()
    mse   = nn.MSELoss()
    opt   = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=5e-4)

    total, n = 0.0, 0
    opt.zero_grad()

    for _ in range(epochs):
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

            sc, tr, tf, ir, if_ = model(tid, mask, img, uid, iid, gid, emb)
            loss = (crit(sc, lbl)
                    + AE_LOSS_WEIGHT * (mse(tr, tf.detach())
                                       + mse(ir, if_.detach())))
            (loss / ACCUM_STEPS).backward()
            total += loss.item()
            n     += 1

            if (step + 1) % ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()

    return model.state_dict(), total / max(n, 1)


def _fedavg(states, weights, momentum_state, momentum):
    """Weighted FedAvg with server momentum."""
    new_state = {}
    for k in states[0]:
        avg = sum(s[k].float() * w for s, w in zip(states, weights))
        if momentum_state and k in momentum_state:
            avg = (1 - momentum) * avg + momentum * momentum_state[k]
        new_state[k] = avg
    return new_state


def _finetune(model, dataset, epochs, lr):
    """Post-FL fine-tuning on full training set."""
    print(f"\n  [Post-FL Fine-tune] {epochs} epochs on full train set ...")
    loader    = DataLoader(dataset, batch_size=BATCH_SIZE * 2,
                           shuffle=True, num_workers=0)
    crit      = FocalBCELoss()
    mse       = nn.MSELoss()
    opt       = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr * 0.3, weight_decay=5e-4)

    total_steps  = epochs * len(loader)
    warmup_steps = max(1, total_steps // 8)

    def lr_fn(s):
        if s < warmup_steps:
            return s / warmup_steps
        t = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    model = model.to(DEVICE)

    best_loss  = float("inf")
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        opt.zero_grad()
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

            sc, tr, tf, ir, if_ = model(tid, mask, img, uid, iid, gid, emb)
            loss = (crit(sc, lbl)
                    + AE_LOSS_WEIGHT * (mse(tr, tf.detach())
                                       + mse(ir, if_.detach())))
            (loss / ACCUM_STEPS).backward()
            total += loss.item(); n += 1

            if (step + 1) % ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()

        avg = total / max(n, 1)
        print(f"  [Fine-tune] Epoch {ep}/{epochs}  "
              f"loss={avg:.5f}  lr={sched.get_last_lr()[-1]:.7f}")
        if avg < best_loss:
            best_loss  = avg
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
        print(f"  [Fine-tune ✓] Best weights restored (loss={best_loss:.5f})")
    return model


class FederatedTrainer:
    def __init__(self, global_model, dataset, cluster_map,
                 user_cluster, df, num_rounds):
        self.model        = global_model
        self.dataset      = dataset
        self.cluster_map  = cluster_map
        self.user_cluster = user_cluster
        self.df           = df
        self.num_rounds   = num_rounds
        self.momentum_st  = None

    def _loader(self, cid):
        from utils.clustering import get_cluster_sample_indices
        idx = get_cluster_sample_indices(
            self.df, self.user_cluster, cid)
        if len(idx) < MIN_CLUSTER_SIZE:
            return None, 0
        return (DataLoader(Subset(self.dataset, idx),
                           batch_size=BATCH_SIZE,
                           shuffle=True, num_workers=0),
                len(idx))

    def run(self, train_dataset_full=None):
        print("\n" + "=" * 65)
        print("  FEDERATED LEARNING — CLUSTER-AWARE FedAvg")
        print(f"  Rounds: {self.num_rounds}  |  "
              f"Clients: {len(self.cluster_map)}")
        print("=" * 65)

        client_lr = LEARNING_RATE * LOCAL_LR_FACTOR

        for rnd in range(1, self.num_rounds + 1):
            print(f"\n── Round {rnd}/{self.num_rounds} " + "─" * 30)
            states, counts = [], []

            for cid in range(len(self.cluster_map)):
                loader, n = self._loader(cid)
                if loader is None:
                    print(f"  [Client {cid:2d}] skipped  "
                          f"(n<{MIN_CLUSTER_SIZE})")
                    continue

                local = copy.deepcopy(self.model)
                sd, loss = _train_client(
                    local, loader, LOCAL_EPOCHS, client_lr)
                print(f"  [Client {cid:2d}] n={n:6,}  loss={loss:.5f}")
                states.append(sd)
                counts.append(n)

            if not states:
                print("  [!] No clients trained this round")
                continue

            total   = sum(counts)
            weights = [c / total for c in counts]
            new_st  = _fedavg(states, weights,
                               self.momentum_st, FL_MOMENTUM)
            self.momentum_st = new_st
            self.model.load_state_dict(new_st)
            print(f"\n  [Server] Aggregated {len(states)} clients ✓  "
                  f"total samples: {total:,}")

        print("\n[✓] FL rounds complete!")

        # Post-FL fine-tuning
        if train_dataset_full is not None and FL_FINETUNE_EPOCHS > 0:
            self.model = _finetune(
                self.model, train_dataset_full,
                FL_FINETUNE_EPOCHS, LEARNING_RATE)

        return self.model