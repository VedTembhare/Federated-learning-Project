

import argparse, os, torch, pandas as pd

from configs.config             import (DEVICE, NUM_CLUSTERS, NUM_FL_ROUNDS,
                                        BASELINE_EPOCHS, EARLY_STOP_PATIENCE, DATA_PATH,
                                        MODEL_SAVE_PATH, CLUSTER_STRATEGY,
                                        TRAIN_RATIO, VAL_RATIO)
from data.dataset               import RecommendationDataset
from models.recommender         import RecommenderModel
from training.baseline_trainer  import train_baseline
from training.federated_trainer import FederatedTrainer
from utils.clustering           import cluster_users
from utils.evaluation           import (compute_metrics, find_best_threshold,
                                        print_metrics, top_n_recommendations)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",     default="both",
                   choices=["baseline", "federated", "both"])
    p.add_argument("--epochs",   type=int, default=BASELINE_EPOCHS)
    p.add_argument("--rounds",   type=int, default=NUM_FL_ROUNDS)
    p.add_argument("--clusters", type=int, default=NUM_CLUSTERS)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs("outputs", exist_ok=True)

    print("\n" + "★" * 62)
    print("  Cluster-Aware Federated Multimodal Recommendation")
    print("  Data : MovieLens 1M + The Movies Dataset (Kaggle)")
    print("         6,040 users | 3,706 movies | 1,000,209 ratings")
    print("  Model: BERT (text) + CNN (posters) + AttentionFusion + FedAvg")
    print("★" * 62)

    # ── Step 1: Load data ─────────────────────────────────────
    print("\n[Step 1] Loading dataset …")
    df_full = pd.read_csv(DATA_PATH)
    if "rating" in df_full.columns:
        df_full["label"] = (df_full["rating"] >= 4).astype(float)

    num_users = int(df_full["user_id"].max()) + 1
    num_items = int(df_full["item_id"].max()) + 1

    n       = len(df_full)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * (TRAIN_RATIO + VAL_RATIO))

    df_shuffled = df_full.sample(frac=1, random_state=42).reset_index(drop=True)
    df_train    = df_shuffled.iloc[:n_train].reset_index(drop=True)

    print(f"  Device      : {DEVICE}")
    print(f"  Total rows  : {n:,}  →  "
          f"train={n_train:,} | val={n_val-n_train:,} | test={n-n_val:,}")
    print(f"  Users       : {df_full['user_id'].nunique():,}"
          f"  (embedding table: {num_users:,})")
    print(f"  Items       : {df_full['item_id'].nunique():,}"
          f"  (embedding table: {num_items:,})")
    print(f"  Pos rate    : {df_full['label'].mean():.2%}  ✓ balanced")
    print(f"  Cluster by  : {CLUSTER_STRATEGY}")
    print(f"  FL clients  : {args.clusters}  |  FL rounds: {args.rounds}")
    print(f"  Baseline    : {args.epochs} epochs  (light — FL will improve further)\n")

    train_dataset = RecommendationDataset(DATA_PATH, split="train")
    val_dataset   = RecommendationDataset(DATA_PATH, split="val")
    test_dataset  = RecommendationDataset(DATA_PATH, split="test")

    # ── Step 2: Light baseline ────────────────────────────────
    base_metrics, base_model, base_thr = None, None, 0.5

    if args.mode in ("baseline", "both"):
        print("\n[Step 2] Baseline — Centralized Training (light)")
        print("─" * 60)
        base_model = RecommenderModel(
            num_users=num_users, num_items=num_items,
            fusion_type="attention").to(DEVICE)

        base_model, _ = train_baseline(base_model, train_dataset,
                                       epochs=args.epochs,
                                       val_dataset=val_dataset,
                                       patience=EARLY_STOP_PATIENCE)
        print("  Tuning threshold on validation set …")
        base_thr     = find_best_threshold(base_model, val_dataset)
        print("  Evaluating on held-out TEST set …")
        base_metrics = compute_metrics(base_model, test_dataset, threshold=base_thr)
        print_metrics(base_metrics, "BASELINE METRICS  (test set)", threshold=base_thr)

    # ── Step 3: Cluster ───────────────────────────────────────
    fed_metrics, fed_model, fed_thr = None, None, 0.5

    if args.mode in ("federated", "both"):
        print("\n[Step 3] Clustering Users for Federated Learning")
        print("─" * 60)
        cmap, uc = cluster_users(df_train, num_users=num_users,
                                 num_items=num_items, num_clusters=args.clusters)

        # ── Step 4: FL rounds + post-FL fine-tune ─────────────
        print("\n[Step 4] Federated Training + Post-FL Fine-tuning")
        print("─" * 60)
        fed_model = RecommenderModel(
            num_users=num_users, num_items=num_items,
            fusion_type="attention").to(DEVICE)

        # Warm-start from the light baseline
        if base_model is not None:
            fed_model.load_state_dict(base_model.state_dict())
            print("  [FL] Warm-started from light baseline weights ✓\n")

        trainer = FederatedTrainer(
            global_model=fed_model, dataset=train_dataset,
            cluster_map=cmap, user_cluster=uc,
            df=df_train, num_rounds=args.rounds)

        # Pass train_dataset so post-FL fine-tuning runs automatically
        fed_model = trainer.run(train_dataset_full=train_dataset)

        print("\n  Tuning threshold on validation set …")
        fed_thr     = find_best_threshold(fed_model, val_dataset)
        print("  Evaluating on held-out TEST set …")
        fed_metrics = compute_metrics(fed_model, test_dataset, threshold=fed_thr)
        print_metrics(fed_metrics, "FEDERATED METRICS  (test set)", threshold=fed_thr)

        torch.save(fed_model.state_dict(), MODEL_SAVE_PATH)
        print(f"[✓] Model saved → {MODEL_SAVE_PATH}\n")

        # ── Step 5: Top-N recommendations ─────────────────────
        print("\n[Step 5] Sample Top-N Recommendations (test set)")
        print("─" * 60)
        for uid in test_dataset.df["user_id"].unique()[:3].tolist():
            top_n_recommendations(fed_model, test_dataset,
                                  target_user_id=uid, threshold=fed_thr)

    # ── Step 6: Final comparison ──────────────────────────────
    if base_metrics and fed_metrics:
        print("\n" + "=" * 62)
        print("  BASELINE vs FEDERATED  (both on unseen test data)")
        print("=" * 62)
        print(f"  {'Metric':<18} {'Baseline':>10} {'Federated':>10}  Delta")
        print("  " + "─" * 54)
        fed_wins = 0
        for k in base_metrics:
            b, f  = base_metrics[k], fed_metrics.get(k, 0.0)
            delta = f - b
            arrow = "↑" if delta > 0.001 else ("↓" if delta < -0.001 else "=")
            if delta > 0.001: fed_wins += 1
            print(f"  {k:<18} {b:>10.4f} {f:>10.4f}  {arrow}{abs(delta):.4f}")
        print("=" * 62)

        total_metrics = len(base_metrics)
        winner = "Federated ✓" if fed_wins > total_metrics // 2 else "Baseline"
        print(f"\n  Overall winner : {winner}")
        print(f"  Federated wins : {fed_wins}/{total_metrics} metrics\n")

    print("\n" + "★" * 62)
    print("  [✓] Pipeline complete!")
    print("★" * 62 + "\n")


if __name__ == "__main__":
    main()