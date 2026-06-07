
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Dataset sizes (update after build_dataset.py) ─────────────────────────────
NUM_USERS  = 6040      # from build_dataset.py output
NUM_ITEMS  = 3695      # from build_dataset.py output
NUM_GENRES = 10

# ── Model dims ────────────────────────────────────────────────────────────────
LATENT_DIM    = 256
USER_EMB_DIM  = 64
ITEM_EMB_DIM  = 64
GENRE_EMB_DIM = 16

# ── Image ─────────────────────────────────────────────────────────────────────
IMG_SIZE = 64

# ── Training — BLOCK-WISE PROCESSING ─────────────────────────────────────────
BATCH_SIZE      = 64     # mini-batch size (memory-safe)
ACCUM_STEPS     = 8      # gradient accumulation steps
                         # effective batch = 64 × 8 = 512
LEARNING_RATE   = 3e-4
BASELINE_EPOCHS = 12
AE_LOSS_WEIGHT  = 0.001
DROPOUT_RATE    = 0.35

# ── Early stopping ────────────────────────────────────────────────────────────
EARLY_STOP_PATIENCE = 12   # full 12 epochs, no early stop

# ── BERT ──────────────────────────────────────────────────────────────────────
BERT_UNFREEZE_LAYERS = 0   # FROZEN — 3-5 min/epoch on CPU
TEXT_SEQ_LEN         = 64  # captures most plot text

# ── Data split ────────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10

# ── Federated ─────────────────────────────────────────────────────────────────
NUM_CLUSTERS       = 8
CLUSTER_STRATEGY   = "genre"
NUM_FL_ROUNDS      = 5
LOCAL_EPOCHS       = 1
LOCAL_LR_FACTOR    = 0.8
FL_MOMENTUM        = 0.25
FL_FINETUNE_EPOCHS = 3
MIN_CLUSTER_SIZE   = 5

# ── Eval ──────────────────────────────────────────────────────────────────────
TOP_K = 10

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH       = "data/mmimdb_dataset.csv"
MODEL_SAVE_PATH = "outputs/best_model.pth"