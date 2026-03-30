from pathlib import Path

# -------------------------
# Project paths
# -------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = DATA_DIR / "artifacts"

MODELS_DIR = PROJECT_ROOT / "models" / "transformer"
REPORTS_DIR = PROJECT_ROOT / "reports"

# -------------------------
# Data columns
# -------------------------

TEXT_COLUMN = "title"
LABEL_COLUMN = "category"
LABEL_ID_COLUMN = "label_id"

# -------------------------
# Split settings
# -------------------------

TEST_SIZE = 0.15
VAL_SIZE = 0.15
RANDOM_SEED = 42

# -------------------------
# Transformer settings
# -------------------------

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 48

# -------------------------
# Training settings
# -------------------------

NUM_EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01