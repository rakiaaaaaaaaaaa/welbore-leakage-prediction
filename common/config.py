"""Central configuration shared by every pipeline stage.

Paths are anchored to this project's root ("wellbore project full"), not the
original "1" project. Constants (targets, seeds, thresholds) are carried over
from the original pipeline / guide.md so later stages stay methodologically
consistent with the prior work.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "data.csv"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Targets (unchanged from the original study — see ../guide.md)
# ---------------------------------------------------------------------------
TARGET_Q1 = "leakage_exists"          # binary classification: will it leak
TARGET_Q2 = "time_to_leak_days"       # regression, leaking wells only: when
TARGET_Q3 = "inferred_flow_m3d"       # regression, leaking wells only: how much

# Natural key columns (identifiers, not features)
ID_COLS = ["UWI", "License"]

# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------
SPATIAL_GRID_KM = 10          # spatial grid-cell size for leak-rate mapping
OUTLIER_IQR_MULTIPLIER = 1.5  # standard Tukey fence
SKEW_THRESHOLD = 1.0          # |skewness| beyond this is considered "highly skewed"

# ---------------------------------------------------------------------------
# Preprocessing / feature selection
# ---------------------------------------------------------------------------
GROUP_COL = "License"                  # grouping key: never split a well's license across folds/subsample
MAX_MODEL_ROWS = 120_001               # grouped subsample cap used for CV/tuning (tractability on CPU)
N_FOLDS = 5                            # grouped K-fold, grouped by License
N_TUNING_ITER = 10                     # RandomizedSearchCV iterations
NEAR_DUP_SPEARMAN_THRESHOLD = 0.95     # |Spearman r| above this => near-duplicate features
VIF_THRESHOLD = 10.0                   # variance inflation factor pruning threshold

# Lifecycle tokens that bracket almost every well's operation history but are
# not real wellbore interventions; dropped before computing op-history features.
LIFECYCLE_TOKENS = {"META_SPUD", "META_RIG_RELEASE"}

# ---------------------------------------------------------------------------
# Deep learning (step 4)
# ---------------------------------------------------------------------------
# Cap on sequence length fed to the LSTM/Transformer sequence encoder. Most
# wells have far fewer than 64 operations; the most recent ones are kept.
MAX_SEQ_LEN = 64
DEEP_EPOCHS = 15
DEEP_BATCH_SIZE = 512
DEEP_LR = 1e-3
DEEP_EARLY_STOP_PATIENCE = 4
DEEP_VARIANTS = ("lstm", "transformer")
