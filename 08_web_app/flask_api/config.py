"""Paths and constants shared by the Flask API.

Anchored to the project root ("wellbore project full") so this module works
regardless of the current working directory the Flask process is started
from.
"""

from pathlib import Path
import sys

WEB_APP_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = WEB_APP_DIR.parent

sys.path.insert(0, str(PROJECT_ROOT))
from common import config as project_config  # noqa: E402

CLASSICAL_DIR = PROJECT_ROOT / "03_classical_ml" / "outputs"
DEEP_DIR = PROJECT_ROOT / "04_deep_learning" / "outputs"
PREPROCESSING_DIR = PROJECT_ROOT / "02_preprocessing" / "outputs"
COMPARISON_DIR = PROJECT_ROOT / "05_model_comparison" / "outputs"
XAI_DIR = PROJECT_ROOT / "06_xai" / "outputs"

MODEL_READY_CSV = PREPROCESSING_DIR / "model_ready_full.csv"

# Best-performing deep sequence-encoder variant on Q3 (R2=0.771 vs 0.574 for
# transformer, see 04_deep_learning/outputs/deep_learning_report.md) -- the
# web app serves one deep model, not a variant picker.
DEEP_VARIANT = "lstm"

TARGET_Q1 = project_config.TARGET_Q1
TARGET_Q2 = project_config.TARGET_Q2
TARGET_Q3 = project_config.TARGET_Q3
GROUP_COL = project_config.GROUP_COL
ID_COLS = project_config.ID_COLS
MAX_SEQ_LEN = project_config.MAX_SEQ_LEN

CEMENT_TYPE_BASES = [f"{s}_dominant_cement_type" for s in
                     ("conductor", "intermediate", "liner", "production", "surface")]

NON_FEATURE_COLS = {"UWI", "License", "leakage_exists", "time_to_leak_days", "inferred_flow_m3d"}
