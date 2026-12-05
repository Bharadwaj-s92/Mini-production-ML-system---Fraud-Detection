"""Central config so paths and constants are not scattered around the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "creditcard.csv"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount", "Hour"]
TARGET = "Class"
TIME_COL = "Time"

# Temporal split: first 70% of time -> train, next 15% -> val, last 15% -> test
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15

# Business cost assumptions (INR-agnostic units) used for threshold selection.
# Missing a fraud costs roughly the transaction amount + chargeback handling;
# a false alarm costs a manual review / customer friction.
COST_FN = 100.0
COST_FP = 5.0

RANDOM_STATE = 42
