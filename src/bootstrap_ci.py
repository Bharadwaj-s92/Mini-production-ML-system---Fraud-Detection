"""Bootstrap 95% CIs on the test set (only ~52 frauds, so point estimates are noisy).
Run: python -m src.bootstrap_ci"""
import json

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

from src.config import ARTIFACT_DIR, REPORT_DIR
from src.data_pipeline import get_splits, xy
from src.train import heuristic_rule

_, _, test, _, _ = get_splits()
X, y = xy(test)
model = joblib.load(ARTIFACT_DIR / "model_pipeline.joblib")
scores = {"LightGBM (tuned)": model.predict_proba(X)[:, 1], "Rule (V14,V17)": heuristic_rule(X)}
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
out = {}
for k, s in scores.items():
    aps = [average_precision_score(y[i], s[i]) for i in idx]
    out[k] = {"PR-AUC": round(average_precision_score(y, s), 4),
              "CI95": [round(float(np.percentile(aps, 2.5)), 4), round(float(np.percentile(aps, 97.5)), 4)]}
diff = [average_precision_score(y[i], scores["LightGBM (tuned)"][i]) - average_precision_score(y[i], scores["Rule (V14,V17)"][i]) for i in idx]
out["LGBM_minus_Rule"] = {"mean": round(float(np.mean(diff)), 4), "P(diff>0)": round(float(np.mean(np.array(diff) > 0)), 3)}
print(json.dumps(out, indent=2))
(REPORT_DIR / "bootstrap_ci.json").write_text(json.dumps(out, indent=2))
