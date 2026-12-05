"""Model loading and scoring, kept separate from the HTTP layer so it can be
used by the API, the batch CLI and the tests in the same way."""
import json
import logging

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACT_DIR

log = logging.getLogger("model_service")


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """Same interpretable rule as the training baseline; used as fallback."""
    v14 = df["V14"].fillna(0) if "V14" in df else 0
    v17 = df["V17"].fillna(0) if "V17" in df else 0
    return np.clip((-v14 - v17) / 20.0, 0, 1).to_numpy(dtype=float)


class ModelService:
    def __init__(self, artifact_dir=ARTIFACT_DIR):
        self.artifact_dir = artifact_dir
        self.model = None
        self.meta = {}
        self.ref = None

    def load(self):
        self.meta = json.loads((self.artifact_dir / "model_meta.json").read_text())
        self.model = joblib.load(self.artifact_dir / "model_pipeline.joblib")
        self.ref = joblib.load(self.artifact_dir / "reference_stats.joblib")["stats"]
        log.info("Loaded model %s (threshold=%.4f)", self.meta["model_version"], self.meta["threshold"])

    @property
    def ready(self):
        return self.model is not None

    def to_frame(self, records: list) -> pd.DataFrame:
        df = pd.DataFrame(records)
        df["Hour"] = (df["Time"] // 3600) % 24
        for f in self.meta["features"]:
            if f not in df:
                df[f] = np.nan
        return df

    def warnings_for(self, df: pd.DataFrame) -> list:
        """Flag missing and out-of-training-range values per row (does not block scoring)."""
        out = [[] for _ in range(len(df))]
        for f in self.meta["features"]:
            col = df[f]
            r = self.ref[f]
            for i in np.where(col.isna())[0]:
                out[i].append(f"{f} missing - imputed with train median")
            for i in np.where((col < r["p01"]) | (col > r["p99"]))[0]:
                out[i].append(f"{f} outside 99.8% training range")
        return out

    def score(self, records: list):
        """Returns (probabilities, is_fraud, source, warnings)."""
        df = self.to_frame(records)
        warns = self.warnings_for(df) if self.ref else [[] for _ in range(len(df))]
        try:
            if not self.ready:
                raise RuntimeError("model not loaded")
            proba = self.model.predict_proba(df[self.meta["features"]])[:, 1]
            if not np.all(np.isfinite(proba)):
                raise ValueError("non-finite model output")
            return proba, proba >= self.meta["threshold"], "model", warns
        except Exception as exc:  # graceful degradation
            log.exception("Model scoring failed, using fallback rule: %s", exc)
            proba = rule_score(df)
            thr = self.meta.get("fallback_rule_threshold", 0.5)
            return proba, proba >= thr, "fallback_rule", warns
