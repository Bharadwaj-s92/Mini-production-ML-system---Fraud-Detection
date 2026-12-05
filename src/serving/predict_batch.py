"""Batch CLI scoring (secondary path, e.g. for nightly back-scoring).

Run:  python -m src.serving.predict_batch --input data/sample_unseen.csv --output reports/scored.csv
"""
import argparse
import logging
import time

import pandas as pd

from src.serving.model_service import ModelService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("batch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--id-col", default="transaction_id")
    a = ap.parse_args()

    svc = ModelService(); svc.load()
    df = pd.read_csv(a.input)
    if a.id_col not in df:
        df[a.id_col] = [f"row_{i}" for i in range(len(df))]
    log.info("Scoring %d records from %s", len(df), a.input)
    t0 = time.perf_counter()
    proba, flag, source, _ = svc.score(df.to_dict(orient="records"))
    dt = time.perf_counter() - t0
    out = pd.DataFrame({a.id_col: df[a.id_col], "fraud_probability": proba.round(6),
                        "is_fraud": flag.astype(int), "decision_source": source,
                        "model_version": svc.meta["model_version"]})
    out.to_csv(a.output, index=False)
    log.info("Done: %d rows in %.3fs (%.0f records/sec), %d flagged, source=%s -> %s",
             len(df), dt, len(df) / dt, int(flag.sum()), source, a.output)


if __name__ == "__main__":
    main()
