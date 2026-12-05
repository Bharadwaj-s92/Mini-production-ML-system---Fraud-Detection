"""Drift monitoring: PSI + two-sample KS per feature, and prediction drift.

Run:  python -m src.monitoring
It compares the TRAIN reference window with the later TEST window (a stand-in
for 'live traffic'), plus a synthetic shifted window to show alerts firing.
"""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import ARTIFACT_DIR, FEATURES, REPORT_DIR
from src.data_pipeline import add_features, clean, load_raw, temporal_split

PSI_WARN, PSI_ALERT, KS_P = 0.10, 0.25, 0.01


def psi(ref_edges, ref_props, live):
    edges = np.array(ref_edges, dtype=float).copy()
    edges[0], edges[-1] = -np.inf, np.inf
    live_props = np.histogram(live, bins=edges)[0] / max(len(live), 1)
    e = np.clip(np.array(ref_props), 1e-6, None); a = np.clip(live_props, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(live: pd.DataFrame, ref) -> pd.DataFrame:
    rows = []
    for f in FEATURES:
        p = psi(ref["stats"][f]["edges"], ref["stats"][f]["props"], live[f].dropna())
        ks = ks_2samp(ref["sample"][f], live[f].dropna())
        status = "ALERT" if p >= PSI_ALERT else "WARN" if p >= PSI_WARN or ks.pvalue < KS_P else "OK"
        rows.append({"feature": f, "PSI": round(p, 4), "KS_stat": round(ks.statistic, 4),
                     "KS_p": float(f"{ks.pvalue:.2e}"), "status": status})
    return pd.DataFrame(rows).sort_values("PSI", ascending=False)


def main():
    ref = joblib.load(ARTIFACT_DIR / "reference_stats.joblib")
    _, _, test, _ = temporal_split(add_features(clean(load_raw())))
    real = drift_report(test, ref)
    shifted = test.copy()
    shifted["Amount"] = shifted["Amount"] * 1.8       # e.g. inflation / new high-value merchant
    shifted["V14"] = shifted["V14"] + 0.6             # simulated upstream encoding change
    synth = drift_report(shifted, ref)
    out = {"test_window_top5": real.head(5).to_dict(orient="records"),
           "test_window_counts": real["status"].value_counts().to_dict(),
           "synthetic_shift_top5": synth.head(5).to_dict(orient="records"),
           "synthetic_counts": synth["status"].value_counts().to_dict()}
    (REPORT_DIR / "drift.json").write_text(json.dumps(out, indent=2))
    print(real.head(8).to_string(index=False)); print(); print(synth.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
