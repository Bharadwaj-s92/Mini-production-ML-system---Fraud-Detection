"""Train baseline + LightGBM, tune threshold on validation, evaluate once on test,
and export production artifacts.

Run:  python -m src.train
"""
import json
import logging
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src import evaluate as ev
from src.config import ARTIFACT_DIR, FEATURES, FIG_DIR, RANDOM_STATE, REPORT_DIR
from src.data_pipeline import get_splits, leakage_audit, xy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")


def preprocessor():
    # Imputer + scaler are fitted ONLY inside Pipeline.fit(X_train).
    # RobustScaler because Amount is heavy-tailed.
    return ColumnTransformer(
        [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("scale", RobustScaler())]), FEATURES)],
        verbose_feature_names_out=False,
    )


def heuristic_rule(X: pd.DataFrame) -> np.ndarray:
    """Interpretable rule baseline (also reused as the serving fallback).
    V14 and V17 are the strongest single separators on the training set."""
    s = (-(X["V14"].fillna(0)) - X["V17"].fillna(0)) / 20.0
    return np.clip(s, 0, 1).to_numpy()


def main():
    ARTIFACT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(parents=True, exist_ok=True)
    train, val, test, cut, split_summary = get_splits()
    audit = leakage_audit(train, val, test, cut)
    log.info("Split summary\n%s", split_summary)
    log.info("Leakage audit: %s", audit)
    assert all(audit.values()), "Leakage audit failed"

    Xtr, ytr = xy(train); Xva, yva = xy(val); Xte, yte = xy(test)
    pos_weight = (ytr == 0).sum() / (ytr == 1).sum()
    log.info("Negative:positive ratio in train = %.1f", pos_weight)

    results, test_probas, val_probas = {}, {}, {}

    # 0) Dummy prior - shows why accuracy is misleading
    prior = ytr.mean()
    acc_dummy = (yte == 0).mean()
    log.info("Dummy 'always legit' accuracy on test = %.4f", acc_dummy)

    # 1) Heuristic rule baseline
    val_probas["Rule (V14,V17)"] = heuristic_rule(Xva)
    test_probas["Rule (V14,V17)"] = heuristic_rule(Xte)

    # 2) Logistic regression baseline (class-weighted)
    logreg = Pipeline([("prep", preprocessor()),
                       ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, C=0.1))])
    t0 = time.time(); logreg.fit(Xtr, ytr); log.info("LogReg fit %.1fs", time.time() - t0)
    val_probas["LogReg (balanced)"] = logreg.predict_proba(Xva)[:, 1]
    test_probas["LogReg (balanced)"] = logreg.predict_proba(Xte)[:, 1]

    # 3) LightGBM with weighted loss; small grid tuned on validation PR-AUC
    best, best_ap, tuning = None, -1, []
    for lr in (0.02, 0.05):
        for leaves in (15, 31):
            for spw in (1.0, 10.0, np.sqrt(pos_weight)):
                clf = lgb.LGBMClassifier(
                    n_estimators=2000, learning_rate=lr, num_leaves=leaves,
                    min_child_samples=50, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=spw,
                    metric="average_precision", random_state=RANDOM_STATE, verbose=-1)
                pipe = Pipeline([("prep", preprocessor()), ("clf", clf)])
                # Fit prep on train only, then pass the transformed val set for early stopping
                prep = pipe.named_steps["prep"].fit(Xtr)
                # Val has only ~60 frauds so AP is noisy: long patience and a
                # minimum of 100 trees stop early-stopping from locking onto a lucky iteration 1-3.
                clf.fit(prep.transform(Xtr), ytr,
                        eval_X=(prep.transform(Xva),), eval_y=(yva,),
                        callbacks=[lgb.early_stopping(300, verbose=False, min_delta=0.0)])
                if clf.best_iteration_ < 100:
                    clf.set_params(n_estimators=100)
                    clf.fit(prep.transform(Xtr), ytr)
                ap = average_precision_score(yva, pipe.predict_proba(Xva)[:, 1])
                tuning.append({"learning_rate": lr, "num_leaves": leaves,
                               "scale_pos_weight": round(float(spw), 1),
                               "best_iter": int(clf.best_iteration_), "val_PR-AUC": round(ap, 4)})
                log.info("lgb lr=%s leaves=%s spw=%.1f -> val AP %.4f (iter %d)", lr, leaves, spw, ap, clf.best_iteration_)
                if ap > best_ap:
                    best_ap, best = ap, pipe
    val_probas["LightGBM (tuned)"] = best.predict_proba(Xva)[:, 1]
    test_probas["LightGBM (tuned)"] = best.predict_proba(Xte)[:, 1]

    # Thresholds are chosen on VALIDATION only, then frozen and applied to test
    for name in test_probas:
        thr = ev.pick_threshold(yva, val_probas[name])
        results[name] = {"val": ev.full_report(yva, val_probas[name], thr),
                         "test": ev.full_report(yte, test_probas[name], thr)}
        # also report the naive 0.5 cut-off for comparison
        results[name]["test@0.5"] = ev.full_report(yte, test_probas[name], 0.5)

    lgb_thr = results["LightGBM (tuned)"]["val"]["Threshold"]
    ev.plot_pr({k: (yte, v) for k, v in test_probas.items()}, FIG_DIR / "pr_curve.png", yte.mean())
    ev.plot_cm(yte, test_probas["LightGBM (tuned)"], lgb_thr, FIG_DIR / "cm_lgbm.png",
               f"LightGBM test (t={lgb_thr:.3f})")
    ev.plot_cost_curve(yva, val_probas["LightGBM (tuned)"], lgb_thr, FIG_DIR / "cost_curve.png")

    # Feature importance (gain) for the report
    imp = pd.Series(best.named_steps["clf"].booster_.feature_importance("gain"), index=FEATURES)
    imp = (imp / imp.sum()).sort_values(ascending=False)

    # ---- Export artifacts ----
    joblib.dump(best, ARTIFACT_DIR / "model_pipeline.joblib")
    # Reference stats from TRAIN for drift monitoring (PSI bins + KS sample)
    ref = {}
    for f in FEATURES:
        col = Xtr[f].to_numpy()
        edges = np.unique(np.quantile(col, np.linspace(0, 1, 11)))
        ref[f] = {"edges": edges.tolist(),
                  "props": (np.histogram(col, bins=edges)[0] / len(col)).tolist(),
                  "p01": float(np.quantile(col, 0.001)), "p99": float(np.quantile(col, 0.999)),
                  "median": float(np.median(col))}
    joblib.dump({"stats": ref, "sample": Xtr.sample(5000, random_state=RANDOM_STATE)},
                ARTIFACT_DIR / "reference_stats.joblib")
    meta = {
        "model_version": "fraud-lgbm-1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES,
        "threshold": lgb_thr,
        "fallback_rule_threshold": results["Rule (V14,V17)"]["val"]["Threshold"],
        "train_fraud_rate": float(prior),
        "val_PR-AUC": round(best_ap, 4),
        "best_params": {k: v for k, v in best.named_steps["clf"].get_params().items()
                        if k in ("learning_rate", "num_leaves", "scale_pos_weight", "n_estimators")},
        "best_iteration": int(best.named_steps["clf"].best_iteration_),
    }
    (ARTIFACT_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2, default=float))

    (REPORT_DIR / "metrics.json").write_text(json.dumps({
        "split_summary": split_summary.reset_index().to_dict(orient="records"),
        "leakage_audit": audit, "dummy_accuracy": acc_dummy, "pos_weight": pos_weight,
        "results": results, "tuning": tuning, "importance_top10": imp.head(10).round(4).to_dict(),
    }, indent=2, default=float))
    log.info("Saved artifacts to %s", ARTIFACT_DIR)
    for k, v in results.items():
        t = v["test"]
        log.info("%-22s test PR-AUC=%.4f P=%.3f R=%.3f F1=%.3f cost=%.0f", k, t["PR-AUC"], t["Precision"], t["Recall"], t["F1 (fraud)"], t["Cost"])


if __name__ == "__main__":
    main()
