"""Metric helpers. Accuracy is deliberately NOT a headline metric:
with ~0.17% fraud, predicting 'never fraud' already scores 99.8%."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import COST_FN, COST_FP


def business_cost(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return COST_FN * fn + COST_FP * fp


def pick_threshold(y, proba):
    """Choose the threshold that minimises expected business cost on VALIDATION."""
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), np.quantile(proba, np.linspace(0.95, 0.9999, 200))]))
    costs = [business_cost(y, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def recall_at_precision(y, proba, min_precision=0.8):
    p, r, _ = precision_recall_curve(y, proba)
    ok = r[p >= min_precision]
    return float(ok.max()) if len(ok) else 0.0


def full_report(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "PR-AUC": average_precision_score(y, proba),
        "ROC-AUC": roc_auc_score(y, proba),
        "Recall@P>=0.80": recall_at_precision(y, proba, 0.8),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1 (fraud)": f1_score(y, pred, zero_division=0),
        "F1-macro": f1_score(y, pred, average="macro", zero_division=0),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "Cost": business_cost(y, pred),
        "Threshold": thr,
    }


def plot_pr(curves: dict, path, prevalence):
    plt.figure(figsize=(6, 4.2))
    for name, (y, proba) in curves.items():
        p, r, _ = precision_recall_curve(y, proba)
        plt.plot(r, p, label=f"{name} (AP={average_precision_score(y, proba):.3f})")
    plt.axhline(prevalence, ls="--", c="grey", label=f"No-skill ({prevalence:.4f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall curve (test set)")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_cm(y, proba, thr, path, title):
    cm = confusion_matrix(y, (proba >= thr).astype(int), labels=[0, 1])
    plt.figure(figsize=(3.6, 3.2))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["Legit", "Fraud"]); plt.yticks([0, 1], ["Legit", "Fraud"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(title, fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_cost_curve(y, proba, thr, path):
    ts = np.linspace(0.01, 0.99, 99)
    costs = [business_cost(y, (proba >= t).astype(int)) for t in ts]
    plt.figure(figsize=(6, 3.4))
    plt.plot(ts, costs); plt.axvline(thr, c="r", ls="--", label=f"chosen t={thr:.3f}")
    plt.xlabel("Decision threshold"); plt.ylabel("Business cost (val)")
    plt.title("Threshold vs expected cost (validation)"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
