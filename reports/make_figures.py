"""Extra report figures (architecture, latency, drift). Run: python reports/make_figures.py"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = Path(__file__).parent; F = R / "figures"

# --- architecture ---
fig, ax = plt.subplots(figsize=(10, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)
def box(x, y, w, h, t, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
def arr(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333"))
ax.text(0.1, 4.4, "OFFLINE (training)", fontsize=9, weight="bold", color="#1f4e79")
ax.text(0.1, 2.05, "ONLINE / BATCH (serving)", fontsize=9, weight="bold", color="#7a3b00")
T, S, A = "#dbe9f6", "#fde6cf", "#e2f0d9"
box(0.1, 3.1, 1.5, 0.9, "creditcard.csv\n284,807 txns", T)
box(2.0, 3.1, 1.8, 0.9, "data_pipeline.py\ndedupe + Hour\ntemporal split + audit", T)
box(4.2, 3.1, 1.9, 0.9, "train.py\nimpute+scale (train-fit)\nRule / LogReg / LightGBM", T)
box(6.5, 3.1, 1.6, 0.9, "Threshold on VAL\n(min business cost)", T)
box(8.4, 2.6, 1.5, 1.6, "artifacts/\nmodel_pipeline.joblib\nmodel_meta.json\nreference_stats", A)
for a in [(1.6, 3.55, 2.0, 3.55), (3.8, 3.55, 4.2, 3.55), (6.1, 3.55, 6.5, 3.55), (8.1, 3.55, 8.4, 3.55)]: arr(*a)
box(0.1, 0.9, 1.5, 0.9, "Client / payment\nswitch (JSON)", S)
box(2.0, 0.9, 1.7, 0.9, "FastAPI /predict\nPydantic schema\n422 on bad input", S)
box(4.1, 0.9, 1.9, 0.9, "ModelService\nloaded once at startup\nwarnings (missing/OOR)", S)
box(6.4, 1.25, 1.6, 0.6, "LightGBM score\n>= threshold", S)
box(6.4, 0.45, 1.6, 0.6, "Fallback rule\n(V14,V17)", "#f8d7da")
box(8.4, 0.45, 1.5, 1.4, "Logs / /metrics\nlatency, 4xx,\nfallback count\nPSI / KS drift", A)
box(2.0, 0.05, 1.7, 0.6, "predict_batch.py (CLI)", S)
for a in [(1.6, 1.35, 2.0, 1.35), (3.7, 1.35, 4.1, 1.35), (6.0, 1.45, 6.4, 1.55), (6.0, 1.15, 6.4, 0.75), (8.0, 1.2, 8.4, 1.2), (3.7, 0.35, 4.1, 1.0)]: arr(*a)
arr(9.15, 2.6, 5.05, 1.8)
ax.text(7.6, 2.4, "load artifacts", fontsize=7, style="italic")
plt.tight_layout(); plt.savefig(F / "architecture.png", dpi=170); plt.close()

# --- latency ---
b = json.loads((R / "benchmark.json").read_text())["single_record"]
x = [r["concurrency"] for r in b]; w = 0.25
plt.figure(figsize=(6, 3.3))
for i, k in enumerate(["p50_ms", "p95_ms", "p99_ms"]):
    plt.bar([j + (i - 1) * w for j in range(len(x))], [r[k] for r in b], w, label=k.replace("_ms", ""))
plt.xticks(range(len(x)), [f"{c} client(s)\n{r['req_per_s']} req/s" for c, r in zip(x, b)])
plt.ylabel("Latency (ms)"); plt.title("API latency over 1,000 requests per setting"); plt.legend(); plt.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig(F / "latency.png", dpi=150); plt.close()
