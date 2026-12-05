"""Empirical latency / throughput profiling against a running API.

Start the API first, then:
  python -m src.serving.benchmark --n 1000 --concurrency 1 4 8
Also measures offline batch throughput (records/sec) of the scoring core.
"""
import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from src.config import REPORT_DIR
from src.data_pipeline import add_features, clean, load_raw, temporal_split
from src.serving.model_service import ModelService


def payloads(n, batch=1, seed=0):
    _, _, test, _ = temporal_split(add_features(clean(load_raw())))
    s = test.sample(n * batch, random_state=seed, replace=True)
    cols = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    recs = s[cols].to_dict(orient="records")
    for i, r in enumerate(recs):
        r["transaction_id"] = f"bench_{i}"
    return [{"transactions": recs[i * batch:(i + 1) * batch]} for i in range(n)], test


def pct(xs):
    a = np.array(xs)
    return {"n": len(a), "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 2),
            "mean_ms": round(statistics.mean(a), 2), "max_ms": round(float(a.max()), 2)}


def run_http(url, bodies, conc):
    client = httpx.Client(timeout=10)
    for b in bodies[:20]:  # warm-up, excluded from stats
        client.post(url, json=b)
    lat, errors = [], 0

    def one(b):
        t0 = time.perf_counter()
        r = client.post(url, json=b)
        return (time.perf_counter() - t0) * 1000, r.status_code

    t0 = time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        for ms, code in ex.map(one, bodies):
            lat.append(ms); errors += code != 200
    wall = time.perf_counter() - t0
    res = pct(lat); res.update({"concurrency": conc, "req_per_s": round(len(bodies) / wall, 1), "errors": errors})
    return res


def run_offline(test):
    svc = ModelService(); svc.load()
    cols = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    out = []
    for size in (1, 100, 1000, 10000, len(test)):
        recs = test[cols].head(size).to_dict(orient="records")
        times = []
        for _ in range(5 if size < 10000 else 3):
            t0 = time.perf_counter(); svc.score(recs); times.append(time.perf_counter() - t0)
        best = min(times)
        out.append({"batch_size": size, "seconds": round(best, 4), "records_per_s": round(size / best)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/predict")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    a = ap.parse_args()
    single, test = payloads(a.n, 1)
    batch50, _ = payloads(max(a.n // 5, 100), 50, seed=1)
    res = {"single_record": [run_http(a.url, single, c) for c in a.concurrency],
           "batch_50_records": [run_http(a.url, batch50, 1)],
           "offline_throughput": run_offline(test)}
    print(json.dumps(res, indent=2))
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(res["single_record"]).to_csv(REPORT_DIR / "benchmark_latency.csv", index=False)


if __name__ == "__main__":
    main()
