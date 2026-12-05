# Mini Production ML System — Credit Card Fraud Detection

MLME Graded Assignment 1 · Bharadwaj S · 2025EM1200268 · BITS Pilani Digital

An end-to-end fraud scoring system: leak-free temporal split → baseline + LightGBM →
cost-based threshold → serialized pipeline → FastAPI service with Pydantic validation and a
fallback rule → latency/throughput benchmark → PSI/KS drift monitoring.

| Item | Result (test window, 52 frauds out of 42,557) |
|---|---|
| PR-AUC (LightGBM) | **0.764** (95% bootstrap CI 0.649–0.874) vs rule baseline 0.712, logistic regression 0.716 |
| Precision / Recall @ cost-optimal threshold | 0.672 / 0.750 |
| API latency, 1 client (p50 / p95 / p99) | 9.5 / 13.6 / 14.3 ms |
| Batch scoring throughput | ~43,000 records/sec |

## 1. Setup (Python 3.13)

```bash
git clone https://github.com/Bharadwaj-s92/Mini-production-ML-system---Fraud-Detection.git && cd Mini-production-ML-system---Fraud-Detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/fetch_data.py                                # or put Kaggle creditcard.csv in data/
```

## 2. Reproduce everything

```bash
python -m src.data_pipeline        # split summary + leakage audit
python -m src.train                # trains baselines + LightGBM, writes artifacts/ and reports/
python -m src.bootstrap_ci         # 95% CIs on test PR-AUC
python -m src.monitoring           # PSI / KS drift report -> reports/drift.json
pytest -q                          # 12 schema / inference / fallback tests
```

Trained artifacts are committed in `artifacts/`, so serving works without retraining.

## 3. Serve (online path)

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "transactions": [{"transaction_id": "t1", "Time": 160000, "Amount": 120.5,
                    "V14": -9.2, "V17": -11.4, "V10": -5.1, "V12": -7.3}]}'
```
Missing V-features are imputed (and reported in `warnings`); unknown fields, negative
amounts, NaN/inf, wrong types and empty batches return **HTTP 422** with field-level errors.

Benchmark (with the API running in another terminal):
```bash
python -m src.serving.benchmark --n 1000 --concurrency 1 4 8
```

## 4. Batch path

```bash
python -m src.serving.predict_batch --input data/sample_unseen.csv --output reports/scored.csv
```

## 5. Docker (optional)
```bash
docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
```

## Layout
```
src/config.py            paths, features, cost assumptions
src/data_pipeline.py     load, dedupe, Hour feature, temporal split, leakage audit
src/train.py             rule + logistic baseline, LightGBM grid, threshold, export
src/evaluate.py          PR-AUC, Recall@Precision, cost, plots
src/bootstrap_ci.py      confidence intervals
src/monitoring.py        PSI + KS drift checks
src/serving/schemas.py   Pydantic contracts
src/serving/model_service.py  artifact loading, scoring, warnings, fallback
src/serving/app.py       FastAPI /health /predict /metrics
src/serving/predict_batch.py  batch CLI
src/serving/benchmark.py latency + throughput profiling
tests/test_api.py        pytest suite
```
