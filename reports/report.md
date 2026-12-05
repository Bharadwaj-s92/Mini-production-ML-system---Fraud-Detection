---
title: "Design & Build a Mini Production ML System: Real-Time Credit Card Fraud Detection"
subtitle: "ML Model Engineering, Graded Assignment 1 (Option B)"
author: "Bharadwaj S | Student ID 2025EM1200268 | M.Sc. Data Science & AI, BITS Pilani Digital"
date: "5 December 2026"
---

**Code repository (public):** [https://github.com/Bharadwaj-s92/Mini-production-ML-system---Fraud-Detection](https://github.com/Bharadwaj-s92/Mini-production-ML-system---Fraud-Detection)

## Executive Summary

I built a small but complete fraud scoring system around the public ULB credit card dataset (284,807 transactions, 0.17% fraud). The emphasis was on getting the engineering right rather than chasing a leaderboard score: the data is split by time so the model never sees the future, all fitted transforms live inside one serialized scikit-learn pipeline, the decision threshold is chosen on a validation window using an explicit business cost, and the model is served through a FastAPI service that validates every payload and falls back to a simple rule if the model fails.

| What | Result |
|---|---|
| Best model | LightGBM, 653 trees, threshold 0.02 picked on validation by minimum cost |
| Test PR-AUC (52 frauds in last 15% of time) | **0.764** (95% bootstrap CI 0.649 to 0.874); rule baseline 0.712, logistic regression 0.716 |
| Test precision / recall at chosen threshold | 0.672 / 0.750 (39 of 52 frauds caught, 19 false alarms out of 42,505 genuine transactions) |
| Business cost vs best baseline | 1,395 vs 1,470 units (5% lower); 7.7x lower than logistic regression at the default 0.5 cut-off |
| API latency, single client, 1,000 requests | p50 9.5 ms, p95 13.6 ms, p99 14.3 ms, 0 errors |
| Batch throughput | about 43,000 records/sec (full test window in 0.99 s) |
| Tests | 12 pytest cases (schema, edge cases, fallback), all passing |

The honest headline is that LightGBM beats strong baselines by a consistent but modest margin, and that the test window looks different from training (it only covers evening hours). The drift monitoring in Section 5 picks this up on its own, which is exactly the kind of signal the system is meant to raise in production.

## 1. Problem Formulation, Data and Leak-Free Splitting

### 1.1 Business objective

A card issuer wants to score every card-not-present transaction in near real time and send suspicious ones to a block or step-up authentication (OTP) queue. Missing a fraud costs the transaction amount plus chargeback handling; a false alarm costs a manual review and some customer friction. I modelled this with two cost constants in `src/config.py`: **C_FN = 100** and **C_FP = 5** (a missed fraud is 20 times worse than a false alarm). These are assumptions, and the code makes them easy to change.

Formally, for each transaction *x* the model outputs *p(x) = P(fraud | x)*. The action is *flag = 1[p(x) >= t]*, and *t* is chosen to minimise *Cost(t) = 100 x FN(t) + 5 x FP(t)* on the validation window.

**Serving paradigm:** online, one request per transaction (or small micro-batches) via REST, with a batch CLI as a secondary path for back-scoring.

### 1.2 Data and feature space

- **Source:** "Credit Card Fraud Detection" (ULB Machine Learning Group, Kaggle `mlg-ulb/creditcardfraud`): two days of European card transactions from September 2013.
- **Inputs:** `V1` to `V28` (PCA components released by the bank for confidentiality), `Amount`, and `Hour`, which I derived from `Time` as (Time / 3600) mod 24. `Hour` is computed from the row's own timestamp only, so it cannot leak information.
- **Excluded:** the raw `Time` column. It is a monotonically increasing offset, so a model could memorise "which part of the two days" a transaction came from, and that would not generalise.
- **Target:** `Class` (1 = fraud).
- **Cleaning:** 1,081 exact duplicate rows were dropped before splitting, so the same transaction cannot appear in both train and test.

**Why this dataset:** it is the standard public benchmark for extreme imbalance (<1% positives, as the brief specifies), it is real rather than simulated data, and it has a time axis, which allows a proper temporal split. Its limitation is that the PCA features cannot be interpreted in business terms and there are no categorical fields. Section 4 covers how I handle this.

### 1.3 Partitioning strategy

Fraud comes in campaigns. If the data is shuffled randomly, the model sees transactions from the same campaign in training and in test, and the test score becomes optimistic. In production the model always scores *future* transactions, so I split strictly by time, with no shuffling:

| Split | Time window (s) | Rows | Frauds | Fraud rate |
|---|---|---|---|---|
| Train | 0 to 132,906 | 198,609 | 366 | 0.184% |
| Validation | 132,907 to 151,320 | 42,560 | 55 | 0.129% |
| Test | 151,321 to 172,792 | 42,557 | 52 | 0.122% |

Because the split is temporal, I did not stratify. As a result the fraud rate falls from training to test. I accept this as realistic: production prevalence also moves.

### 1.4 Leakage audit

`data_pipeline.leakage_audit()` runs inside `train.py`, and training aborts if any check fails. All five checks passed:

| Check | Result |
|---|---|
| max(train time) <= min(val time) | Pass |
| max(val time) <= min(test time) | Pass |
| No identical (features, label) rows shared by train and test | Pass |
| Target not in feature list | Pass |
| Raw `Time` not in feature list | Pass |

On top of these, the median imputer and RobustScaler sit inside a scikit-learn `Pipeline` and are fitted on training rows only. The validation, test and serving data are only ever *transformed*. The threshold and the hyperparameters are chosen on validation, and the test window is scored exactly once at the end.

## 2. Preprocessing, Baselines and Model Engineering

### 2.1 Preprocessing

The transform is a `ColumnTransformer` of median `SimpleImputer` followed by `RobustScaler`, applied to all 30 features. The dataset has no missing values, but the imputer is there because production payloads can be incomplete (Section 4.2). I chose RobustScaler because `Amount` is heavily right-skewed. Tree models do not need scaling, but keeping one pipeline for every model kept the serving code identical.

### 2.2 Baselines

1. **Dummy "always genuine":** 99.88% accuracy on test while catching zero frauds. This is why I do not report accuracy.
2. **Interpretable rule:** score = clip((-V14 - V17) / 20, 0, 1). V14 and V17 were the strongest single separators in training. This rule is also the fallback in serving.
3. **Logistic regression** with `class_weight="balanced"` and L2 regularisation (C = 0.1).

### 2.3 Main model and imbalance handling

I used LightGBM inside the same pipeline. Following the brief, I did **not** oversample. I tried two levers instead:

- **Loss weighting:** `scale_pos_weight` in {1, 10, 23.3 (the square root of the 541:1 class ratio)}.
- **Threshold tuning** on the validation cost curve.

The grid also covered learning rate {0.02, 0.05} and number of leaves {15, 31}. Early stopping on validation PR-AUC used a patience of 300 with a minimum of 100 trees. My first run with a short patience stopped at iteration 1 to 3 because the validation set has only 55 frauds, which makes PR-AUC noisy from one iteration to the next.

| lr | leaves | scale_pos_weight | Best iteration | Val PR-AUC |
|---|---|---|---|---|
| 0.02 | 31 | 1.0 | 653 | **0.874** |
| 0.02 | 15 | 1.0 | 174 | 0.869 |
| 0.05 | 31 | 1.0 | 1,143 | 0.862 |
| 0.02 | 31 | 23.3 | 1,069 | 0.856 |
| 0.02 | 15 | 10.0 | 1,996 | 0.840 |

*Selected rows; all 12 configurations are in `reports/metrics.json`.*

**Finding:** heavier loss weighting consistently *reduced* PR-AUC. Weighting inflates the predicted probabilities of the minority class and adds noise to the ranking. Because I select the threshold by cost afterwards, the imbalance is better handled at decision time than inside the loss. The final model therefore uses unweighted loss plus a cost-tuned threshold of **t = 0.02**. In contrast, the logistic baseline *needed* class weighting to converge to something useful. Its tuned threshold is 0.992, which shows how far balanced weighting shifts the probabilities.

### 2.4 Metric justification

- **PR-AUC (average precision)** is the primary metric. It focuses on the positive class, and its no-skill level equals the prevalence (0.0012), whereas ROC-AUC looks excellent for every model here (0.91 to 0.98) because it is dominated by the huge number of true negatives.
- **Recall at precision >= 0.80** answers the operational question "how much fraud can we catch if the review team insists that 4 in 5 alerts are real?"
- **Business cost** decides the threshold, which ties the model to money rather than to a generic score.
- **F1 (fraud class) and F1-macro** are reported for completeness.

### 2.5 Results on the held-out test window

| Model | PR-AUC | Recall@P>=0.8 | Precision | Recall | F1 (fraud) | FP | FN | Cost |
|---|---|---|---|---|---|---|---|---|
| Rule (V14, V17) | 0.712 | 0.712 | 0.731 | 0.731 | 0.731 | 14 | 14 | 1,470 |
| LogReg (balanced) | 0.716 | 0.731 | 0.470 | 0.750 | 0.578 | 44 | 13 | 1,520 |
| LogReg at default t = 0.5 | 0.716 | 0.731 | 0.022 | 0.885 | 0.043 | 2,020 | 6 | 10,700 |
| **LightGBM (tuned), t = 0.02** | **0.764** | **0.750** | 0.672 | 0.750 | 0.709 | 19 | 13 | **1,395** |
| LightGBM at t = 0.5 | 0.764 | 0.750 | 0.974 | 0.712 | 0.822 | 1 | 15 | 1,505 |

![Precision-recall curves on the test window. The dashed line is the no-skill level.](figures/pr_curve.png){width=60%}

![Left: LightGBM confusion matrix on test. Right: validation cost against threshold.](figures/cm_lgbm.png){width=35%} ![](figures/cost_curve.png){width=58%}

**Interpretation:**

- **The gain is real but modest.** On 1,000 bootstrap resamples of the test set, LightGBM's PR-AUC was higher than the rule's in 100% of resamples (mean gain +0.050). The individual 95% intervals are wide, though (0.65 to 0.87), because there are only 52 test frauds. I would not claim a precise number beyond that.
- **The threshold matters as much as the model.** Logistic regression at the default 0.5 cut-off raises 2,020 false alarms; the tuned threshold reduces cost by 7x.
- **Validation was optimistic.** Validation PR-AUC was 0.874 against 0.764 on test. Section 5 shows the test window covers only 18:00 to 23:59, so this gap is mainly distribution shift rather than overfitting. It is also the main argument for drift monitoring and scheduled retraining.
- **Feature importance** (share of total gain): V14 40%, V10 15%, V17 8%, V7 7%, V4 5%. This matches the features the rule uses, which is a useful sanity check.

### 2.6 Artifact serialization

| File | Contents |
|---|---|
| `artifacts/model_pipeline.joblib` (2.4 MB) | Imputer + scaler + LightGBM as one object, so serving cannot apply a different transform from training |
| `artifacts/model_meta.json` | Model version, feature order, threshold, fallback threshold, training fraud rate, hyperparameters, timestamp |
| `artifacts/reference_stats.joblib` | Per-feature decile bin edges and proportions, 0.1/99.9 percentiles, medians and a 5,000-row training sample for PSI and KS checks |

## 3. Production System Architecture and Inference

![System architecture: offline training (top) produces versioned artifacts that the online API and the batch CLI load (bottom).](figures/architecture.png){width=100%}

**Design choices:**

- **Decoupled layers.** `schemas.py` defines the contract, `model_service.py` handles loading and scoring, and `app.py` is only the HTTP layer. The API, the batch CLI and the tests all call the same `ModelService.score()`, so there is no duplicated inference logic.
- **Loaded once.** Artifacts are loaded in FastAPI's `lifespan` hook at startup. If loading fails, the service still starts, `/health` reports `"degraded"`, and requests are answered by the fallback rule instead of failing with HTTP 500.
- **Endpoints:**
  - `GET /health` returns status, model_loaded, model_version and uptime.
  - `POST /predict` accepts 1 to 1,000 transactions.
  - `GET /metrics` returns request, 4xx and fallback counters.
- **Response:** each prediction carries `transaction_id`, `fraud_probability`, `is_fraud`, `decision_source` (model or fallback_rule) and `warnings`. The response envelope also includes `model_version`, `threshold` and the server-side `latency_ms`, so every decision can be audited.
- **Schema validation (Pydantic v2):**
  - `extra="forbid"`
  - `Amount` must be between 0 and 1,000,000
  - `Time` must be >= 0
  - NaN and infinity are rejected
  - `transaction_id` is required, with 1 to 64 characters
  - The batch must contain between 1 and 1,000 items

  A custom handler returns **HTTP 422** with a field-level error list.
- **Batch path:** `predict_batch.py --input file.csv --output scored.csv` runs vectorised scoring and writes `transaction_id`, probability, flag, decision source and model version. It logs the row count, run time, records per second and the number flagged.

**Example request and response:**

```
POST /predict
{"transactions":[{"transaction_id":"t1","Time":160000,"Amount":120.5,
                  "V14":-9.2,"V17":-11.4,"V10":-5.1,"V12":-7.3}]}
-> 200 {"model_version":"fraud-lgbm-1.0.0","threshold":0.02,
        "predictions":[{"transaction_id":"t1","fraud_probability":0.807925,
        "is_fraud":true,"decision_source":"model",
        "warnings":["V1 missing - imputed with train median", ...(27)]}],
        "latency_ms":...}
```

## 4. Operational Analysis: Profiling and Robustness

### 4.1 Empirical latency and throughput

`src/serving/benchmark.py` fires 1,000 real HTTP requests (20 warm-up requests excluded) at a single uvicorn worker. Each request carries one test-window transaction. The script repeats this at concurrency 1, 4 and 8, then sends 200 micro-batches of 50 records each. All runs were on the same 4-vCPU Linux machine with client and server co-located.

| Setting | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Requests/s | Errors |
|---|---|---|---|---|---|---|
| 1 record, 1 client | 9.5 | 13.6 | 14.3 | 23.1 | 97 | 0 |
| 1 record, 4 clients | 40.6 | 63.8 | 75.2 | 98.7 | 96 | 0 |
| 1 record, 8 clients | 77.8 | 122.1 | 140.2 | 177.7 | 101 | 0 |
| 50 records/request, 1 client | 11.5 | 15.4 | 16.3 | 18.0 | 83 (about 4,100 records/s) | 0 |

![API latency percentiles by concurrency.](figures/latency.png){width=62%}

Offline scoring throughput of the core scorer, without HTTP, best of several runs:

| Batch size | 1 | 100 | 1,000 | 10,000 | 42,557 |
|---|---|---|---|---|---|
| Records/s | 125 | 10,829 | 35,716 | 43,572 | 43,120 |

**Reading the numbers:**

- **Single-request latency is well inside a typical card-authorisation budget.** About 10 ms at p50 and 14 ms at p99, against roughly 100 ms for the fraud check.
- **Throughput is flat at about 100 requests/s as concurrency grows, while latency grows linearly.** This is a single synchronous worker queueing requests, not slow model inference. The fixed per-call cost of about 8 ms (DataFrame construction plus LightGBM's per-call overhead) dominates.
- **Micro-batching is almost free.** 50 records cost only 2 ms more than 1 record, which is a 40x gain in records per second.

**Scaling plan:**

- Run several uvicorn workers (`--workers N`, one per core).
- Build the NumPy array directly instead of a DataFrame.
- If needed, export to ONNX or use LightGBM's `predict(..., num_threads=1)` to cut the fixed overhead.

### 4.2 Robustness and edge cases

Each case below is covered by a test in `tests/test_api.py`, and all 12 tests pass.

| Input condition | Behaviour |
|---|---|
| Missing or null V-features | Imputed with the training median inside the pipeline, scored by the model, and a warning such as `"V3 missing - imputed with train median"` is returned |
| Extreme outlier (Amount = 999,999, V1 = 1e6) | Scored without crashing (trees cap the influence of extreme values) and a warning that the value is outside the 99.8% training range is returned |
| NaN or infinity, negative amount, string instead of number | 422 with field-level errors |
| Unknown or extra field (possible schema drift from the client) | 422, because the schema forbids extra fields |
| Empty batch, missing `transaction_id`, more than 1,000 items | 422 |
| Model raises an exception or returns a non-finite value | Fallback rule used, `decision_source = "fallback_rule"`, and the fallback counter is incremented |
| Unseen categories | Not applicable: the dataset has no categorical inputs. In a real system I would map unseen merchant categories to an "other" bucket fitted on training data. |

## 5. Monitoring Blueprint, Drift and Fallback

### 5.1 Drift detection, implemented and tested

`src/monitoring.py` compares a live window against the training reference stored in the artifacts using two measures:

- **PSI** on the 10 training-decile bins: below 0.10 is OK, 0.10 to 0.25 is WARN, 0.25 or above is ALERT.
- **Two-sample KS** against the stored training sample (WARN if p < 0.01).

I ran it on the real test window and on a synthetic shift: Amount multiplied by 1.8 (for example, inflation or a new high-value merchant) and V14 shifted by +0.6 (for example, an upstream encoding change).

| Feature | PSI, real test window | Status | PSI, synthetic shift | Status |
|---|---|---|---|---|
| Hour | 8.53 | ALERT | 8.53 | ALERT |
| V1 | 1.01 | ALERT | 1.01 | ALERT |
| V3 | 0.75 | ALERT | 0.75 | ALERT |
| V14 | 0.08 | OK by PSI (KS WARN) | **0.38** | **ALERT** |
| Amount | 0.02 | OK by PSI (KS WARN) | **0.15** | **WARN** |

**What this shows:**

- **The monitor found a real shift without being told.** The test window contains only hours 18 to 23, so `Hour`, and several PCA components that clearly encode time-of-day behaviour (V1, V3), drift strongly. This is the likely cause of the drop from validation PR-AUC 0.87 to test 0.76. It also tells me that `Hour` should be revisited, or the model trained on several full days, before going live.
- **The synthetic shifts were caught on exactly the features I perturbed.**
- **KS is too sensitive at this sample size.** With 42,000 rows, 24 of 30 features reach p < 0.01 even when PSI is tiny. So I use PSI as the alerting trigger and keep KS as supporting evidence.

### 5.2 Operational monitoring plan

| Layer | Metric | Window | Threshold or action |
|---|---|---|---|
| System | p50/p95/p99 latency, requests/s | 1 min | Page if p99 > 100 ms for 5 min |
| System | 4xx and 5xx rate, `fallback_used` count | 5 min | Alert if 5xx > 1% or any fallback in 10 min |
| Data | PSI per feature against training reference | Hourly and daily | WARN at 0.10; ALERT at 0.25 on any top-5 important feature (V14, V10, V17, V7, V4) |
| Data | Missing-value and out-of-range warning rate | Hourly | Alert if more than 2x the 7-day baseline (usually an upstream bug) |
| Prediction | Mean score and flag rate against training prior of 0.18% | Hourly | Alert if flag rate is outside 0.5x to 3x the expected rate |
| Concept | Precision and recall on labelled outcomes (chargebacks arrive 30 to 90 days late) | Weekly | Retrain if rolling PR-AUC drops more than 0.05 below the release baseline |

**Retraining policy:**

- Scheduled monthly on a sliding window that covers full days and weeks.
- Triggered early by a sustained PSI ALERT on top features, or by a confirmed drop in PR-AUC.
- The new model goes out as a shadow deployment first, then replaces the champion only if it beats it on the latest temporal holdout.
- `model_version` in every response and log line makes rollback a one-file change.

### 5.3 Fallback and reliability

- **Model or scoring exception, or non-finite output:** the interpretable V14/V17 rule takes over. Its threshold of 0.28 was tuned on validation, it has a test PR-AUC of 0.71, and it reached 73% recall at 73% precision on test. The response is labelled `fallback_rule`, so downstream systems can choose to step up authentication rather than block.
- **Artifacts fail to load at startup:** the service still runs in "degraded" mode using the rule, and `/health` reports it so the orchestrator can alert or restart.
- **Bad input:** a clear 422 response, so the model is never fed garbage.
- **Not implemented here, recommended for production:**
  - A request timeout at the gateway that fails *open* for low amounts and *closed* (step-up OTP) for high amounts.
  - Running at least 2 replicas behind a load balancer.

## 6. Reproducibility and Repository

**Repository:** [https://github.com/Bharadwaj-s92/Mini-production-ML-system---Fraud-Detection](https://github.com/Bharadwaj-s92/Mini-production-ML-system---Fraud-Detection)

```
mini-production-ml-system/
  README.md            setup, run commands, curl examples
  requirements.txt     pinned versions (Python 3.13)
  Dockerfile           optional
  data/fetch_data.py   downloads creditcard.csv; sample_unseen.csv for the batch demo
  artifacts/           model_pipeline.joblib, model_meta.json, reference_stats.joblib
  src/  config.py  data_pipeline.py  train.py  evaluate.py  bootstrap_ci.py  monitoring.py
  src/serving/  app.py  schemas.py  model_service.py  predict_batch.py  benchmark.py
  tests/test_api.py    12 tests
  reports/             metrics.json, benchmark.json, drift.json, figures/
```

**Steps to reproduce:**

1. `pip install -r requirements.txt`
2. `python data/fetch_data.py`
3. `python -m src.train`
4. `pytest -q`
5. `uvicorn src.serving.app:app --port 8000`
6. `python -m src.serving.benchmark --n 1000`
7. `python -m src.monitoring`

A fixed random seed (42) is used throughout.

**Pinned libraries:**

| Library | Version |
|---|---|
| scikit-learn | 1.9.1 |
| LightGBM | 4.7.0 |
| FastAPI | 0.165.1 |
| Pydantic | 2.13.5 |
| uvicorn | 0.54.0 |
| pandas | 3.0.5 |
| numpy | 2.5.3 |

**Limitations and next steps:**

- The data covers only two days, so there is no weekly seasonality, and the test set has just 52 frauds, which gives wide confidence intervals.
- The PCA features prevent business-level explanations.
- The cost constants are assumptions.
- Next steps:
  - Train on a longer period with rolling-origin validation.
  - Add SHAP-based reason codes for analysts.
  - Use an amount-dependent cost, where a missed fraud costs its actual transaction amount.

## References

1. Dal Pozzolo, A., Caelen, O., Johnson, R. A., Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI. Dataset: Kaggle `mlg-ulb/creditcardfraud`.
2. Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
3. Saito, T., Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE.
4. Library documentation: scikit-learn, FastAPI, Pydantic, SciPy (`ks_2samp`).
