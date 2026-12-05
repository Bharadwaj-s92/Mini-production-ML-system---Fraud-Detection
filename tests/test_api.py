"""Schema + inference integrity tests.  Run: pytest -q"""
import math

import pytest
from fastapi.testclient import TestClient

from src.serving import app as app_module
from src.serving.app import app


def txn(**over):
    base = {"transaction_id": "t1", "Time": 3600.0, "Amount": 49.99}
    base.update({f"V{i}": 0.0 for i in range(1, 29)})
    base.update(over)
    return base


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_valid_prediction(client):
    r = client.post("/predict", json={"transactions": [txn()]})
    assert r.status_code == 200
    p = r.json()["predictions"][0]
    assert 0.0 <= p["fraud_probability"] <= 1.0 and p["decision_source"] == "model"


def test_obvious_fraud_pattern_scores_higher(client):
    legit = client.post("/predict", json={"transactions": [txn()]}).json()["predictions"][0]
    fraud = client.post("/predict", json={"transactions": [txn(V14=-12.0, V17=-15.0, V12=-10.0, V10=-8.0)]}).json()["predictions"][0]
    assert fraud["fraud_probability"] > legit["fraud_probability"]


@pytest.mark.parametrize("bad", [
    {"transactions": []},                                   # empty batch
    {"transactions": [txn(Amount=-5)]},                     # negative amount
    {"transactions": [txn(Amount="abc")]},                  # wrong type
    {"transactions": [txn(unknown_field=1)]},               # unexpected field
    {"transactions": [{"Time": 1, "Amount": 1}]},           # missing id
])
def test_malformed_payloads_rejected(client, bad):
    r = client.post("/predict", json=bad)
    assert r.status_code == 422 and r.json()["detail"] == "invalid payload"


def test_nan_rejected(client):
    body = '{"transactions":[{"transaction_id":"x","Time":1,"Amount":NaN}]}'
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_missing_features_imputed_with_warning(client):
    t = txn(); del t["V3"]; t["V7"] = None
    p = client.post("/predict", json={"transactions": [t]}).json()["predictions"][0]
    assert p["decision_source"] == "model"
    assert any("V3 missing" in w for w in p["warnings"])


def test_extreme_outlier_flagged_not_crashing(client):
    p = client.post("/predict", json={"transactions": [txn(Amount=999_999, V1=1e6)]}).json()["predictions"][0]
    assert math.isfinite(p["fraud_probability"])
    assert any("outside" in w for w in p["warnings"])


def test_fallback_when_model_broken(client, monkeypatch):
    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("boom")
    monkeypatch.setattr(app_module.service, "model", Broken())
    p = client.post("/predict", json={"transactions": [txn(V14=-12, V17=-15)]}).json()["predictions"][0]
    assert p["decision_source"] == "fallback_rule" and p["is_fraud"] is True
