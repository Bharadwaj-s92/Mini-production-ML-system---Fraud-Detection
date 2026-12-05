"""Pydantic request/response contracts for the fraud scoring API."""
import math
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

V_FIELDS = [f"V{i}" for i in range(1, 29)]


class Transaction(BaseModel):
    # extra="forbid": unknown fields are rejected (catches client typos / schema drift)
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(..., min_length=1, max_length=64)
    Time: float = Field(..., ge=0, description="Seconds since start of the observation window")
    Amount: float = Field(..., ge=0, le=1_000_000)
    # V1..V28 are PCA components. Optional -> a missing value is imputed by the
    # pipeline's train-fitted median instead of failing the request.
    V1: Optional[float] = None; V2: Optional[float] = None; V3: Optional[float] = None
    V4: Optional[float] = None; V5: Optional[float] = None; V6: Optional[float] = None
    V7: Optional[float] = None; V8: Optional[float] = None; V9: Optional[float] = None
    V10: Optional[float] = None; V11: Optional[float] = None; V12: Optional[float] = None
    V13: Optional[float] = None; V14: Optional[float] = None; V15: Optional[float] = None
    V16: Optional[float] = None; V17: Optional[float] = None; V18: Optional[float] = None
    V19: Optional[float] = None; V20: Optional[float] = None; V21: Optional[float] = None
    V22: Optional[float] = None; V23: Optional[float] = None; V24: Optional[float] = None
    V25: Optional[float] = None; V26: Optional[float] = None; V27: Optional[float] = None
    V28: Optional[float] = None

    @field_validator("Time", "Amount", *V_FIELDS)
    @classmethod
    def finite(cls, v):
        if v is not None and not math.isfinite(v):
            raise ValueError("must be a finite number (NaN/inf not allowed)")
        return v


class BatchRequest(BaseModel):
    transactions: List[Transaction] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    decision_source: str  # "model" or "fallback_rule"
    warnings: List[str] = []


class PredictResponse(BaseModel):
    model_version: str
    threshold: float
    predictions: List[Prediction]
    latency_ms: float


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str]
    uptime_s: float
