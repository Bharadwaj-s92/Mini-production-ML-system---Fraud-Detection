"""FastAPI online scoring service.

Run:  uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.serving.model_service import ModelService
from src.serving.schemas import BatchRequest, Health, Prediction, PredictResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")

service = ModelService()
STARTED = time.time()
COUNTERS = {"requests": 0, "errors_4xx": 0, "fallback_used": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        service.load()  # model loaded ONCE at startup, not per request
    except Exception as exc:
        # Service still starts; /predict will use the fallback rule and /health reports degraded
        log.exception("Model failed to load: %s", exc)
    yield


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    COUNTERS["errors_4xx"] += 1
    errs = [{"field": ".".join(str(p) for p in e["loc"][1:]), "error": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "invalid payload", "errors": errs})


@app.get("/health", response_model=Health)
def health():
    return Health(status="ok" if service.ready else "degraded",
                  model_loaded=service.ready,
                  model_version=service.meta.get("model_version"),
                  uptime_s=round(time.time() - STARTED, 1))


@app.get("/metrics")
def metrics():
    return COUNTERS


@app.post("/predict", response_model=PredictResponse)
def predict(req: BatchRequest):
    t0 = time.perf_counter()
    COUNTERS["requests"] += 1
    records = [t.model_dump() for t in req.transactions]
    proba, flag, source, warns = service.score(records)
    if source != "model":
        COUNTERS["fallback_used"] += 1
    preds = [Prediction(transaction_id=r["transaction_id"], fraud_probability=round(float(p), 6),
                        is_fraud=bool(f), decision_source=source, warnings=w)
             for r, p, f, w in zip(records, proba, flag, warns)]
    return PredictResponse(model_version=service.meta.get("model_version", "none"),
                           threshold=service.meta.get("threshold", 0.5),
                           predictions=preds,
                           latency_ms=round((time.perf_counter() - t0) * 1000, 3))
