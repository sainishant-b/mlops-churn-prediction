"""FastAPI application exposing the churn model.

Endpoints:
    GET  /            service metadata
    GET  /health      liveness + model-loaded flag
    GET  /model/info  metrics and training metadata
    POST /predict     score a single customer
    POST /predict/batch  score many customers
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from churn import __version__
from churn.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    ModelInfo,
    Prediction,
)
from churn.config import get_settings
from churn.models.predict import ModelNotFoundError, load_bundle, predict

settings = get_settings()
_state: dict = {"bundle": None}


def _try_load() -> None:
    try:
        _state["bundle"] = load_bundle()
    except ModelNotFoundError:
        _state["bundle"] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    _try_load()  # load at startup; stay up even if no model yet
    yield
    _state["bundle"] = None


app = FastAPI(title=settings.api.title, version=settings.api.version, lifespan=lifespan)


def _require_bundle() -> dict:
    if _state["bundle"] is None:
        _try_load()
    if _state["bundle"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train one with `python -m churn.models.train`.",
        )
    return _state["bundle"]


def _score(customers: list[CustomerFeatures]) -> list[Prediction]:
    bundle = _require_bundle()
    records = [c.model_dump() for c in customers]
    proba, labels = predict(records, bundle)
    threshold = bundle.get("threshold", 0.5)
    return [
        Prediction(
            churn_probability=round(float(p), 6), churn_label=int(label), threshold=threshold
        )
        for p, label in zip(proba, labels, strict=False)
    ]


@app.get("/")
def root() -> dict:
    return {"service": settings.api.title, "version": settings.api.version, "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=_state["bundle"] is not None,
        version=__version__,
    )


@app.get("/model/info", response_model=ModelInfo)
def model_info() -> ModelInfo:
    bundle = _require_bundle()
    return ModelInfo(
        trained_at=bundle.get("trained_at"),
        package_version=bundle.get("package_version"),
        best_iteration=bundle.get("best_iteration"),
        threshold=bundle.get("threshold", 0.5),
        metrics=bundle.get("metrics", {}),
        numeric_features=bundle.get("numeric", []),
        categorical_features=bundle.get("categorical", []),
    )


@app.post("/predict", response_model=Prediction)
def predict_one(customer: CustomerFeatures) -> Prediction:
    return _score([customer])[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    if not request.customers:
        raise HTTPException(status_code=422, detail="`customers` must be non-empty.")
    return BatchPredictionResponse(predictions=_score(request.customers))
