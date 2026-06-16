"""Pydantic request/response models for the serving API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Feature payload for a single customer."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "tenure_months": 5,
                "monthly_charges": 89.9,
                "total_charges": 430.0,
                "num_support_tickets": 3,
                "contract": "Month-to-month",
                "payment_method": "Electronic check",
                "internet_service": "Fiber optic",
                "has_dependents": "No",
            }
        }
    )

    tenure_months: int = Field(ge=0, le=120)
    monthly_charges: float = Field(ge=0)
    total_charges: float = Field(ge=0)
    num_support_tickets: int = Field(ge=0)
    contract: str
    payment_method: str
    internet_service: str
    has_dependents: str


class Prediction(BaseModel):
    churn_probability: float
    churn_label: int
    threshold: float


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerFeatures]


class BatchPredictionResponse(BaseModel):
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


class ModelInfo(BaseModel):
    trained_at: str | None = None
    package_version: str | None = None
    best_iteration: int | None = None
    threshold: float
    metrics: dict
    numeric_features: list[str]
    categorical_features: list[str]
