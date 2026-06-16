"""Integration tests for the FastAPI serving layer."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

VALID_CUSTOMER = {
    "tenure_months": 3,
    "monthly_charges": 92.5,
    "total_charges": 280.0,
    "num_support_tickets": 3,
    "contract": "Month-to-month",
    "payment_method": "Electronic check",
    "internet_service": "Fiber optic",
    "has_dependents": "No",
}


@pytest.fixture
def client(trained_bundle):
    # Ensure the API loads the freshly trained bundle from disk.
    from churn.api.main import app
    from churn.models import predict as predict_mod

    predict_mod.load_bundle.cache_clear()
    with TestClient(app) as test_client:
        yield test_client


def test_root(client):
    assert client.get("/").status_code == 200


def test_health_reports_model_loaded(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_single(client):
    resp = client.post("/predict", json=VALID_CUSTOMER)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_label"] in (0, 1)


def test_predict_batch(client):
    resp = client.post("/predict/batch", json={"customers": [VALID_CUSTOMER, VALID_CUSTOMER]})
    assert resp.status_code == 200
    assert len(resp.json()["predictions"]) == 2


def test_model_info(client):
    body = client.get("/model/info").json()
    assert "metrics" in body
    assert body["numeric_features"]


def test_validation_rejects_negative_tenure(client):
    bad = {**VALID_CUSTOMER, "tenure_months": -5}
    assert client.post("/predict", json=bad).status_code == 422


def test_empty_batch_rejected(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
