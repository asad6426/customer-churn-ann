import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app, model  # noqa: E402
from predictor import MODEL_PATH, encode, validate  # noqa: E402

CUSTOMER = {
    "CreditScore": 650, "Geography": "France", "Gender": "Female", "Age": 42,
    "Tenure": 5, "Balance": 75000, "NumOfProducts": 2, "HasCrCard": 1,
    "IsActiveMember": 1, "EstimatedSalary": 100000,
}


@pytest.fixture
def client():
    return app.test_client()


def test_numpy_model_matches_keras():
    reference = json.loads(MODEL_PATH.read_text())["reference"]
    np.testing.assert_allclose(
        model.probabilities(reference["inputs"]), reference["probabilities"], atol=1e-5)


def test_encoding_order():
    assert encode(validate(CUSTOMER)) == [650, 0, 42, 5, 75000, 2, 1, 1, 100000, 1, 0, 0]


def test_home_and_health(client):
    assert client.get("/").status_code == 200
    assert client.get("/health").get_json() == {"status": "ok"}


def test_api_prediction(client):
    body = client.post("/api/predict", json=CUSTOMER).get_json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn"] == (body["churn_probability"] >= body["threshold"])


def test_form_shows_result_and_keeps_values(client):
    response = client.post("/predict", data=CUSTOMER)
    assert response.status_code == 200
    assert b"PREDICTION COMPLETE" in response.data
    assert b'value="650"' in response.data
    assert b'<option value="France" selected>' in response.data


@pytest.mark.parametrize("field, value", [
    ("Age", 500), ("Age", "abc"), ("Age", ""), ("Age", None), ("Age", 30.5), ("Age", [1]),
    ("Balance", "nan"), ("Balance", "inf"), ("Balance", -1), ("Balance", 10**400),
    ("Geography", "Mars"), ("Gender", "x"), ("HasCrCard", 2),
])
def test_bad_values_are_rejected(client, field, value):
    response = client.post("/api/predict", json={**CUSTOMER, field: value})
    assert response.status_code == 400
    assert field in response.get_json()["error"]


@pytest.mark.parametrize("body", ["not json", "[]", ""])
def test_api_needs_a_json_object(client, body):
    response = client.post("/api/predict", data=body, content_type="application/json")
    assert response.status_code == 400
