import pandas as pd
import pytest
from fastapi.testclient import TestClient

from house_price import train
from house_price.api import EXAMPLE_REQUEST, FIELD_TO_FEATURE, create_app


@pytest.fixture
def model_path(synthetic_data, tmp_path):
    X, y = synthetic_data
    model, report = train.train_and_evaluate(X, y, cv_folds=3)
    path = tmp_path / "model.joblib"
    train.save_model(model, report, path)
    return path


@pytest.fixture
def client(model_path):
    with TestClient(create_app(model_path)) as client:
        yield client


def test_field_mapping_matches_training_columns():
    assert list(FIELD_TO_FEATURE.values()) == train.FEATURES


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_info_reports_selected_model(client, model_path):
    report = train.load_model(model_path)["report"]

    body = client.get("/model").json()

    assert body["name"] == report["selected_model"]
    assert body["features"] == train.FEATURES
    assert set(body["test_metrics"]) == {"rmse", "mae", "r2"}


def test_predict_matches_model_output(client, model_path):
    model = train.load_model(model_path)["model"]
    row = pd.DataFrame([{FIELD_TO_FEATURE[k]: v for k, v in EXAMPLE_REQUEST.items()}])
    expected = round(float(model.predict(row[train.FEATURES])[0]) * train.TARGET_UNIT_USD)

    response = client.post("/predict", json=EXAMPLE_REQUEST)

    assert response.status_code == 200
    assert response.json()["median_house_value_usd"] == expected


@pytest.mark.parametrize(
    "change",
    [
        {"latitude": 51.5},  # outside California
        {"median_income": -1},
        {"avg_rooms": "many"},
        {"unexpected_field": 1},
    ],
)
def test_predict_rejects_invalid_input(client, change):
    response = client.post("/predict", json={**EXAMPLE_REQUEST, **change})
    assert response.status_code == 422


def test_predict_rejects_missing_field(client):
    body = {k: v for k, v in EXAMPLE_REQUEST.items() if k != "latitude"}
    assert client.post("/predict", json=body).status_code == 422


def test_startup_fails_clearly_without_model(tmp_path):
    with (
        pytest.raises(RuntimeError, match="python -m house_price.train"),
        TestClient(create_app(tmp_path / "missing.joblib")),
    ):
        pass
