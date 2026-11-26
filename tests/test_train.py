import json

import numpy as np
import pytest

from house_price import train


def test_report_covers_every_candidate(synthetic_data):
    X, y = synthetic_data
    _, report = train.train_and_evaluate(X, y, cv_folds=3)

    assert set(report["models"]) == set(train.candidate_models())
    assert report["n_train"] + report["n_test"] == len(X)
    for metrics in report["models"].values():
        assert set(metrics) == {
            "cv_rmse_mean",
            "cv_rmse_std",
            "test_rmse",
            "test_mae",
            "test_r2",
        }
    json.dumps(report)  # must be serialisable


def test_selects_model_with_lowest_cv_error(synthetic_data):
    X, y = synthetic_data
    _, report = train.train_and_evaluate(X, y, cv_folds=3)

    cv = {name: m["cv_rmse_mean"] for name, m in report["models"].items()}
    assert report["selected_model"] == min(cv, key=cv.get)
    assert report["selected_model"] != "mean_baseline"


def test_saved_model_round_trips(synthetic_data, tmp_path):
    X, y = synthetic_data
    model, report = train.train_and_evaluate(X, y, cv_folds=3)
    path = tmp_path / "nested" / "model.joblib"

    train.save_model(model, report, path)
    artifact = train.load_model(path)

    assert artifact["features"] == train.FEATURES
    assert artifact["report"] == report
    np.testing.assert_allclose(artifact["model"].predict(X), model.predict(X))


def test_main_writes_model_and_metrics(synthetic_data, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "load_data", lambda: synthetic_data)
    model_path, metrics_path = tmp_path / "model.joblib", tmp_path / "metrics.json"

    train.main(["--model-path", str(model_path), "--metrics-path", str(metrics_path)])

    assert model_path.exists()
    assert json.loads(metrics_path.read_text())["selected_model"]
    assert "| Model |" in capsys.readouterr().out


@pytest.mark.dataset
def test_real_dataset_model_clearly_beats_baselines():
    X, y = train.load_data()
    assert X.shape == (20640, 8)

    _, report = train.train_and_evaluate(X, y)
    models = report["models"]
    selected = models[report["selected_model"]]

    assert selected["test_r2"] > 0.8
    assert selected["test_rmse"] < 0.7 * models["linear_regression"]["test_rmse"]
