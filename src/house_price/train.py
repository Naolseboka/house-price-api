"""Train and evaluate a house-value model on the California Housing dataset.

Every candidate model is scored with 5-fold cross-validation on the training split, the one with
the lowest cross-validated RMSE is selected, and all candidates are then scored once on a held-out
test split, so the reported test numbers play no part in choosing the model.

Usage:
    python -m house_price.train [--model-path PATH] [--metrics-path PATH]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.base import RegressorMixin, clone
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Column order the model is trained on, and must be given at prediction time.
FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
# The target is the median house value of a block group, in units of $100,000 (1990 dollars).
TARGET_UNIT_USD = 100_000
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

DEFAULT_MODEL_PATH = Path("models/model.joblib")
DEFAULT_METRICS_PATH = Path("reports/metrics.json")


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the California Housing dataset (downloaded and cached by scikit-learn)."""
    X, y = fetch_california_housing(return_X_y=True, as_frame=True)
    return X[FEATURES], y


def candidate_models() -> dict[str, RegressorMixin]:
    """Models to compare: a trivial baseline, a linear model and gradient-boosted trees."""
    return {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "gradient_boosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def regression_metrics(y_true: pd.Series, y_pred: Any) -> dict[str, float]:
    """RMSE, MAE (both in target units) and R² for one set of predictions."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_and_evaluate(
    X: pd.DataFrame, y: pd.Series, cv_folds: int = CV_FOLDS
) -> tuple[RegressorMixin, dict[str, Any]]:
    """Select a model by cross-validation, then report every candidate on the test split.

    Returns the selected model, fitted on the training split, and a JSON-serialisable report.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    results: dict[str, dict[str, float]] = {}
    fitted: dict[str, RegressorMixin] = {}
    for name, model in candidate_models().items():
        cv_rmse = -cross_val_score(
            clone(model), X_train, y_train, cv=cv_folds, scoring="neg_root_mean_squared_error"
        )
        model.fit(X_train, y_train)
        fitted[name] = model
        test_metrics = regression_metrics(y_test, model.predict(X_test))
        results[name] = {
            "cv_rmse_mean": float(cv_rmse.mean()),
            "cv_rmse_std": float(cv_rmse.std()),
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }

    selected = min(results, key=lambda name: results[name]["cv_rmse_mean"])
    report = {
        "dataset": "California Housing (scikit-learn), 1990 US census block groups",
        "target": "median house value, in units of $100,000",
        "features": FEATURES,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "cv_folds": cv_folds,
        "random_state": RANDOM_STATE,
        "selected_model": selected,
        "models": results,
        "scikit_learn_version": sklearn.__version__,
    }
    return fitted[selected], report


def save_model(model: RegressorMixin, report: dict[str, Any], path: Path) -> None:
    """Save the fitted model together with its feature order and evaluation report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "report": report}, path)


def load_model(path: Path) -> dict[str, Any]:
    """Load an artifact written by `save_model`."""
    return joblib.load(path)


def format_report(report: dict[str, Any]) -> str:
    """Render the report as a Markdown table, with errors converted to dollars."""

    def usd(value: float) -> str:
        return f"${value * TARGET_UNIT_USD:,.0f}"

    lines = [
        "| Model | CV RMSE (train) | Test RMSE | Test MAE | Test R² |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in report["models"].items():
        label = f"**{name}** (selected)" if name == report["selected_model"] else name
        lines.append(
            f"| {label} | {usd(m['cv_rmse_mean'])} ± {usd(m['cv_rmse_std'])} "
            f"| {usd(m['test_rmse'])} | {usd(m['test_mae'])} | {m['test_r2']:.3f} |"
        )
    lines.append("")
    lines.append(
        f"{report['n_train']:,} training rows, {report['n_test']:,} test rows, "
        f"{report['cv_folds']}-fold CV, scikit-learn {report['scikit_learn_version']}."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    args = parser.parse_args(argv)

    X, y = load_data()
    model, report = train_and_evaluate(X, y)

    save_model(model, report, args.model_path)
    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_path.write_text(json.dumps(report, indent=2) + "\n")

    print(format_report(report))
    print(f"\nModel saved to {args.model_path}, metrics to {args.metrics_path}")


if __name__ == "__main__":
    main()
