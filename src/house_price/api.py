"""JSON API that serves house-value predictions from the trained model.

Run locally with:
    uvicorn house_price.api:app --reload

The model is read from the path in the MODEL_PATH environment variable, or from
models/model.joblib by default. Create it first with `python -m house_price.train`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from house_price import __version__
from house_price.train import DEFAULT_MODEL_PATH, FEATURES, TARGET_UNIT_USD, load_model

# Request field name -> dataset column the model was trained on, in training order.
FIELD_TO_FEATURE = {
    "median_income": "MedInc",
    "house_age": "HouseAge",
    "avg_rooms": "AveRooms",
    "avg_bedrooms": "AveBedrms",
    "population": "Population",
    "avg_occupancy": "AveOccup",
    "latitude": "Latitude",
    "longitude": "Longitude",
}

EXAMPLE_REQUEST = {
    "median_income": 8.3252,
    "house_age": 41,
    "avg_rooms": 6.98,
    "avg_bedrooms": 1.02,
    "population": 322,
    "avg_occupancy": 2.56,
    "latitude": 37.88,
    "longitude": -122.23,
}


class BlockGroup(BaseModel):
    """A census block group (a neighbourhood of typically 600 to 3,000 people)."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_REQUEST]})

    median_income: float = Field(gt=0, description="Median household income, in $10,000s")
    house_age: float = Field(ge=0, description="Median house age, in years")
    avg_rooms: float = Field(gt=0, description="Average number of rooms per household")
    avg_bedrooms: float = Field(gt=0, description="Average number of bedrooms per household")
    population: float = Field(ge=0, description="Number of people living in the block group")
    avg_occupancy: float = Field(gt=0, description="Average number of people per household")
    latitude: float = Field(ge=32, le=42.5, description="Latitude, within California")
    longitude: float = Field(ge=-125, le=-114, description="Longitude, within California")

    def to_frame(self) -> pd.DataFrame:
        row = {FIELD_TO_FEATURE[field]: value for field, value in self.model_dump().items()}
        return pd.DataFrame([row], columns=FEATURES)


class Prediction(BaseModel):
    median_house_value_usd: int = Field(
        description="Predicted median house value of the block group, in 1990 US dollars"
    )
    model: str = Field(description="Name of the model that made the prediction")


class Health(BaseModel):
    status: str
    version: str


class ModelInfo(BaseModel):
    name: str
    features: list[str]
    test_metrics: dict[str, float]
    trained_on: str
    scikit_learn_version: str


def create_app(model_path: Path | None = None) -> FastAPI:
    """Build the app. The model is loaded once at startup; a missing file fails fast."""
    path = model_path or Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not path.is_file():
            raise RuntimeError(
                f"Model file {path} not found. Train one with `python -m house_price.train` "
                "or point MODEL_PATH at an existing file."
            )
        app.state.artifact = load_model(path)
        yield

    app = FastAPI(
        title="House Price API",
        version=__version__,
        description="Predict California median house values (1990 census) with scikit-learn.",
        lifespan=lifespan,
    )

    def artifact(request: Request) -> dict[str, Any]:
        return request.app.state.artifact

    @app.get("/health", response_model=Health)
    def health() -> Health:
        return Health(status="ok", version=__version__)

    @app.get("/model", response_model=ModelInfo)
    def model_info(request: Request) -> ModelInfo:
        report = artifact(request)["report"]
        name = report["selected_model"]
        test = {
            k.removeprefix("test_"): v
            for k, v in report["models"][name].items()
            if k.startswith("test_")
        }
        return ModelInfo(
            name=name,
            features=artifact(request)["features"],
            test_metrics=test,
            trained_on=report["dataset"],
            scikit_learn_version=report["scikit_learn_version"],
        )

    @app.post("/predict", response_model=Prediction)
    def predict(block_group: BlockGroup, request: Request) -> Prediction:
        art = artifact(request)
        value = float(art["model"].predict(block_group.to_frame())[0])
        return Prediction(
            median_house_value_usd=round(value * TARGET_UNIT_USD),
            model=art["report"]["selected_model"],
        )

    return app


app = create_app()
