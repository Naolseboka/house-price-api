# house-price-api

[![CI](https://github.com/Naolseboka/house-price-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Naolseboka/house-price-api/actions/workflows/ci.yml)

Predict the median house value of a California neighbourhood from census data. A scikit-learn
model is trained and evaluated against simple baselines, then served as a JSON API with FastAPI
and Docker.

Built in the open: each step below was tracked as a GitHub issue and delivered through a pull
request that had to pass CI.

## Roadmap

- [x] [#1](https://github.com/Naolseboka/house-price-api/issues/1) Train and evaluate a model on the California Housing dataset
- [x] [#2](https://github.com/Naolseboka/house-price-api/issues/2) Serve predictions with FastAPI
- [x] [#3](https://github.com/Naolseboka/house-price-api/issues/3) Package the API as a Docker image

## Results

Data: the [California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
dataset, 20,640 census block groups from the 1990 US census, with 8 features such as median
income, house age, average rooms and location. The target is the block group's median house value.

Three models are compared. Each is scored with 5-fold cross-validation on the training split (80%),
the lowest cross-validated error wins, and only then is every model scored once on the held-out
test split (20%). The test set plays no part in choosing the model.

| Model | CV RMSE (train) | Test RMSE | Test MAE | Test R² |
|---|---:|---:|---:|---:|
| mean_baseline | $115,619 ± $1,283 | $114,486 | $90,607 | -0.000 |
| linear_regression | $72,053 ± $1,028 | $74,558 | $53,320 | 0.576 |
| **gradient_boosting** (selected) | $47,299 ± $543 | $46,540 | $31,106 | 0.835 |

The selected model, scikit-learn's `HistGradientBoostingRegressor` with default settings, explains
84% of the variance in house values on unseen data. Its typical error is about $31k (MAE),
roughly a third of the always-predict-the-mean baseline's. Full numbers are in
[`reports/metrics.json`](reports/metrics.json), and training is deterministic, so rerunning
reproduces them exactly.

**Limitations.** Prices are in 1990 dollars and the dataset caps values at $500,001, so the model
cannot predict above that. Predictions are for a whole block group, not an individual house.

## Train the model

```bash
python -m house_price.train
```

This downloads the dataset (cached by scikit-learn in `~/scikit_learn_data`), prints the table
above, and writes the model to `models/model.joblib` and the metrics to `reports/metrics.json`.

## Run the API

After training, start the server:

```bash
uvicorn house_price.api:app --reload
```

Interactive docs are at <http://localhost:8000/docs>. Ask for a prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/request.json
```

```json
{"median_house_value_usd": 420088, "model": "gradient_boosting"}
```

[`examples/request.json`](examples/request.json) is the dataset's first block group (Berkeley),
whose actual median value was $452,600.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check and API version |
| `GET` | `/model` | Selected model, its features and its test metrics |
| `POST` | `/predict` | Predicted median house value for one block group |

`/predict` takes the eight features as JSON, validates them (all fields required, no extra
fields, coordinates must fall within California) and returns `422` with details for bad input.
The model is loaded once at startup from `MODEL_PATH` (default `models/model.joblib`); if the file
is missing the server refuses to start rather than failing on the first request.

| Field | Meaning |
|---|---|
| `median_income` | Median household income, in $10,000s |
| `house_age` | Median house age, in years |
| `avg_rooms` | Average rooms per household |
| `avg_bedrooms` | Average bedrooms per household |
| `population` | People living in the block group |
| `avg_occupancy` | Average people per household |
| `latitude`, `longitude` | Location of the block group |

## Run with Docker

```bash
docker build -t house-price-api .
docker run --rm -p 8000:8000 house-price-api
```

The build is multi-stage: it installs the pinned dependencies, trains the model inside the build
(so the image never depends on a model file from someone's laptop), then copies only the trained
model into a slim runtime image that runs as a non-root user and has a health check. CI builds
the image on every pull request and sends it a real prediction request.

## Development

Requires Python 3.12 or newer.

```bash
git clone https://github.com/Naolseboka/house-price-api.git
cd house-price-api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt -e .

ruff check . && ruff format --check .   # lint
pytest                                  # tests
pytest -m "not dataset"                 # tests without the dataset download
```

## License

MIT, see [LICENSE](LICENSE).
