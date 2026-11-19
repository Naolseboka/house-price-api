# house-price-api

[![CI](https://github.com/Naolseboka/house-price-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Naolseboka/house-price-api/actions/workflows/ci.yml)

Predict the median house value of a California neighbourhood from census data. A scikit-learn
model is trained and evaluated against simple baselines, then served as a JSON API with FastAPI
and Docker.

> **Status:** work in progress. Each step is tracked as a GitHub issue and delivered through a
> pull request that has to pass CI.

## Roadmap

- [ ] [#1](https://github.com/Naolseboka/house-price-api/issues/1) Train and evaluate a model on the California Housing dataset
- [ ] [#2](https://github.com/Naolseboka/house-price-api/issues/2) Serve predictions with FastAPI
- [ ] [#3](https://github.com/Naolseboka/house-price-api/issues/3) Package the API as a Docker image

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
```

## License

MIT, see [LICENSE](LICENSE).
