# syntax=docker/dockerfile:1

# ---- base: pinned runtime dependencies and the house_price package ----
FROM python:3.14-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md LICENSE /tmp/pkg/
COPY src /tmp/pkg/src
RUN pip install --no-deps /tmp/pkg && rm -rf /tmp/pkg

# ---- train: download the dataset and fit the model at build time ----
FROM base AS train
RUN python -m house_price.train \
    --model-path /app/models/model.joblib \
    --metrics-path /app/reports/metrics.json

# ---- runtime: the API and the trained model, running as a non-root user ----
FROM base AS runtime

RUN useradd --create-home --uid 10001 app
COPY --from=train /app/models/model.joblib /app/models/model.joblib
USER app

ENV MODEL_PATH=/app/models/model.joblib
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["uvicorn", "house_price.api:app", "--host", "0.0.0.0", "--port", "8000"]
