# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /workspace

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt requirements.lock ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --require-hashes --only-binary :all: -c requirements.txt -r requirements.lock

COPY pyproject.toml ./
COPY configs/ configs/
COPY src/ src/
COPY tests/ tests/
COPY scripts/ scripts/
RUN python -m pip install --no-index --no-deps --no-build-isolation -e . \
    && python -m pip check \
    && useradd --create-home runner \
    && mkdir -p experiments/raw \
    && chown runner experiments/raw
USER runner

CMD ["sh", "-c", "python -m pytest -q -p no:cacheprovider && python scripts/smoke_test.py"]
