# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /workspace

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements.txt

COPY pyproject.toml ./
COPY configs/ configs/
COPY src/ src/
COPY tests/ tests/
COPY scripts/ scripts/
RUN python -m pip install --no-deps -e .

CMD ["sh", "-c", "python -m pytest -q && python scripts/smoke_test.py"]
