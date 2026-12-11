# API services (gateway, structurer, meteorologist, visualizer) — Python 3.11
FROM python:3.11-slim-bookworm

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt pyproject.toml ./
COPY wineclimate wineclimate
COPY models models
COPY services services
COPY config.py ./

RUN pip install --no-cache-dir -r requirements-docker.txt \
    && pip install --no-cache-dir -e ".[services,llm]"

COPY . .

ENV PYTHONPATH=/app
