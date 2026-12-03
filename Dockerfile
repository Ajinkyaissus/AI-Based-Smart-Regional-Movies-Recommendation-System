# ============================================================
# CineMatch AI Backend — Production Dockerfile
# ============================================================
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=5000

WORKDIR /app

# Install curl for container health check
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY backend/requirements.txt requirements.txt
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && pip install gunicorn pytest

# Copy application and MLOps modules
COPY mlops/ /app/mlops/
COPY backend/ /app/backend/
COPY data/ /app/data/
COPY models/ /app/models/
COPY run_pipeline.py /app/run_pipeline.py
COPY pytest.ini /app/pytest.ini
COPY .flake8 /app/.flake8

# Expose backend service port
EXPOSE 5000

# Docker healthcheck probe using the DevOps /api/health endpoint
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:5000/api/health || exit 1

# Start using Gunicorn with 2 workers for production concurrency
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "backend.app:app"]
