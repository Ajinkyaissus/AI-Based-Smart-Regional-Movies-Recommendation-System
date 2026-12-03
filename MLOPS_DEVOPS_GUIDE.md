# 🚀 CineMatch MLOps & DevOps Pipeline Guide

This document describes the production-grade **MLOps & DevOps Pipeline** implemented for CineMatch.

---

## 🏛️ Architecture Overview

```mermaid
flowchart TD
    subgraph Data_Layer ["1. Data & Ingestion Layer"]
        A[TMDb API / Local Datasets] --> B[mlops.dataset_generator]
        B --> C[Data Validation & Schema Gate]
    end

    subgraph MLOps_Pipeline ["2. MLOps Continuous Training (CT) Pipeline"]
        C --> D[Feature Engineering & Weighting]
        D --> E[TF-IDF Vectorizer & Cosine Matrix Fit]
        E --> F[Model Evaluation & Quality Gate]
        F -->|Pass Thresholds| G[Model Registry Versioning v_*]
        F -->|Fail| H[Reject Build & Alert]
    end

    subgraph Registry ["3. Model Registry & Storage"]
        G --> I[models/registry/latest/]
        I --> J[movies.json + similarity_matrix.npz + metadata.json]
    end

    subgraph DevOps_Serving ["4. DevOps Containerization & Serving"]
        I --> K[Flask Backend Gunicorn :5000]
        K --> L[Healthcheck & Metrics /api/health /api/metrics]
        K --> M[Inference API /api/recommend]
        N[Nginx Frontend :80] -->|Reverse Proxy /api/| K
    end

    subgraph CI_CD ["5. CI/CD Automation (GitHub Actions)"]
        O[Git Push / PR] --> P[CI: Flake8 + Pytest Suite]
        Q[Schedule / Data Trigger] --> R[CT: MLOps Pipeline & Quality Gate]
        S[Merge to Master / Tag] --> T[CD: Docker Multi-Container Build & Probe]
    end
```

---

## 📦 Directory Structure

```text
├── .github/
│   └── workflows/
│       ├── ci.yml                 # Continuous Integration: Linting & Unit/Integration Tests
│       ├── mlops-pipeline.yml     # Continuous Training (CT) & Model Quality Gate
│       └── deploy.yml             # Continuous Delivery: Docker image build & health smoke test
├── mlops/                         # Core MLOps Python Package
│   ├── __init__.py
│   ├── config.py                  # Centralized config, hyperparameters, and quality thresholds
│   ├── data_validation.py         # Schema validation, missing value & duplicate anomaly checks
│   ├── dataset_generator.py       # Seed dataset generator & TMDb API batch extraction
│   ├── feature_engineering.py     # Text normalization, tokenization & weighted tag generation
│   ├── evaluate.py                # Recommender evaluation metrics (Coverage, Diversity, Coherence)
│   ├── registry.py                # Model versioning, serialization, and metadata management
│   └── pipeline.py                # Orchestrates the end-to-end continuous training lifecycle
├── tests/                         # Automated Pytest Suite (24 tests)
│   ├── test_api_endpoints.py      # Tests API routes (/api/health, /api/metrics, /api/recommend...)
│   ├── test_data_validation.py    # Schema integrity and null rate tests
│   ├── test_evaluate.py           # Metric calculation and quality gate pass/fail tests
│   ├── test_feature_engineering.py# NLP preprocessing, clean_text, and TF-IDF matrix tests
│   └── test_model_pipeline.py     # End-to-end pipeline run & registry persistence tests
├── models/
│   └── registry/                  # Versioned model artifacts (v_1.0.0, latest/)
├── Dockerfile                     # Multi-stage production Python/Gunicorn Dockerfile
├── Dockerfile.frontend            # Production Nginx Dockerfile serving UI with reverse-proxy
├── docker-compose.yml             # Orchestrates frontend + backend with healthcheck dependencies
├── nginx/
│   └── nginx.conf                 # Nginx reverse proxy configuration
├── run_pipeline.py                # Unified cross-platform developer CLI
├── run_pipeline.bat               # Windows quick-launcher
├── Makefile                       # Developer automation makefile
└── requirements-dev.txt           # Testing and linting dependencies
```

---

## 🛠️ Developer CLI & Commands

You can execute the entire pipeline or individual stages using `run_pipeline.py` or `make`:

### 1. Full-Cycle Verification (Runs Lint -> Validate -> Test -> Train -> Gate Check)
```bash
python run_pipeline.py full-cycle
# Or on Windows:
run_pipeline.bat full-cycle
# Or via make:
make full-cycle
```

### 2. Code Quality & Linting
```bash
python run_pipeline.py lint
# Or:
flake8 mlops tests
```

### 3. Automated Test Suite & Coverage
```bash
python run_pipeline.py test
# Or with coverage report:
pytest --cov=mlops --cov-report=term-missing tests/
```

### 4. Continuous Training (CT) Pipeline
```bash
# Retrain model with strict quality gate
python run_pipeline.py train --strict

# Train with specific version tag
python run_pipeline.py train --version 1.1.0 --strict
```

### 5. Standalone Model Evaluation & Gate Check
```bash
python run_pipeline.py evaluate --strict
```

---

## 🐳 Docker Multi-Container Deployment

Run the complete full-stack application (Backend Gunicorn + Frontend Nginx) with automatic health probes and volume-mounted model registry:

```bash
# Build and start services in the background
docker compose up -d --build

# View container logs
docker compose logs -f

# Check container health status
docker compose ps

# Stop containers
docker compose down
```

The application will be accessible at:
- **Frontend UI:** `http://localhost:80`
- **Backend API:** `http://localhost:5000`
- **DevOps Health Probe:** `http://localhost:5000/api/health`
- **MLOps Metrics:** `http://localhost:5000/api/metrics`

---

## 🛡️ DevOps Health & Monitoring Endpoints

### `GET /api/health`
DevOps healthcheck probe for Docker, Kubernetes, and monitoring dashboards:
```json
{
  "status": "healthy",
  "ready": true,
  "phase": "enriched",
  "movies_loaded": 16,
  "model_version": "1.0.0",
  "uptime_seconds": 12.4,
  "timestamp": "2026-11-30T10:00:00Z"
}
```

### `GET /api/metrics`
MLOps metrics endpoint exposing model feature dimensions and metadata:
```json
{
  "system": {
    "uptime_seconds": 12.4,
    "status": "operational"
  },
  "ml_model": {
    "phase": "enriched",
    "catalog_size": 16,
    "similarity_matrix_shape": [16, 16],
    "metadata": {
      "model_version": "1.0.0",
      "catalog_size": 16,
      "metrics": {
        "coverage": 0.9375,
        "avg_top_similarity": 0.0579,
        "genre_coherence": 0.9375,
        "passed_gate": true
      }
    }
  }
}
```

---

## 🔄 GitHub Actions CI/CD & CT Workflows

1. **`ci.yml`**: Triggered on pull requests and pushes. Runs code linting (Flake8) across matrix Python versions and executes 24 unit/integration tests with XML coverage reporting.
2. **`mlops-pipeline.yml`**: Continuous Training (CT) workflow triggered weekly or on dataset updates. Validates data schema, trains the model, tests against the Quality Gate, and archives registered model artifacts.
3. **`deploy.yml`**: Continuous Delivery workflow that builds backend and frontend Docker containers, starts a test container instance, probes the `/api/health` endpoint, and tests recommendation inference.
