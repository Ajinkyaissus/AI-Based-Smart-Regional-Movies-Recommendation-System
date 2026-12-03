"""MLOps Configuration Module.
Centralizes paths, hyperparameters, weights, and quality gate thresholds.
"""

import os
from pathlib import Path

# Project Roots
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REGISTRY_DIR = MODELS_DIR / "registry"
LATEST_MODEL_DIR = REGISTRY_DIR / "latest"

# TMDb API Defaults
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "8878878698d6b72276c83cdea3ba0758")
TMDB_BASE_URL = "https://api.tmdb.org/3"

# Languages supported
SUPPORTED_LANGUAGES = [
    {"code": "en", "name": "English", "pages": 15},
    {"code": "hi", "name": "Hindi", "pages": 10},
    {"code": "mr", "name": "Marathi", "pages": 5},
    {"code": "kn", "name": "Kannada", "pages": 5},
]

# TF-IDF & Recommendation Model Hyperparameters
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
DIRECTOR_WEIGHT = 5
CAST_WEIGHT = 2
GENRE_WEIGHT = 3
KEYWORDS_WEIGHT = 2
TITLE_WEIGHT = 3

# Quality Gate Thresholds for Automated CI/CD
QUALITY_GATE_MIN_MOVIES = 10
QUALITY_GATE_MIN_COVERAGE = 0.70  # At least 70% of catalog reachable in top recommendations
QUALITY_GATE_MIN_AVG_SIMILARITY = 0.02  # Threshold suitable for multi-lingual text cosine similarity
QUALITY_GATE_MAX_NULL_RATE = 0.15  # Maximum allowable missing values in critical fields

# Server Defaults
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5000
