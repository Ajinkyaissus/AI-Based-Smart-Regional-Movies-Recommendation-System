"""Integration and unit tests for Flask API endpoints."""

import pytest
from backend.app import app, build_basic_engine


@pytest.fixture(scope="module")
def client():
    """Initialize application and return test client."""
    build_basic_engine()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_home_endpoint(client):
    """Test root endpoint /"""
    res = client.get("/")
    assert res.status_code == 200
    data = res.get_json()
    assert "CineMatch API is running!" in data.get("status", "")


def test_health_endpoint(client):
    """Test DevOps healthcheck endpoint /api/health"""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "healthy"
    assert data["ready"] is True
    assert data["movies_loaded"] > 0
    assert "uptime_seconds" in data
    assert "model_version" in data


def test_metrics_endpoint(client):
    """Test MLOps /api/metrics endpoint"""
    res = client.get("/api/metrics")
    assert res.status_code == 200
    data = res.get_json()
    assert "system" in data
    assert "ml_model" in data
    assert data["ml_model"]["catalog_size"] > 0


def test_status_endpoint(client):
    """Test /api/status backwards compatibility"""
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["ready"] is True
    assert data["movies_loaded"] > 0


def test_languages_endpoint(client):
    """Test /api/languages endpoint"""
    res = client.get("/api/languages")
    assert res.status_code == 200
    data = res.get_json()
    assert "languages" in data
    assert "All" in data["languages"]
    assert "English" in data["languages"]


def test_search_endpoint(client):
    """Test /api/search with fuzzy matching"""
    res = client.get("/api/search?q=Incept")
    assert res.status_code == 200
    data = res.get_json()
    assert "results" in data
    assert len(data["results"]) > 0
    assert any("Inception" in r["title"] for r in data["results"])


def test_recommend_endpoint_valid_movie(client):
    """Test /api/recommend with known movie"""
    res = client.get("/api/recommend?title=Interstellar")
    assert res.status_code == 200
    data = res.get_json()
    assert data["matched"] == "Interstellar"
    assert len(data["results"]) > 0
    first = data["results"][0]
    assert "title" in first
    assert "similarity" in first
    assert "rating" in first


def test_recommend_endpoint_missing_title(client):
    """Test /api/recommend without title parameter"""
    res = client.get("/api/recommend")
    assert res.status_code == 400


def test_recommend_endpoint_unknown_movie(client):
    """Test /api/recommend with non-existent movie title"""
    res = client.get("/api/recommend?title=NonExistentMovieXYZ123456")
    assert res.status_code == 404


def test_movies_endpoint_pagination(client):
    """Test /api/movies pagination and language filtering"""
    res = client.get("/api/movies?page=1&per_page=5&lang=All")
    assert res.status_code == 200
    data = res.get_json()
    assert "movies" in data
    assert len(data["movies"]) <= 5
    assert data["total"] > 0
    assert data["page"] == 1


def test_recommend_by_url_unsupported_platform(client):
    """Test /api/recommend-by-url with unsupported platform"""
    res = client.get("/api/recommend-by-url?url=https://example.com/movie/123")
    assert res.status_code == 400
