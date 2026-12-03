"""Unit tests for feature engineering and NLP preprocessing."""

import numpy as np
from mlops.feature_engineering import (
    clean_text,
    name_token,
    build_basic_tags,
    build_enriched_tags,
    compute_tfidf_matrix,
)


def test_clean_text():
    """Verify text cleaning removes punctuation while preserving languages."""
    raw = "Christopher Nolan's Inception (2010)! Special #1 movie."
    cleaned = clean_text(raw)
    assert "christopher" in cleaned
    assert "nolan" in cleaned
    assert "2010" in cleaned
    assert "!" not in cleaned
    assert "#" not in cleaned

    # Test Indic unicode preservation
    hindi_text = "दंगल (Dangal) - 2016"
    cleaned_hindi = clean_text(hindi_text)
    assert "दंगल" in cleaned_hindi
    assert "dangal" in cleaned_hindi


def test_name_token():
    """Verify name tokenization converts spaces to underscores and lowercases."""
    assert name_token("Christopher Nolan") == "christopher_nolan"
    assert name_token("  Aamir Khan  ") == "aamir_khan"
    assert name_token("") == ""


def test_build_basic_tags():
    """Verify basic tag synthesis."""
    row = {
        "title": "Interstellar",
        "original_title": "Interstellar",
        "genre_ids": [12, 878],
        "overview": "Wormhole exploration in deep space",
        "language": "English",
    }
    genre_map = {12: "Adventure", 878: "Science Fiction"}
    tags = build_basic_tags(row, genre_map)
    assert "interstellar" in tags
    assert "adventure" in tags
    assert "science" in tags
    assert "space" in tags


def test_build_enriched_tags_weighting():
    """Verify that enriched tags weight directors and genres more heavily."""
    row = {
        "id": 1,
        "title": "Tenet",
        "original_title": "Tenet",
        "genre_ids": [28],
        "overview": "Time inversion",
        "language": "English",
    }
    details_map = {
        1: {
            "directors": ["Christopher Nolan"],
            "cast": ["John David Washington"],
            "keywords": ["time travel"],
        }
    }
    genre_map = {28: "Action"}
    tags = build_enriched_tags(row, details_map, genre_map)

    # Director should appear multiple times due to weighting
    assert tags.count("christopher_nolan") == 5
    assert "john_david_washington" in tags


def test_compute_tfidf_matrix():
    """Verify TF-IDF computation and cosine matrix symmetry."""
    docs = [
        "space exploration sci-fi interstellar christopher nolan",
        "dream subconscious heist inception christopher nolan",
        "gotham city joker batman dark knight christopher nolan",
    ]
    vec, tfidf, sim = compute_tfidf_matrix(docs, max_features=100)
    assert tfidf.shape[0] == 3
    assert sim.shape == (3, 3)

    # Diagonal must be 1.0 (self similarity)
    for i in range(3):
        assert np.isclose(sim[i, i], 1.0, atol=1e-4)

    # Matrix must be symmetric
    assert np.allclose(sim, sim.T, atol=1e-4)
