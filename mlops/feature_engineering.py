"""Feature engineering and text preprocessing for the recommendation engine.
"""

import re
from typing import Dict, List, Any
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from mlops.config import (
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    DIRECTOR_WEIGHT,
    CAST_WEIGHT,
    GENRE_WEIGHT,
    KEYWORDS_WEIGHT,
    TITLE_WEIGHT,
)


def clean_text(text: Any) -> str:
    """Sanitize and normalize text with unicode language preservation."""
    if text is None or not str(text).strip():
        return ""
    text = str(text).lower()
    # Retain English letters, numbers, and Devanagari / Kannada unicode scripts
    text = re.sub(r"[^a-zA-Z0-9\u0900-\u097F\u0C80-\u0CFF ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def name_token(name: str) -> str:
    """Normalize cast and director names into single tokens (e.g., Christopher_Nolan)."""
    if not name:
        return ""
    return str(name).strip().lower().replace(" ", "_")


def build_basic_tags(row: Dict[str, Any], genre_map: Dict[int, str]) -> str:
    """Generate fast content tags from Title + Genres + Overview."""
    title = clean_text(row.get("title", ""))
    orig = clean_text(row.get("original_title", ""))
    genre_ids = row.get("genre_ids", [])
    if isinstance(genre_ids, str):
        # Handle stringified list if loaded from CSV
        try:
            import ast
            genre_ids = ast.literal_eval(genre_ids)
        except Exception:
            genre_ids = []

    genres = " ".join([clean_text(genre_map.get(gid, "")) for gid in genre_ids if gid in genre_map])
    overview = clean_text(row.get("overview", ""))
    lang = clean_text(row.get("language", ""))

    return f"{title} {title} {orig} {genres} {genres} {overview} {lang}".strip()


def build_enriched_tags(
    row: Dict[str, Any],
    details_map: Dict[int, Dict[str, List[str]]],
    genre_map: Dict[int, str],
) -> str:
    """Generate priority-weighted tags incorporating Directors, Cast, Genres, and Keywords."""
    mid = row.get("id")
    det = details_map.get(mid, {"directors": [], "cast": [], "keywords": []})

    title_str = " ".join([clean_text(row.get("title", ""))] * TITLE_WEIGHT)
    orig_str = " ".join([clean_text(row.get("original_title", ""))] * 2)
    directors_str = " ".join([name_token(d) for d in det.get("directors", [])] * DIRECTOR_WEIGHT)

    genre_ids = row.get("genre_ids", [])
    if isinstance(genre_ids, str):
        try:
            import ast
            genre_ids = ast.literal_eval(genre_ids)
        except Exception:
            genre_ids = []

    genres_str = " ".join([name_token(genre_map.get(g, "")) for g in genre_ids if genre_map.get(g)] * GENRE_WEIGHT)
    cast_str = " ".join([name_token(c) for c in det.get("cast", [])[:5]] * CAST_WEIGHT)
    kw_str = " ".join([name_token(k) for k in det.get("keywords", [])[:10]] * KEYWORDS_WEIGHT)
    overview_str = clean_text(row.get("overview", ""))
    lang_str = clean_text(row.get("language", ""))

    tags = f"{title_str} {orig_str} {directors_str} {genres_str} {cast_str} {kw_str} {overview_str} {lang_str}".strip()
    return tags


def compute_tfidf_matrix(
    tags_list: List[str],
    max_features: int = TFIDF_MAX_FEATURES,
    ngram_range: tuple = TFIDF_NGRAM_RANGE,
):
    """Compute TF-IDF Vectorizer and pairwise Cosine Similarity matrix."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        ngram_range=ngram_range,
    )
    tfidf_matrix = vectorizer.fit_transform(tags_list)
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return vectorizer, tfidf_matrix, np.asarray(sim_matrix, dtype=np.float32)
