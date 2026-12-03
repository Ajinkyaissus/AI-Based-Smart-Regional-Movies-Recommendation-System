"""End-to-End MLOps Continuous Training (CT) Pipeline.
Orchestrates data extraction, schema validation, feature engineering,
model training, evaluation, quality gating, and registry versioning.
"""

import sys
import time
import argparse
from typing import Dict, Any, Optional
import pandas as pd

from mlops.config import (
    DATA_DIR,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
)
from mlops.data_validation import validate_dataframe
from mlops.dataset_generator import (
    ensure_seed_dataset_file,
    get_seed_dataset,
    fetch_tmdb_movies,
    GENRE_MAP_DEFAULT,
)
from mlops.feature_engineering import (
    build_enriched_tags,
    compute_tfidf_matrix,
)
from mlops.evaluate import evaluate_recommender
from mlops.registry import ModelRegistry


def run_pipeline(
    version: Optional[str] = None,
    source: str = "auto",
    strict_gate: bool = False,
) -> Dict[str, Any]:
    """Execute the full ML pipeline.

    Args:
        version: Model version tag (e.g. 1.0.0). Defaults to timestamp.
        source: 'auto', 'csv', 'tmdb', or 'seed'.
        strict_gate: If True, raise error if quality gate fails.
    """
    version = version or time.strftime("%Y%m%d%H%M%S")
    print("\n==========================================")
    print(f" CineMatch MLOps Training Pipeline (v_{version})")
    print("==========================================")

    # ----------------------------------------------------
    # Stage 1: Data Ingestion
    # ----------------------------------------------------
    print("\n[Stage 1/5] Ingesting dataset...")
    df = None
    csv_path = DATA_DIR / "sample_movies.csv"

    if source in ("auto", "csv") and csv_path.exists():
        try:
            print(f"  Loading cached dataset from {csv_path}...")
            df = pd.read_csv(csv_path)
            # Reconstruct list types if stored as strings
            import ast
            for col in ["genre_ids", "cast", "keywords"]:
                if col in df.columns:
                    df[col] = df[col].apply(
                        lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else (x if isinstance(x, list) else [])
                    )
        except Exception as e:
            print(f"  Warning: failed to load CSV: {e}")

    if df is None or len(df) == 0:
        if source == "tmdb":
            print("  Fetching live records from TMDb API...")
            try:
                records = fetch_tmdb_movies(max_pages_per_lang=3)
                if records:
                    df = pd.DataFrame(records)
            except Exception as e:
                print(f"  TMDb fetch failed: {e}")

    if df is None or len(df) == 0:
        print("  Generating fallback validated seed dataset...")
        ensure_seed_dataset_file(csv_path)
        df = get_seed_dataset()

    print(f"  Ingested {len(df)} total records.")

    # ----------------------------------------------------
    # Stage 2: Data Validation & Quality Check
    # ----------------------------------------------------
    print("\n[Stage 2/5] Validating data schema & integrity...")
    is_valid, val_report = validate_dataframe(df)
    for err in val_report.get("errors", []):
        print(f"  [ERROR] {err}")
    for warn in val_report.get("warnings", []):
        print(f"  [WARNING] {warn}")

    if not is_valid:
        msg = f"Data validation failed with {len(val_report['errors'])} errors."
        print(f"[FAIL] {msg}")
        if strict_gate:
            raise ValueError(msg)

    # Deduplicate by ID
    df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    print(f"  Validation passed. {len(df)} clean unique records retained.")

    # ----------------------------------------------------
    # Stage 3: Feature Engineering & Preprocessing
    # ----------------------------------------------------
    print("\n[Stage 3/5] Engineering weighted metadata features...")
    genre_map = GENRE_MAP_DEFAULT

    # Build details map for cast, director, keywords
    details_map = {}
    for _, row in df.iterrows():
        mid = row["id"]
        directors = [row["director"]] if row.get("director") else []
        cast = row.get("cast", [])
        if not isinstance(cast, list):
            cast = []
        keywords = row.get("keywords", [])
        if not isinstance(keywords, list):
            keywords = []
        details_map[mid] = {
            "directors": directors,
            "cast": cast,
            "keywords": keywords,
        }

    # Generate weighted tags
    df["tags"] = df.apply(lambda r: build_enriched_tags(r, details_map, genre_map), axis=1)
    df["tags"] = df["tags"].fillna("")

    # ----------------------------------------------------
    # Stage 4: Model Training & Vectorization
    # ----------------------------------------------------
    print("\n[Stage 4/5] Fitting TF-IDF Vectorizer and Cosine Similarity matrix...")
    vectorizer, tfidf_matrix, cosine_sim = compute_tfidf_matrix(
        df["tags"].tolist(),
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
    )
    print(f"  Feature Matrix Shape: {tfidf_matrix.shape}")
    print(f"  Similarity Matrix Shape: {cosine_sim.shape}")

    # ----------------------------------------------------
    # Stage 5: Evaluation, Quality Gate & Model Registry
    # ----------------------------------------------------
    print("\n[Stage 5/5] Evaluating model against Quality Gate & Registering artifacts...")
    metrics = evaluate_recommender(df, cosine_sim, top_k=5, sample_queries=len(df))
    print("  Evaluation Metrics:")
    print(f"    - Catalog Size: {metrics['catalog_size']}")
    print(f"    - Catalog Coverage: {metrics['coverage']:.2%}")
    print(f"    - Avg Top Similarity: {metrics['avg_top_similarity']:.4f}")
    print(f"    - Genre Coherence: {metrics['genre_coherence']:.2%}")
    print(f"    - Avg Latency: {metrics['avg_latency_ms']:.2f} ms")
    print(f"    - Passed Gate: {metrics['passed_gate']}")

    if not metrics["passed_gate"]:
        print(f"  [GATE FAILURE] Reasons: {metrics.get('gate_failures')}")
        if strict_gate:
            raise RuntimeError(f"Model Quality Gate failed: {metrics.get('gate_failures')}")

    # Save to Model Registry
    registry = ModelRegistry()
    params = {
        "max_features": TFIDF_MAX_FEATURES,
        "ngram_range": TFIDF_NGRAM_RANGE,
        "source": source,
    }
    registry.save_model(
        version=version,
        df=df,
        cosine_sim=cosine_sim,
        genre_map=genre_map,
        vectorizer=vectorizer,
        metrics=metrics,
        parameters=params,
    )

    print(f"\n[SUCCESS] Pipeline finished successfully. Model version v_{version} registered!")
    return {
        "version": version,
        "metrics": metrics,
        "val_report": val_report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CineMatch MLOps Training Pipeline")
    parser.add_argument("--version", type=str, default=None, help="Model version string")
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "csv", "tmdb", "seed"])
    parser.add_argument("--strict", action="store_true", help="Fail with exit code 1 if quality gate fails")
    args = parser.parse_args()

    try:
        results = run_pipeline(version=args.version, source=args.source, strict_gate=args.strict)
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] Pipeline aborted: {e}")
        sys.exit(1)
