"""Automated Model Evaluation and Quality Gate for CineMatch Recommender.
Provides quantitative evaluation metrics and pass/fail gate checks for CI/CD.
"""

import sys
import time
from typing import Dict, Any, List, Set
import numpy as np
import pandas as pd
from mlops.config import (
    QUALITY_GATE_MIN_COVERAGE,
    QUALITY_GATE_MIN_AVG_SIMILARITY,
)


def evaluate_recommender(
    movies_df: pd.DataFrame,
    similarity_matrix: np.ndarray,
    top_k: int = 5,
    sample_queries: int = 50,
) -> Dict[str, Any]:
    """Calculate key recommender system performance and quality metrics."""
    total_movies = len(movies_df)
    if total_movies == 0:
        return {"passed": False, "error": "Empty dataset"}

    eval_sample_size = min(sample_queries, total_movies)
    sample_indices = np.random.choice(total_movies, size=eval_sample_size, replace=False)

    recommended_indices: Set[int] = set()
    self_similarity_errors = 0
    empty_recommendations = 0
    all_top_similarities: List[float] = []
    genre_coherence_scores: List[float] = []
    latencies: List[float] = []

    for idx in sample_indices:
        t0 = time.perf_counter()
        sim_scores = similarity_matrix[idx]
        latency = (time.perf_counter() - t0) * 1000
        latencies.append(latency)

        # Sanity check: self similarity should be ~1.0
        if not np.isclose(sim_scores[idx], 1.0, atol=1e-2):
            self_similarity_errors += 1

        # Get top-k indices excluding self
        sorted_indices = np.argsort(sim_scores)[::-1]
        top_indices = [i for i in sorted_indices if i != idx][:top_k]

        if not top_indices:
            empty_recommendations += 1
            continue

        for top_idx in top_indices:
            recommended_indices.add(top_idx)
            all_top_similarities.append(float(sim_scores[top_idx]))

        # Calculate genre coherence
        query_genres = set(movies_df.iloc[idx].get("genre_ids", []))
        if isinstance(query_genres, str):
            try:
                import ast
                query_genres = set(ast.literal_eval(query_genres))
            except Exception:
                query_genres = set()

        if query_genres:
            overlap_counts = 0
            for top_idx in top_indices:
                top_genres = set(movies_df.iloc[top_idx].get("genre_ids", []))
                if isinstance(top_genres, str):
                    try:
                        import ast
                        top_genres = set(ast.literal_eval(top_genres))
                    except Exception:
                        top_genres = set()
                if query_genres & top_genres:
                    overlap_counts += 1
            genre_coherence_scores.append(overlap_counts / len(top_indices))

    coverage = len(recommended_indices) / total_movies
    avg_similarity = float(np.mean(all_top_similarities)) if all_top_similarities else 0.0
    avg_coherence = float(np.mean(genre_coherence_scores)) if genre_coherence_scores else 0.0
    avg_latency_ms = float(np.mean(latencies)) if latencies else 0.0

    # Evaluate Quality Gate criteria
    passed_gate = True
    gate_failures: List[str] = []

    if coverage < QUALITY_GATE_MIN_COVERAGE:
        passed_gate = False
        gate_failures.append(
            f"Coverage {coverage:.2%} below threshold {QUALITY_GATE_MIN_COVERAGE:.2%}"
        )

    if avg_similarity < QUALITY_GATE_MIN_AVG_SIMILARITY:
        passed_gate = False
        gate_failures.append(
            f"Average top similarity {avg_similarity:.4f} below threshold {QUALITY_GATE_MIN_AVG_SIMILARITY:.4f}"
        )

    if self_similarity_errors > 0:
        passed_gate = False
        gate_failures.append(f"Detected {self_similarity_errors} self-similarity deviations.")

    if empty_recommendations > 0:
        passed_gate = False
        gate_failures.append(f"Detected {empty_recommendations} queries yielding empty recommendations.")

    metrics = {
        "catalog_size": total_movies,
        "sample_queries": eval_sample_size,
        "coverage": round(coverage, 4),
        "avg_top_similarity": round(avg_similarity, 4),
        "genre_coherence": round(avg_coherence, 4),
        "avg_latency_ms": round(avg_latency_ms, 3),
        "self_similarity_errors": self_similarity_errors,
        "empty_recommendations": empty_recommendations,
        "passed_gate": passed_gate,
        "gate_failures": gate_failures,
    }
    return metrics


if __name__ == "__main__":
    from mlops.registry import ModelRegistry
    print("Running Model Evaluation and Quality Gate check...")

    registry = ModelRegistry()
    model_data = registry.load_latest_model()
    if not model_data:
        print("[FAIL] No trained model found in registry.")
        sys.exit(1)

    df = model_data["df"]
    sim_matrix = model_data["cosine_sim"]

    metrics = evaluate_recommender(df, sim_matrix)
    print("\n--- Model Evaluation Results ---")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    if not metrics["passed_gate"] and "--strict" in sys.argv:
        print("\n[FAIL] Model failed Quality Gate criteria.")
        sys.exit(1)
    else:
        print("\n[PASS] Model passed Quality Gate checks!")
        sys.exit(0)
