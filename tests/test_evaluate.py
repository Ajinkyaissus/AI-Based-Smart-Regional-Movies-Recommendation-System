"""Unit tests for model evaluation and Quality Gate criteria."""

import numpy as np
from mlops.evaluate import evaluate_recommender
from mlops.dataset_generator import get_seed_dataset


def test_evaluate_recommender_metrics():
    """Verify metrics calculation on seed dataset."""
    df = get_seed_dataset()
    n = len(df)
    # Generate mock similarity matrix where each row has positive similarities
    sim = np.random.uniform(0.1, 0.9, size=(n, n))
    np.fill_diagonal(sim, 1.0)
    sim = (sim + sim.T) / 2  # make symmetric

    metrics = evaluate_recommender(df, sim, top_k=5, sample_queries=n)
    assert metrics["catalog_size"] == n
    assert 0.0 <= metrics["coverage"] <= 1.0
    assert metrics["avg_top_similarity"] > 0
    assert metrics["self_similarity_errors"] == 0
    assert metrics["passed_gate"] is True


def test_evaluate_quality_gate_failure():
    """Verify that broken recommendations fail the Quality Gate."""
    df = get_seed_dataset()
    n = len(df)
    # Bad matrix with 0 self-similarity and all zeros
    bad_sim = np.zeros((n, n))

    metrics = evaluate_recommender(df, bad_sim, top_k=5, sample_queries=5)
    assert metrics["passed_gate"] is False
    assert len(metrics["gate_failures"]) > 0
