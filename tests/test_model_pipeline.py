"""Integration tests for MLOps training pipeline and Model Registry."""

import numpy as np
from mlops.pipeline import run_pipeline
from mlops.registry import ModelRegistry
from mlops.dataset_generator import get_seed_dataset


def test_model_registry_save_and_load(tmp_path):
    """Test saving and loading artifacts through ModelRegistry in an isolated dir."""
    registry = ModelRegistry(registry_dir=tmp_path / "test_reg")
    df = get_seed_dataset()
    cosine_sim = np.eye(len(df))
    genre_map = {18: "Drama", 28: "Action"}

    # Save
    version = "test_0.1"
    save_path = registry.save_model(
        version=version,
        df=df,
        cosine_sim=cosine_sim,
        genre_map=genre_map,
        parameters={"test": True},
    )
    assert save_path.exists()
    assert (save_path / "movies.json").exists()
    assert (save_path / "similarity_matrix.npz").exists()
    assert (save_path / "model_metadata.json").exists()

    # Load
    loaded = registry.load_model(version)
    assert loaded is not None
    assert len(loaded["df"]) == len(df)
    assert loaded["cosine_sim"].shape == cosine_sim.shape


def test_full_pipeline_run(tmp_path, monkeypatch):
    """Test executing the full MLOps pipeline end-to-end with seed data in isolated registry."""
    isolated_registry = ModelRegistry(registry_dir=tmp_path / "registry")
    monkeypatch.setattr("mlops.pipeline.ModelRegistry", lambda: isolated_registry)

    result = run_pipeline(version="test_integration", source="seed", strict_gate=True)
    assert result["version"] == "test_integration"
    assert result["metrics"]["passed_gate"] is True
    assert result["metrics"]["coverage"] >= 0.70
    assert (tmp_path / "registry" / "v_test_integration").exists()
