"""Model Registry and Artifact Manager.
Handles model serialization, versioning, metadata logging, and loading.
"""

import json
import time
import pickle
import shutil
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from mlops.config import REGISTRY_DIR, BASE_DIR


class ModelRegistry:
    def __init__(self, registry_dir: Optional[Path] = None):
        self._is_custom = registry_dir is not None
        self.registry_dir = Path(registry_dir or REGISTRY_DIR)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.latest_dir = self.registry_dir / "latest"

    def save_model(
        self,
        version: str,
        df: pd.DataFrame,
        cosine_sim: np.ndarray,
        genre_map: Dict[int, str],
        vectorizer: Any = None,
        metrics: Optional[Dict[str, Any]] = None,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save versioned model artifacts and metadata cleanly."""
        version_dir = self.registry_dir / f"v_{version}"
        version_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save dataset table (as parquet and json for cross-platform portability)
        df_records = df.to_dict(orient="records")
        with open(version_dir / "movies.json", "w", encoding="utf-8") as f:
            json.dump(df_records, f, ensure_ascii=False)

        # 2. Save similarity matrix as numpy compressed
        np.savez_compressed(version_dir / "similarity_matrix.npz", matrix=cosine_sim)

        # 3. Save genre map
        with open(version_dir / "genre_map.json", "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in genre_map.items()}, f, indent=2)

        # 4. Save metadata
        metadata = {
            "model_version": version,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "catalog_size": len(df),
            "feature_dim": cosine_sim.shape[1] if cosine_sim.ndim > 1 else 0,
            "parameters": parameters or {},
            "metrics": metrics or {},
        }
        with open(version_dir / "model_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        # 5. Also save a unified pickle bundle with primitive Python types for backwards-compatibility
        portable_bundle = {
            "version": version,
            "df_records": df_records,
            "cosine_sim": cosine_sim,
            "genre_map": genre_map,
        }
        with open(version_dir / "movie_db_bundle.pkl", "wb") as f:
            pickle.dump(portable_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

        # 6. Update latest pointer
        if self.latest_dir.exists():
            shutil.rmtree(self.latest_dir)
        shutil.copytree(version_dir, self.latest_dir)

        # 7. Also copy to legacy path in backend/ for instant backwards compatibility (default registry only)
        if not self._is_custom:
            backend_legacy_target = BASE_DIR / "backend" / "movie_db_basic_v2.pkl"
            try:
                with open(backend_legacy_target, "wb") as f:
                    pickle.dump(portable_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as e:
                print(f"Warning: could not update legacy backend pickle: {e}")

        print(f"[Registry] Saved model version '{version}' to {version_dir}")
        return version_dir

    def load_model(self, version: str = "latest") -> Optional[Dict[str, Any]]:
        """Load model from registry by version or latest."""
        target_dir = self.latest_dir if version == "latest" else (self.registry_dir / f"v_{version}")

        if not target_dir.exists():
            return None

        # Check for bundle or json+npz
        bundle_path = target_dir / "movie_db_bundle.pkl"
        if bundle_path.exists():
            try:
                with open(bundle_path, "rb") as f:
                    bundle = pickle.load(f)

                # If stored as df_records, convert back to DataFrame
                if "df_records" in bundle:
                    df = pd.DataFrame(bundle["df_records"])
                elif "df" in bundle:
                    df = bundle["df"]
                else:
                    df = pd.DataFrame()

                return {
                    "version": bundle.get("version", version),
                    "df": df,
                    "cosine_sim": bundle.get("cosine_sim"),
                    "genre_map": bundle.get("genre_map", {}),
                }
            except Exception as e:
                print(f"[Registry] Error loading bundle: {e}, falling back to files...")

        # Fallback to loading json + npz
        movies_json = target_dir / "movies.json"
        sim_npz = target_dir / "similarity_matrix.npz"
        genre_json = target_dir / "genre_map.json"

        if movies_json.exists() and sim_npz.exists():
            with open(movies_json, "r", encoding="utf-8") as f:
                records = json.load(f)
            df = pd.DataFrame(records)

            with np.load(sim_npz) as data:
                cosine_sim = data["matrix"]

            genre_map = {}
            if genre_json.exists():
                with open(genre_json, "r", encoding="utf-8") as f:
                    genre_map = {int(k): v for k, v in json.load(f).items()}

            return {
                "version": version,
                "df": df,
                "cosine_sim": cosine_sim,
                "genre_map": genre_map,
            }

        return None

    def load_latest_model(self) -> Optional[Dict[str, Any]]:
        """Load latest registered model."""
        return self.load_model("latest")

    def get_latest_metadata(self) -> Optional[Dict[str, Any]]:
        """Retrieve metadata for latest model."""
        meta_file = self.latest_dir / "model_metadata.json"
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return None
