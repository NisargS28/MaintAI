"""Load a locally trained model artifact and its immutable inference metadata."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from maintai_ml.data import INPUT_COLUMNS


@dataclass(frozen=True)
class ModelBundle:
    pipeline: object
    manifest: dict

    @classmethod
    def load(cls, directory: Path) -> "ModelBundle":
        """Verify integrity before loading a trusted local Joblib file."""
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        path = directory / "model.joblib"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["artifact_sha256"]:
            raise ValueError("The model artifact does not match its manifest checksum.")
        if tuple(manifest["feature_schema"]["inputs"]) != INPUT_COLUMNS:
            raise ValueError("The model artifact uses an incompatible inference schema.")
        if not 0 <= manifest["classification_threshold"] <= 1:
            raise ValueError("The model artifact has an invalid classification threshold.")
        return cls(joblib.load(path), manifest)

    def probabilities(self, inputs: pd.DataFrame) -> np.ndarray:
        positive_index = np.flatnonzero(
            self.pipeline.classes_ == self.manifest["positive_class"]
        ).item()
        return np.asarray(self.pipeline.predict_proba(inputs)[:, positive_index], dtype=float)
