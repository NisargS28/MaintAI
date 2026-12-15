"""Local deployment configuration and demonstration risk policy."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    database_url: str
    model_dir: Path
    explanation_dir: Path
    trusted_hosts: tuple[str, ...] = ("localhost", "127.0.0.1", "backend")
    risk_boundaries: tuple[float, float, float] = (0.2, 0.5, 0.75)

    def __post_init__(self) -> None:
        low, moderate, high = self.risk_boundaries
        if not 0 < low < moderate < high < 1:
            raise ValueError("Risk boundaries must be strictly increasing probabilities.")

    @classmethod
    def from_environment(cls) -> "Settings":
        if os.environ.get("MAINTAI_APP_MODE", "local-demo") != "local-demo":
            raise ValueError("The current application supports local-demo mode only.")
        database_url = os.environ.get(
            "MAINTAI_DATABASE_URL", "postgresql+psycopg://maintai:maintai@localhost:5432/maintai"
        )
        if not database_url.startswith("postgresql+psycopg://"):
            raise ValueError("MAINTAI_DATABASE_URL must be a PostgreSQL Psycopg URL.")
        boundaries = tuple(
            float(value)
            for value in os.environ.get("MAINTAI_RISK_BOUNDARIES", "0.2,0.5,0.75").split(",")
        )
        return cls(
            database_url,
            Path(os.environ.get("MAINTAI_MODEL_DIR", "artifacts/phase3")),
            Path(os.environ.get("MAINTAI_EXPLANATION_DIR", "artifacts/phase4")),
            risk_boundaries=boundaries,
        )

    def risk_level(self, probability: float) -> str:
        return ("low", "moderate", "high", "critical")[
            sum(probability >= boundary for boundary in self.risk_boundaries)
        ]
