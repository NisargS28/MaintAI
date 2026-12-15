from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from maintai_api.config import Settings
from maintai_api.database import Base, Prediction
from maintai_api.main import create_app
from maintai_api.seed import seed_demo
from maintai_ml.bundle import ModelBundle

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "artifacts" / "phase3"
EXPLANATIONS = ROOT / "artifacts" / "phase4"


@pytest.fixture
def demo(tmp_path):
    if not (MODEL / "model.joblib").is_file() or not (EXPLANATIONS / "background.csv").is_file():
        pytest.skip(
            "Generate the actual Phase 3 and Phase 4 artifacts before API integration tests."
        )
    engine = create_engine(f"sqlite:///{(tmp_path / 'test.sqlite').as_posix()}")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        bundle = ModelBundle.load(MODEL)
        seed_demo(session, bundle)
        seed_demo(session, bundle)
    settings = Settings(str(engine.url), MODEL, EXPLANATIONS, trusted_hosts=("testserver",))
    with TestClient(create_app(settings, engine=engine)) as client:
        yield client, engine
    engine.dispose()


def test_prediction_persists_and_explanation_reconstructs_probability(demo):
    client, engine = demo
    ready = client.get("/api/v1/ready")
    assert ready.json()["status"] == "ready"
    machines = client.get("/api/v1/machines").json()
    assert len(machines) == 3
    submitted = {
        "machine_id": machines[0]["id"],
        "product_type": "L",
        "air_temperature_k": 300,
        "process_temperature_k": 309,
        "rotational_speed_rpm": 1450,
        "torque_nm": 52,
        "tool_wear_min": 140,
    }
    response = client.post("/api/v1/predictions", json=submitted)
    assert response.status_code == 201
    result = response.json()
    route = f"/api/v1/predictions/{result['id']}"
    report = client.get("/api/v1/models/performance").json()
    threshold = report["manifest"]["classification_threshold"]
    assert result["predicted_class"] == int(result["probability"] >= threshold)
    assert report["evaluation"]["test"]["metrics"]["f2"] > 0
    assert client.get(route).json() == result
    assert client.get(
        "/api/v1/predictions", params={"machine_id": submitted["machine_id"]}
    ).json() == {
        "items": [result],
        "total": 1,
    }
    explain = client.get(f"{route}/explanation").json()
    assert explain["failure_probability"] == result["probability"]
    assert len(explain["contributions"]) == 6
    assert explain["baseline_probability"] + sum(
        row["probability_change"] for row in explain["contributions"]
    ) == pytest.approx(result["probability"])
    with Session(engine) as session:
        assert session.get(Prediction, result["id"]).explanation == explain
    assert client.get(f"{route}/explanation").json() == explain
    assert (
        client.post("/api/v1/predictions", json={**submitted, "torque_nm": -1}).status_code == 422
    )
    assert (
        client.post("/api/v1/predictions", json={**submitted, "machine_id": 999}).status_code == 404
    )


def test_unavailable_model_keeps_liveness(tmp_path):
    settings = Settings("sqlite://", tmp_path, tmp_path, trusted_hosts=("testserver",))
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/v1/health").json() == {"status": "ok"}
        assert client.get("/api/v1/ready").status_code == 503


def test_ui_risk_boundaries_are_configurable_independently(tmp_path):
    default = Settings("sqlite://", tmp_path, tmp_path)
    policy = Settings("sqlite://", tmp_path, tmp_path, risk_boundaries=(0.1, 0.3, 0.4))
    assert default.risk_level(0.35) == "moderate"
    assert policy.risk_level(0.35) == "high"
    assert default.risk_level(0.75) == "critical"
