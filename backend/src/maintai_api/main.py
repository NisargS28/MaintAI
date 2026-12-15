"""FastAPI routes for the loopback-only MaintAI demonstration."""

import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.middleware.trustedhost import TrustedHostMiddleware

from maintai_api.config import Settings
from maintai_api.database import Machine, ModelVersion, Prediction, User
from maintai_api.schemas import (
    SENSOR_KEYS,
    CreatePrediction,
    MachineResult,
    PredictionPage,
    PredictionResult,
    Risk,
)
from maintai_ml.bundle import ModelBundle
from maintai_ml.data import INPUT_COLUMNS
from maintai_ml.explain import ProbabilityExplainer

LOGGER = logging.getLogger(__name__)
DEMO_EMAIL = "demo@maintai.invalid"
router = APIRouter(prefix="/api/v1")


def _db(request: Request):
    with Session(request.app.state.engine) as session:
        yield session


Database = Annotated[Session, Depends(_db)]


def _bundle(request: Request) -> ModelBundle:
    if request.app.state.bundle is None:
        raise HTTPException(503, "The trained model is unavailable.")
    return request.app.state.bundle


def _sensors(prediction) -> pd.DataFrame:
    return pd.DataFrame([[getattr(prediction, key) for key in SENSOR_KEYS]], columns=INPUT_COLUMNS)


def _prediction(db: Session, prediction_id: int) -> Prediction:
    record = db.get(Prediction, prediction_id)
    if record is None:
        raise HTTPException(404, "Prediction not found.")
    return record


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/ready")
def ready(request: Request, db: Database) -> dict:
    bundle = _bundle(request)
    registered = db.get(ModelVersion, bundle.manifest["model_version"])
    if (
        registered is None
        or registered.manifest["artifact_sha256"] != bundle.manifest["artifact_sha256"]
    ):
        raise HTTPException(503, "Run the model registration step before serving predictions.")
    if db.scalar(select(User.id).where(User.email == DEMO_EMAIL)) is None:
        raise HTTPException(503, "Run the demo seeding step before serving predictions.")
    return {"status": "ready", "model_version": bundle.manifest["model_version"]}


@router.get("/machines", response_model=list[MachineResult])
def list_machines(db: Database):
    return list(
        db.scalars(select(Machine).where(Machine.is_active.is_(True)).order_by(Machine.name))
    )


@router.get("/machines/{machine_id}", response_model=MachineResult)
def machine_detail(machine_id: int, db: Database):
    machine = db.get(Machine, machine_id)
    if machine is None:
        raise HTTPException(404, "Machine not found.")
    return machine


@router.post("/predictions", status_code=201, response_model=PredictionResult)
def create_prediction(payload: CreatePrediction, request: Request, db: Database):
    bundle = _bundle(request)
    machine = db.get(Machine, payload.machine_id)
    if machine is None or not machine.is_active:
        raise HTTPException(404, "Active machine not found.")
    ready(request, db)
    demo_user = db.scalar(select(User.id).where(User.email == DEMO_EMAIL))
    inputs = _sensors(payload)
    probability = float(bundle.probabilities(inputs)[0])
    limits = bundle.manifest["feature_schema"]["training_ranges"]
    warnings = [
        f"{name} is outside the training range ({low:g}–{high:g})."
        for name, (low, high) in limits.items()
        if not low <= float(inputs[name].iloc[0]) <= high
    ]
    record = Prediction(
        **payload.model_dump(),
        created_by=demo_user,
        model_version=bundle.manifest["model_version"],
        probability=probability,
        predicted_class=int(probability >= bundle.manifest["classification_threshold"]),
        risk_level=request.app.state.settings.risk_level(probability),
        warnings=warnings,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.get("/predictions", response_model=PredictionPage)
def prediction_history(
    db: Database,
    machine_id: Annotated[int | None, Query(gt=0)] = None,
    risk_level: Risk | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
):
    query = select(Prediction)
    if machine_id is not None:
        query = query.where(Prediction.machine_id == machine_id)
    if risk_level is not None:
        query = query.where(Prediction.risk_level == risk_level)
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    page = (
        query.order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .offset(offset)
        .limit(limit)
    )
    return {"items": list(db.scalars(page)), "total": total}


@router.get("/predictions/{prediction_id}", response_model=PredictionResult)
def prediction_detail(prediction_id: int, db: Database):
    return _prediction(db, prediction_id)


@router.get("/predictions/{prediction_id}/explanation")
def explain_prediction(prediction_id: int, request: Request, db: Database) -> dict:
    record = _prediction(db, prediction_id)
    if record.explanation is None:
        explainer = request.app.state.explainer
        if explainer is None:
            raise HTTPException(503, "The explanation background is unavailable.")
        if record.model_version != explainer.bundle.manifest["model_version"]:
            raise HTTPException(
                409, "The historical model required by this prediction is unavailable."
            )
        record.explanation = explainer.explain(_sensors(record))
        db.commit()
    return record.explanation


@router.get("/models/performance")
def model_performance(request: Request) -> dict:
    bundle = _bundle(request)
    return {"manifest": bundle.manifest, **request.app.state.reports}


def create_app(settings: Settings | None = None, *, engine=None) -> FastAPI:
    settings = settings or Settings.from_environment()
    owns_engine = engine is None
    if engine is None:
        engine = create_engine(settings.database_url, pool_pre_ping=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle = None
        app.state.explainer = None
        try:
            bundle = ModelBundle.load(settings.model_dir)
            app.state.reports = {
                "evaluation": json.loads(
                    (settings.model_dir / "evaluation.json").read_text(encoding="utf-8")
                ),
                "comparison": json.loads(
                    (settings.model_dir / "model_comparison.json").read_text(encoding="utf-8")
                ),
            }
            app.state.bundle = bundle
        except (OSError, ValueError, KeyError):
            LOGGER.exception("Could not load the locally trained model bundle")
        if app.state.bundle is not None:
            try:
                report = json.loads(
                    (settings.explanation_dir / "explanations.json").read_text(encoding="utf-8")
                )
                if report["artifact_sha256"] != bundle.manifest["artifact_sha256"]:
                    raise ValueError("Explanation background was produced for a different model.")
                background = pd.read_csv(settings.explanation_dir / "background.csv")
                app.state.explainer = ProbabilityExplainer(bundle, background)
            except (OSError, ValueError, KeyError):
                LOGGER.exception("Could not load the Phase 4 explanation background")
        yield
        if owns_engine:
            engine.dispose()

    app = FastAPI(title="MaintAI Local Demo", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.trusted_hosts))
    app.include_router(router)

    @app.exception_handler(SQLAlchemyError)
    async def database_error(_request: Request, error: SQLAlchemyError):
        LOGGER.error("Database operation failed", extra={"error_type": type(error).__name__})
        return JSONResponse(
            {"detail": "The database operation could not be completed."}, status_code=503
        )

    return app


app = create_app()
