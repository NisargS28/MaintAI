"""MVP relational data model."""

from datetime import UTC, datetime

from sqlalchemy import JSON, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

FlexibleMetadata = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True)
    full_name: Mapped[str] = mapped_column(String(100))


class Machine(Base):
    __tablename__ = "machines"
    id: Mapped[int] = mapped_column(primary_key=True)
    machine_code: Mapped[str] = mapped_column(String(32), unique=True)
    name: Mapped[str] = mapped_column(String(100))
    category: Mapped[str] = mapped_column(String(80))
    department: Mapped[str] = mapped_column(String(80))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    version: Mapped[str] = mapped_column(String(80), primary_key=True)
    manifest: Mapped[dict] = mapped_column(FlexibleMetadata)


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("probability >= 0 AND probability <= 1", name="ck_prediction_probability"),
        CheckConstraint("predicted_class IN (0, 1)", name="ck_prediction_binary_class"),
        CheckConstraint(
            "risk_level IN ('low', 'moderate', 'high', 'critical')",
            name="ck_prediction_risk",
        ),
        Index("ix_predictions_machine_created", "machine_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    machine_id: Mapped[int] = mapped_column(ForeignKey("machines.id"))
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.version"))
    product_type: Mapped[str] = mapped_column(String(1))
    air_temperature_k: Mapped[float] = mapped_column(Float)
    process_temperature_k: Mapped[float] = mapped_column(Float)
    rotational_speed_rpm: Mapped[float] = mapped_column(Float)
    torque_nm: Mapped[float] = mapped_column(Float)
    tool_wear_min: Mapped[float] = mapped_column(Float)
    probability: Mapped[float] = mapped_column(Float)
    predicted_class: Mapped[int]
    risk_level: Mapped[str] = mapped_column(String(12))
    source: Mapped[str] = mapped_column(String(20), default="manual")
    warnings: Mapped[list] = mapped_column(FlexibleMetadata)
    explanation: Mapped[dict | None] = mapped_column(FlexibleMetadata, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
