"""Create the local MVP schema."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001_demo_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("email", sa.String(254), nullable=False, unique=True),
        sa.Column("full_name", sa.String(100), nullable=False),
    )
    op.create_table(
        "machines",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("machine_code", sa.String(32), nullable=False, unique=True),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("category", sa.String(80), nullable=False),
        sa.Column("department", sa.String(80), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
    )
    op.create_table(
        "model_versions",
        sa.Column("version", sa.String(80), primary_key=True),
        sa.Column("manifest", JSONB(), nullable=False),
    )
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("machine_id", sa.Integer(), sa.ForeignKey("machines.id"), nullable=False),
        sa.Column("created_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column(
            "model_version", sa.String(80), sa.ForeignKey("model_versions.version"), nullable=False
        ),
        sa.Column("product_type", sa.String(1), nullable=False),
        sa.Column("air_temperature_k", sa.Float(), nullable=False),
        sa.Column("process_temperature_k", sa.Float(), nullable=False),
        sa.Column("rotational_speed_rpm", sa.Float(), nullable=False),
        sa.Column("torque_nm", sa.Float(), nullable=False),
        sa.Column("tool_wear_min", sa.Float(), nullable=False),
        sa.Column("probability", sa.Float(), nullable=False),
        sa.Column("predicted_class", sa.Integer(), nullable=False),
        sa.Column("risk_level", sa.String(12), nullable=False),
        sa.Column("source", sa.String(20), nullable=False),
        sa.Column("warnings", JSONB(), nullable=False),
        sa.Column("explanation", JSONB(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "probability >= 0 AND probability <= 1", name="ck_prediction_probability"
        ),
        sa.CheckConstraint("predicted_class IN (0, 1)", name="ck_prediction_binary_class"),
        sa.CheckConstraint(
            "risk_level IN ('low', 'moderate', 'high', 'critical')",
            name="ck_prediction_risk",
        ),
    )
    op.create_index("ix_predictions_machine_created", "predictions", ["machine_id", "created_at"])


def downgrade():
    op.drop_table("predictions")
    op.drop_table("model_versions")
    op.drop_table("machines")
    op.drop_table("users")
