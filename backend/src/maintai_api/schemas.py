"""Validated API inputs and outputs."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Risk = Literal["low", "moderate", "high", "critical"]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]

SENSOR_KEYS = (
    "product_type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
)


class SensorReadings(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)
    product_type: Literal["L", "M", "H"]
    air_temperature_k: Positive
    process_temperature_k: Positive
    rotational_speed_rpm: Positive
    torque_nm: Nonnegative
    tool_wear_min: Nonnegative


class CreatePrediction(SensorReadings):
    machine_id: int = Field(gt=0)


class PredictionResult(SensorReadings):
    id: int
    machine_id: int
    model_version: str
    probability: float
    predicted_class: Literal[0, 1]
    risk_level: Risk
    warnings: list[str]
    source: str
    created_at: datetime


class MachineResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    machine_code: str
    name: str
    category: str
    department: str


class PredictionPage(BaseModel):
    items: list[PredictionResult]
    total: int
