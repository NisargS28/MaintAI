"""The AI4I inference schema and transformations shared by every candidate."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ResamplingPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from maintai_ml.data import INPUT_COLUMNS

PRODUCT_TYPES = ("L", "M", "H")
ENGINEERED_COLUMNS = ("temperature_gap_k", "mechanical_power_w", "torque_wear_nm_min")


def feature_frame(frame: pd.DataFrame, *, engineered: bool) -> pd.DataFrame:
    """Select inference inputs and derive features using only the supplied readings."""
    if not frame.columns.is_unique:
        raise ValueError("Sensor input column names must be unique.")
    missing = set(INPUT_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing sensor inputs: {', '.join(sorted(missing))}")
    inputs = frame.loc[:, list(INPUT_COLUMNS)].copy()
    inputs["Type"] = inputs["Type"].astype(object).where(inputs["Type"].notna(), np.nan)
    if not inputs["Type"].dropna().isin(PRODUCT_TYPES).all():
        raise ValueError("Product type must be L, M, or H.")

    for column in INPUT_COLUMNS[1:]:
        inputs[column] = pd.to_numeric(inputs[column], errors="raise").astype(float)
        if np.isinf(inputs[column]).any():
            raise ValueError(f"Sensor input {column} must be finite.")

    if engineered:
        torque = inputs["Torque [Nm]"]
        inputs["temperature_gap_k"] = (
            inputs["Process temperature [K]"] - inputs["Air temperature [K]"]
        )
        inputs["mechanical_power_w"] = torque * inputs["Rotational speed [rpm]"] * (2 * np.pi / 60)
        inputs["torque_wear_nm_min"] = torque * inputs["Tool wear [min]"]
    return inputs


def inference_pipeline(
    estimator, *, engineered: bool, scale: bool, resample: bool, seed: int
) -> Pipeline | ResamplingPipeline:
    """Keep imputation, encoding, scaling, and optional resampling inside each fit."""
    numbers = [*INPUT_COLUMNS[1:], *(ENGINEERED_COLUMNS if engineered else ())]
    numeric_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale or resample:
        numeric_steps.append(("scale", StandardScaler()))

    impute = ColumnTransformer(
        [
            ("numbers", Pipeline(numeric_steps), numbers),
            ("type", SimpleImputer(strategy="most_frequent", keep_empty_features=True), ["Type"]),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    encode = ColumnTransformer(
        [("type", OneHotEncoder(categories=[list(PRODUCT_TYPES)], sparse_output=False), ["Type"])],
        remainder="passthrough",
    )
    steps = [
        ("features", FunctionTransformer(feature_frame, kw_args={"engineered": engineered})),
        ("impute", impute),
    ]
    if resample:
        steps.append(("smotenc", SMOTENC(categorical_features=["Type"], random_state=seed)))
    steps.extend([("encode", encode), ("classifier", estimator)])
    return ResamplingPipeline(steps) if resample else Pipeline(steps)
