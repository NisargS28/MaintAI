import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from maintai_ml.data import INPUT_COLUMNS, TARGET_COLUMN
from maintai_ml.evaluate import operating_metrics, select_threshold
from maintai_ml.features import ENGINEERED_COLUMNS, feature_frame, inference_pipeline


def test_engineering_uses_only_the_six_sensor_inputs():
    row = pd.DataFrame([["L", 300, 310, 1200, 50, 100]], columns=INPUT_COLUMNS)
    row = row.assign(UDI=49, TWF=1, **{TARGET_COLUMN: 1})

    derived = feature_frame(row, engineered=True)

    assert list(derived) == [*INPUT_COLUMNS, *ENGINEERED_COLUMNS]
    assert derived["temperature_gap_k"].item() == 10
    assert derived["mechanical_power_w"].item() == pytest.approx(2000 * np.pi)
    assert derived["torque_wear_nm_min"].item() == 5000
    with pytest.raises(ValueError, match="Missing sensor inputs"):
        feature_frame(row.drop(columns="Torque [Nm]"), engineered=False)
    with pytest.raises(ValueError, match="must be finite"):
        feature_frame(row.assign(**{"Torque [Nm]": np.inf}), engineered=False)


def test_resampling_pipeline_serializes_and_accepts_missing_sensor_readings(tmp_path):
    inputs = pd.DataFrame(
        [("L", 300, 310, 1200 + i, 30 + i, i * 2) for i in range(24)],
        columns=INPUT_COLUMNS,
    )
    target = [0] * 16 + [1] * 8
    model = inference_pipeline(
        LogisticRegression(),
        engineered=True,
        scale=True,
        resample=True,
        seed=42,
    ).fit(inputs, target)
    row = inputs.iloc[[0]].assign(**{"Torque [Nm]": np.nan})
    baseline = model.predict_proba(row)
    archive = tmp_path / "model.joblib"
    joblib.dump(model, archive)
    recovered = joblib.load(archive)

    assert recovered.named_steps["smotenc"].sampling_strategy_[1] == 8
    assert baseline.shape == (1, 2)
    assert (0 <= baseline).all() and (baseline <= 1).all()
    np.testing.assert_array_equal(baseline, recovered.predict_proba(row.assign(TWF=1)))


def test_f2_threshold_and_inspection_burden_are_inclusive_and_use_all_observations():
    target = [1, 0, 1, 0, 0]
    probabilities = [0.95, 0.7, 0.35, 0.2, 0.1]

    threshold = select_threshold(target, probabilities)
    result = operating_metrics(target, probabilities, threshold)

    assert threshold == 0.35
    assert result["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 0, "tp": 2}
    assert result["missed_failures_per_100"] == 0
    assert result["flagged_inspections_per_100"] == 60
    assert result["unnecessary_inspections_per_100"] == 20
    assert result["f2"] == pytest.approx(10 / 11)


def test_f2_tie_prefers_higher_precision():
    target = [1] + [0] * 8 + [1]
    scores = [0.9, *([0.5] * 8), 0.1]

    assert operating_metrics(target, scores, 0.9)["f2"] == pytest.approx(
        operating_metrics(target, scores, 0.1)["f2"]
    )
    assert select_threshold(target, scores) == 0.9
