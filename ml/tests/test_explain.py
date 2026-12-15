import numpy as np
import pandas as pd
import pytest

from maintai_ml.bundle import ModelBundle
from maintai_ml.data import INPUT_COLUMNS
from maintai_ml.explain import ProbabilityExplainer


class SensorModel:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, inputs):
        risk = inputs["Torque [Nm]"].to_numpy() / 100
        risk += inputs["Type"].eq("H").to_numpy() * 0.1
        return np.column_stack((1 - risk, risk))


def test_exact_shap_decodes_categories_and_reconstructs_the_served_probability():
    background = pd.DataFrame(
        [["L", 300, 310, 1500, 20, 50], ["M", 300, 310, 1500, 30, 50]],
        columns=INPUT_COLUMNS,
    )
    bundle = ModelBundle(SensorModel(), {"model_version": "test", "positive_class": 1})
    explainer = ProbabilityExplainer(bundle, background)
    observation = background.iloc[[0]].assign(Type="H", **{"Torque [Nm]": 45})

    result = explainer.explain(observation)
    deltas = {row["input"]: row["probability_change"] for row in result["contributions"]}

    assert result["baseline_probability"] == pytest.approx(0.25)
    assert result["failure_probability"] == pytest.approx(0.55)
    assert deltas["Type"] == pytest.approx(0.1)
    assert deltas["Torque [Nm]"] == pytest.approx(0.2)
    assert result["baseline_probability"] + sum(deltas.values()) == pytest.approx(0.55)
    with pytest.raises(ValueError, match="complete sensor readings"):
        explainer.explain(observation.assign(**{"Torque [Nm]": np.nan}))
