"""Exact probability SHAP over the six operational inputs."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import shap
from threadpoolctl import threadpool_limits

from maintai_ml.bundle import ModelBundle
from maintai_ml.data import INPUT_COLUMNS
from maintai_ml.features import PRODUCT_TYPES, feature_frame
from maintai_ml.split import FROZEN_MEMBERSHIP_SHA256, load_partition_rows

SEED = 42
BACKGROUND_SIZE = 32
GLOBAL_SIZE = 128
LATENCY_SIZE = 25


def _encode(inputs: pd.DataFrame) -> np.ndarray:
    normalized = feature_frame(inputs, engineered=False)
    if normalized.isna().any().any():
        raise ValueError("SHAP requires complete sensor readings.")
    normalized["Type"] = normalized["Type"].map(dict(zip(PRODUCT_TYPES, range(3), strict=True)))
    return normalized.to_numpy(dtype=float)


class ProbabilityExplainer:
    """Explain the served model, including any calibration and engineered inputs."""

    def __init__(self, bundle: ModelBundle, background: pd.DataFrame):
        self.bundle = bundle
        encoded = _encode(background)
        self.explainer = shap.ExactExplainer(
            self._predict_encoded,
            shap.maskers.Independent(encoded, max_samples=len(encoded)),
            feature_names=list(INPUT_COLUMNS),
        )

    def _predict_encoded(self, encoded: np.ndarray) -> np.ndarray:
        inputs = pd.DataFrame(encoded, columns=INPUT_COLUMNS)
        inputs["Type"] = np.array(PRODUCT_TYPES)[inputs["Type"].to_numpy(dtype=int)]
        return self.bundle.probabilities(inputs)

    def contributions(self, inputs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        explanation = self.explainer(_encode(inputs), silent=True)
        probabilities = self.bundle.probabilities(inputs)
        base = np.asarray(explanation.base_values).reshape(-1)
        values = np.asarray(explanation.values)
        np.testing.assert_allclose(base + values.sum(axis=1), probabilities, rtol=0, atol=1e-8)
        return base, values, probabilities

    def explain(self, observation: pd.DataFrame) -> dict:
        if len(observation) != 1:
            raise ValueError("A local explanation requires exactly one observation.")
        base, values, probabilities = self.contributions(observation)
        return {
            "model_version": self.bundle.manifest["model_version"],
            "baseline_probability": float(base[0]),
            "failure_probability": float(probabilities[0]),
            "contributions": [
                {"input": label, "probability_change": float(value)}
                for label, value in zip(INPUT_COLUMNS, values[0], strict=True)
            ],
        }


def _benchmark(explainer: ProbabilityExplainer, sample: pd.DataFrame) -> dict:
    sample = sample.iloc[:LATENCY_SIZE]
    started = perf_counter()
    explainer.explain(sample.iloc[[0]])
    cold = 1000 * (perf_counter() - started)
    prediction_times, explanation_times = [], []
    for index in range(len(sample)):
        observation = sample.iloc[[index]]
        started = perf_counter()
        explainer.bundle.probabilities(observation)
        prediction_times.append(1000 * (perf_counter() - started))
        started = perf_counter()
        explainer.explain(observation)
        explanation_times.append(1000 * (perf_counter() - started))
    return {
        "warm_samples": len(sample),
        "cold_explanation_ms": cold,
        "prediction_ms": {f"p{q}": float(np.percentile(prediction_times, q)) for q in (50, 95)},
        "explanation_ms": {f"p{q}": float(np.percentile(explanation_times, q)) for q in (50, 95)},
        "platform": platform.platform(),
        "processor": platform.processor(),
        "shap_version": version("shap"),
    }


def _save_figures(directory: Path, values: np.ndarray, local: dict) -> None:
    import matplotlib.pyplot as plt

    order = np.argsort(np.abs(values).mean(axis=0))
    labels = [INPUT_COLUMNS[index] for index in order]
    fig, (global_ax, signed_ax) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    global_ax.barh(labels, 100 * np.abs(values[:, order]).mean(axis=0), color="#3457a0")
    global_ax.set(
        xlabel="Mean absolute contribution (percentage points)", title="Global importance"
    )
    signed_ax.boxplot(100 * values[:, order], orientation="horizontal", tick_labels=labels)
    signed_ax.axvline(0, color="0.6", linewidth=1)
    signed_ax.set(xlabel="Contribution (percentage points)", title="Validation contribution spread")
    fig.savefig(directory / "global-shap.png", dpi=150)
    plt.close(fig)

    contributions = sorted(local["contributions"], key=lambda row: abs(row["probability_change"]))
    changes = [100 * row["probability_change"] for row in contributions]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.barh(
        [row["input"] for row in contributions],
        changes,
        color=["#b84732" if value > 0 else "#3457a0" for value in changes],
    )
    ax.set(
        xlabel="Contribution (percentage points)",
        title=f"Baseline {local['baseline_probability']:.1%} → {local['failure_probability']:.1%}",
    )
    fig.savefig(directory / "local-shap.png", dpi=150)
    plt.close(fig)


def build_explanations(data_dir: Path, model_dir: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}. Choose a new --output-dir.")
    bundle = ModelBundle.load(model_dir)
    if bundle.manifest["membership_sha256"] != FROZEN_MEMBERSHIP_SHA256:
        raise ValueError("The model does not correspond to the frozen AI4I split.")
    columns = list(INPUT_COLUMNS)
    background = load_partition_rows(data_dir, "train")[columns].sample(
        BACKGROUND_SIZE, random_state=SEED
    )
    sample = load_partition_rows(data_dir, "validation")[columns].sample(
        GLOBAL_SIZE, random_state=SEED
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), TemporaryDirectory(dir=output_dir.parent) as staging:
        directory = Path(staging) / "explanations"
        directory.mkdir()
        explainer = ProbabilityExplainer(bundle, background)
        benchmark = _benchmark(explainer, sample)
        _, values, probabilities = explainer.contributions(sample)
        index = int(np.argmax(probabilities))
        local = explainer.explain(sample.iloc[[index]])
        local["inputs"] = sample.iloc[index].to_dict()
        means = np.abs(values).mean(axis=0)
        report = {
            "model_version": bundle.manifest["model_version"],
            "artifact_sha256": bundle.manifest["artifact_sha256"],
            "background_rows": len(background),
            "validation_rows": len(sample),
            "seed": SEED,
            "global_importance": [
                {"input": INPUT_COLUMNS[i], "mean_absolute_probability_change": float(means[i])}
                for i in np.argsort(-means)
            ],
            "benchmark": benchmark,
            "local_example": local,
        }
        background.to_csv(directory / "background.csv", index=False)
        (directory / "explanations.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _save_figures(directory, values, local)
        directory.rename(output_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/phase3"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phase4"))
    args = parser.parse_args()
    report = build_explanations(Path("data"), args.model_dir, args.output_dir)
    print(json.dumps(report["benchmark"], indent=2))


if __name__ == "__main__":
    main()
