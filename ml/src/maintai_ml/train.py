"""Select and evaluate the Phase 3 model using the frozen AI4I partitions."""

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from maintai_ml.data import DATASET_DOI, INPUT_COLUMNS, OFFICIAL_CSV_SHA256, TARGET_COLUMN
from maintai_ml.evaluate import (
    probability_curves,
    probability_metrics,
    save_figures,
    select_threshold,
)
from maintai_ml.experiments import SEED, compare_models
from maintai_ml.features import ENGINEERED_COLUMNS, PRODUCT_TYPES
from maintai_ml.split import FROZEN_MEMBERSHIP_SHA256, input_groups, load_partition_rows

PROTOCOL_VERSION = 1


def _probabilities(model, inputs) -> np.ndarray:
    failure_index = np.flatnonzero(model.classes_ == 1).item()
    return np.asarray(model.predict_proba(inputs)[:, failure_index], dtype=float)


def fit_probability_models(
    pipeline,
    train_inputs,
    train_target,
    validation_inputs,
    validation_target,
    folds,
):
    """Fit with training rows and use validation Brier score to select the probability mapping."""
    methods = {}
    if hasattr(pipeline, "predict_proba"):
        methods["native"] = clone(pipeline).fit(train_inputs, train_target)
    methods["sigmoid"] = CalibratedClassifierCV(
        clone(pipeline),
        method="sigmoid",
        cv=folds,
        ensemble=False,
    ).fit(train_inputs, train_target)

    scores = {}
    probabilities = {}
    for method, model in methods.items():
        predicted = probabilities[method] = _probabilities(model, validation_inputs)
        scores[method] = {
            "brier_score": float(brier_score_loss(validation_target, predicted)),
            "reliability": probability_curves(validation_target, predicted)["calibration"],
        }
    chosen = min(scores, key=lambda method: scores[method]["brier_score"])
    return methods[chosen], chosen, probabilities[chosen], scores


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_card(path: Path, report: dict, manifest: dict) -> None:
    test = report["test"]["metrics"]
    validation = report["validation"]["operating_points"]["selected"]
    inspection_rows = "\n".join(
        f"| {label} per 100 | {validation[key]:.2f} | {test[key]:.2f} |"
        for label, key in (
            ("Missed failures", "missed_failures_per_100"),
            ("Flagged inspections", "flagged_inspections_per_100"),
            ("Unnecessary inspections", "unnecessary_inspections_per_100"),
        )
    )
    path.write_text(
        f"""# MaintAI AI4I model card

- Model version `{manifest["model_version"]}`
- Candidate `{manifest["variant"]}`
- Probability mapping `{manifest["probability_method"]}`
- Classification threshold `{manifest["classification_threshold"]:.6f}`
- Source UCI AI4I 2020, DOI `{DATASET_DOI}`

## Selection and intended use

Mean average precision on five training folds selected the candidate. Validation Brier score
selected the probability mapping. Validation F2 selected the classification threshold, with
higher precision and then a higher threshold used to break ties. The six operational inputs
describe a single observation. Use the output to demonstrate failure classification on synthetic
data. The artifact contains a classification threshold and leaves UI risk policies to the app.

## Evaluation

| Metric | Validation | Final test |
| --- | ---: | ---: |
| Average precision | {validation["average_precision"]:.4f} | {test["average_precision"]:.4f} |
| Precision | {validation["precision"]:.4f} | {test["precision"]:.4f} |
| Recall | {validation["recall"]:.4f} | {test["recall"]:.4f} |
| F2 | {validation["f2"]:.4f} | {test["f2"]:.4f} |
{inspection_rows}

AI4I follows synthetic generation rules and provides no longitudinal machine histories.
Field calibration, future failure timing, and generalization across sites require independent data.
The final test set contains {report["test"]["failures"]} failures, so a small number of mistakes can
move recall appreciably. Load the Joblib artifact only from a trusted local training run.
""",
        encoding="utf-8",
    )


def train(data_dir: Path, output_dir: Path) -> dict:
    """Train, freeze the selected artifact, then evaluate the reserved test partition."""
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}. Choose a new --output-dir.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    training = load_partition_rows(data_dir, "train")
    validation = load_partition_rows(data_dir, "validation")
    train_inputs, train_target = training.loc[:, list(INPUT_COLUMNS)], training[TARGET_COLUMN]
    val_inputs, val_target = validation.loc[:, list(INPUT_COLUMNS)], validation[TARGET_COLUMN]
    folds = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
            train_inputs,
            train_target,
            input_groups(train_inputs),
        )
    )

    with threadpool_limits(limits=1), TemporaryDirectory(dir=output_dir.parent) as staging_dir:
        staging = Path(staging_dir) / "bundle"
        staging.mkdir()
        start = perf_counter()
        winner, comparison = compare_models(train_inputs, train_target, folds)
        comparison_seconds = perf_counter() - start
        start = perf_counter()
        selected, method, val_probabilities, calibration = fit_probability_models(
            winner.pipeline,
            train_inputs,
            train_target,
            val_inputs,
            val_target,
            folds,
        )
        probability_fit_seconds = perf_counter() - start
        threshold = select_threshold(val_target, val_probabilities)
        versions = {
            name: version(name)
            for name in ("scikit-learn", "imbalanced-learn", "xgboost", "numpy", "pandas", "joblib")
        }
        identity = {
            "protocol_version": PROTOCOL_VERSION,
            "dataset_sha256": OFFICIAL_CSV_SHA256,
            "membership_sha256": FROZEN_MEMBERSHIP_SHA256,
            "variant": winner.variant,
            "parameters": comparison[0]["parameters"],
            "probability_method": method,
            "classification_threshold": threshold,
            "seed": SEED,
            "versions": versions,
        }
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
        model_file = staging / "model.joblib"
        joblib.dump(selected, model_file, compress=3)
        manifest = {
            **identity,
            "model_version": f"ai4i-v{PROTOCOL_VERSION}-{fingerprint}",
            "artifact_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
            "trained_at_utc": datetime.now(UTC).isoformat(),
            "dataset_doi": DATASET_DOI,
            "positive_class": 1,
            "training_folds": len(folds),
            "feature_schema": {
                "inputs": INPUT_COLUMNS,
                "product_types": PRODUCT_TYPES,
                "training_ranges": {
                    key: [float(train_inputs[key].min()), float(train_inputs[key].max())]
                    for key in INPUT_COLUMNS[1:]
                },
                "engineered": ENGINEERED_COLUMNS if winner.engineered else (),
            },
        }
        _write_json(staging / "manifest.json", manifest)
        served = joblib.load(model_file)
        np.testing.assert_allclose(
            _probabilities(served, val_inputs),
            val_probabilities,
            rtol=0,
            atol=1e-12,
        )

        importance = permutation_importance(
            served,
            val_inputs,
            val_target,
            scoring="average_precision",
            n_repeats=5,
            random_state=SEED,
        )
        report = {
            "selection": {
                "variant": winner.variant,
                "cv_average_precision": comparison[0]["cv_average_precision"],
                "cv_f2_at_default_rule": comparison[0]["cv_f2"],
                "comparison_seconds": comparison_seconds,
                "probability_fits_seconds": probability_fit_seconds,
                "validation_calibration_comparison": calibration,
            },
            "training": {"rows": len(training), "failures": int(train_target.sum())},
            "validation": {
                "rows": len(validation),
                "failures": int(val_target.sum()),
                "operating_points": {
                    "default_0.5": probability_metrics(val_target, val_probabilities, 0.5),
                    "selected": probability_metrics(val_target, val_probabilities, threshold),
                },
                "permutation_importance": [
                    {"input": name, "ap_drop": float(mean), "standard_deviation": float(std)}
                    for name, mean, std in zip(
                        INPUT_COLUMNS,
                        importance.importances_mean,
                        importance.importances_std,
                        strict=True,
                    )
                ],
            },
        }

        print(
            f"Frozen {manifest['model_version']} with {method} and threshold {threshold:.6f}",
            flush=True,
        )
        test = load_partition_rows(data_dir, "test")
        test_inputs, test_target = test.loc[:, list(INPUT_COLUMNS)], test[TARGET_COLUMN]
        start = perf_counter()
        test_probabilities = _probabilities(served, test_inputs)
        test_seconds = perf_counter() - start
        report["test"] = {
            "rows": len(test),
            "failures": int(test_target.sum()),
            "failure_prevalence": float(test_target.mean()),
            "batch_inference_seconds": test_seconds,
            "batch_inference_ms_per_row": 1000 * test_seconds / len(test),
            "metrics": probability_metrics(test_target, test_probabilities, threshold),
            "curves": probability_curves(test_target, test_probabilities),
        }

        _write_json(staging / "evaluation.json", report)
        _write_json(staging / "model_comparison.json", {"training_cv": comparison})
        pd.DataFrame(comparison).drop(columns=["parameters", "search"], errors="ignore").to_csv(
            staging / "model_comparison.csv",
            index=False,
        )
        _write_card(staging / "model-card.md", report, manifest)
        save_figures(staging, report, comparison)
        staging.rename(output_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phase3"))
    args = parser.parse_args()
    try:
        report = train(Path("data"), args.output_dir)
    except (OSError, ValueError) as exc:
        print(f"Phase 3 training failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report["test"]["metrics"], indent=2))
    print(f"Saved Phase 3 artifacts under {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
