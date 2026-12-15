"""Training-only candidate comparison and hyperparameter search."""

import math
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from maintai_ml.features import inference_pipeline

SEED = 42
SCORING = {
    "ap": "average_precision",
    "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
}
SEARCH_SPACES = {
    "random_forest": {
        "classifier__n_estimators": [80, 120, 160],
        "classifier__max_depth": [6, 10, 16, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", 0.8],
    },
    "xgboost": {
        "classifier__n_estimators": [80, 120, 160],
        "classifier__max_depth": [2, 3, 4, 5],
        "classifier__learning_rate": [0.03, 0.07, 0.15],
        "classifier__min_child_weight": [1, 3],
        "classifier__reg_lambda": [1.0, 3.0, 8.0],
        "classifier__subsample": [0.8, 1.0],
    },
}


@dataclass(frozen=True)
class Candidate:
    family: str
    variant: str
    engineered: bool
    imbalance: str
    pipeline: object


def candidates() -> list[Candidate]:
    models = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(max_iter=2_000, random_state=SEED),
        "decision_tree": DecisionTreeClassifier(random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=SEED),
        "svm_rbf": SVC(random_state=SEED),
        "gradient_boosting": GradientBoostingClassifier(random_state=SEED),
        "xgboost": XGBClassifier(
            n_estimators=100, tree_method="hist", eval_metric="logloss", n_jobs=1, random_state=SEED
        ),
    }
    results = []
    for family, model in models.items():
        variants = [("raw", False, "none")]
        if family != "dummy":
            variants.append(("engineered", True, "none"))
        if "class_weight" in model.get_params():
            variants.append(("engineered_weighted", True, "balanced"))
        if family == "random_forest":
            variants.append(("engineered_smotenc", True, "smotenc"))

        for suffix, engineered, imbalance in variants:
            estimator = clone(model)
            if imbalance == "balanced":
                estimator.set_params(class_weight="balanced")
            pipeline = inference_pipeline(
                estimator,
                engineered=engineered,
                scale=family in {"logistic", "svm_rbf"},
                resample=imbalance == "smotenc",
                seed=SEED,
            )
            results.append(Candidate(family, f"{family}_{suffix}", engineered, imbalance, pipeline))
    return results


def _record(candidate: Candidate, scores: dict, seconds: float) -> dict:
    parameters = candidate.pipeline.named_steps["classifier"].get_params(deep=False)
    return {
        "variant": candidate.variant,
        "family": candidate.family,
        "engineered": candidate.engineered,
        "imbalance": candidate.imbalance,
        "cv_average_precision": float(np.mean(scores["test_ap"])),
        "cv_ap_std": float(np.std(scores["test_ap"])),
        "cv_train_average_precision": float(np.mean(scores["train_ap"])),
        "cv_f2": float(np.mean(scores["test_f2"])),
        "fold_average_precision": list(map(float, scores["test_ap"])),
        "fold_f2": list(map(float, scores["test_f2"])),
        "cv_mean_fit_seconds": float(np.mean(scores["fit_time"])),
        "experiment_seconds": seconds,
        "parameters": {
            key: str(value) if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in parameters.items()
        },
    }


def compare_models(inputs, target, folds) -> tuple[Candidate, list[dict]]:
    evaluated = []
    for candidate in candidates():
        start = perf_counter()
        scores = cross_validate(
            candidate.pipeline,
            inputs,
            target,
            cv=folds,
            scoring=SCORING,
            return_train_score=True,
            error_score="raise",
        )
        record = _record(candidate, scores, perf_counter() - start)
        evaluated.append((candidate, record))
        print(f"{candidate.variant:<36} CV AP {record['cv_average_precision']:.4f}", flush=True)

    for family, search_space in SEARCH_SPACES.items():
        candidate, baseline = max(
            (entry for entry in evaluated if entry[0].family == family),
            key=lambda entry: entry[1]["cv_average_precision"],
        )
        start = perf_counter()
        search = RandomizedSearchCV(
            candidate.pipeline,
            search_space,
            n_iter=8,
            scoring=SCORING,
            cv=folds,
            refit=False,
            return_train_score=True,
            error_score="raise",
            random_state=SEED,
        ).fit(inputs, target)
        index = int(np.argmax(search.cv_results_["mean_test_ap"]))
        params = search.cv_results_["params"][index]
        tuned = replace(
            candidate,
            variant=f"{candidate.variant}_tuned",
            pipeline=clone(candidate.pipeline).set_params(**params),
        )
        scores = {
            metric: [search.cv_results_[f"split{i}_{metric}"][index] for i in range(len(folds))]
            for metric in ("test_ap", "train_ap", "test_f2")
        }
        scores["fit_time"] = [search.cv_results_["mean_fit_time"][index]]
        record = _record(tuned, scores, perf_counter() - start)
        record["search"] = {
            "iterations": 8,
            "baseline_variant": baseline["variant"],
            "best": params,
        }
        evaluated.append((tuned, record))
        print(f"{tuned.variant:<36} CV AP {record['cv_average_precision']:.4f}", flush=True)

    ranked = sorted(evaluated, key=lambda entry: entry[1]["cv_average_precision"], reverse=True)
    return ranked[0][0], [entry[1] for entry in ranked]
