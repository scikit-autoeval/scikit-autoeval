# Authors: The scikit-autoeval developers
# SPDX-License-Identifier: BSD-3-Clause
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import GaussianNB

from skeval.evaluators.agreement import AgreementEvaluator
from skeval.evaluators.confidence import ConfidenceThresholdEvaluator
from skeval.evaluators.regression import RegressionEvaluator
from skeval.evaluators.regression_noise import RegressionNoiseEvaluator
from skeval.evaluators.shap import ShapEvaluator


SEED = 42
LABEL = "Alzheimer"
DATA_DIR = Path(__file__).resolve().parents[1] / "skeval" / "datasets"
SCORERS = {
    "accuracy": accuracy_score,
    "f1_macro": lambda y_true, y_pred: f1_score(
        y_true, y_pred, average="macro", zero_division=0
    ),
}


def load_cohorts() -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    source = pd.read_csv(DATA_DIR / "geriatria-controle-alzheimerLabel.csv")
    target = pd.read_csv(DATA_DIR / "neurologia-controle-alzheimerLabel.csv")

    source_features = [column for column in source.columns if column != LABEL]
    target_features = [column for column in target.columns if column != LABEL]
    if set(source_features) != set(target_features):
        raise ValueError("The 2008 and 2014 cohorts must have the same features.")

    x_source = source.loc[:, source_features]
    y_source = source[LABEL]
    x_target = target.loc[:, source_features]
    y_target = target[LABEL]
    if set(y_source.unique()) != {0, 1} or set(y_target.unique()) != {0, 1}:
        raise ValueError("The Alzheimer label must be binary and encoded as 0/1.")

    return x_source, y_source, x_target, y_target


def score_predictions(y_true: Any, y_pred: Any) -> Dict[str, float]:
    return {
        name: float(scorer(y_true, y_pred))
        for name, scorer in SCORERS.items()
    }


def main() -> None:
    np.random.seed(SEED)
    x_source_raw, y_source, x_target_raw, y_target = load_cohorts()
    imputer = SimpleImputer(strategy="median")
    x_source = imputer.fit_transform(x_source_raw)
    x_target = imputer.transform(x_target_raw)
    model = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=1
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_validate(
        make_pipeline(SimpleImputer(strategy="median"), clone(model)),
        x_source_raw,
        y_source,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        n_jobs=1,
    )
    source_cv = {
        metric: float(np.mean(cv_scores["test_" + metric]))
        for metric in SCORERS
    }

    methods = [
        (
            "confidence",
            ConfidenceThresholdEvaluator(
                model=clone(model), scorer=SCORERS
            ),
            (x_source, y_source),
            {},
            {"threshold": 0.65},
        ),
        (
            "agreement",
            AgreementEvaluator(
                model=clone(model),
                sec_model=GaussianNB(),
                scorer=SCORERS,
            ),
            (x_source, y_source),
            {},
            {},
        ),
        (
            "regression",
            RegressionEvaluator(
                model=clone(model),
                scorer=SCORERS,
            ),
            ([x_source], [y_source]),
            {},
            {},
        ),
        (
            "regression_noise",
            RegressionNoiseEvaluator(
                model=clone(model),
                scorer=SCORERS,
            ),
            ([x_source], [y_source]),
            {"noise_cfg": {"start": 10, "end": 90, "step": 40}},
            {},
        ),
        (
            "shap",
            ShapEvaluator(
                model=clone(model),
                scorer=SCORERS,
            ),
            (x_source, y_source),
            {},
            {"n_pred": 30},
        ),
    ]

    rows = []
    for name, evaluator, fit_args, fit_kwargs, estimate_kwargs in methods:
        evaluator.fit(*fit_args, **fit_kwargs)
        estimated = evaluator.estimate(x_target, **estimate_kwargs)
        target_scores = score_predictions(
            y_target, evaluator.model.predict(x_target)
        )
        rows.append(
            {
                "technique": name,
                "estimated_accuracy": estimated["accuracy"],
                "target_accuracy": target_scores["accuracy"],
                "accuracy_abs_error": abs(
                    estimated["accuracy"] - target_scores["accuracy"]
                ),
                "estimated_f1_macro": estimated["f1_macro"],
                "target_f1_macro": target_scores["f1_macro"],
                "f1_macro_abs_error": abs(
                    estimated["f1_macro"] - target_scores["f1_macro"]
                ),
            }
        )

    print("Cross-domain shift: Alzheimer, train=geriatrics, target=neurology")
    print(
        "Samples: {} -> {}; Alzheimer prevalence: {:.3f} -> {:.3f}".format(
            len(y_source),
            len(y_target),
            float(y_source.mean()),
            float(y_target.mean()),
        )
    )
    print(
        "Source 5-fold CV: accuracy={:.3f}, macro-F1={:.3f}".format(
            source_cv["accuracy"], source_cv["f1_macro"]
        )
    )
    print(
        pd.DataFrame(rows).to_string(
            index=False, float_format=lambda value: "{:.3f}".format(value)
        )
    )


if __name__ == "__main__":
    main()
