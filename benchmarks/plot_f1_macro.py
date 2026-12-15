# Authors: The scikit-autoeval developers
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import math
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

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
COLORS = {
    "Cross-validation": "#6c757d",
    "ConfidenceThresholdEvaluator": "#d62728",
    "RegressionEvaluator": "#1f77b4",
    "RegressionNoiseEvaluator": "#ff7f0e",
    "AgreementEvaluator": "#9467bd",
    "ShapEvaluator": "#2ca02c",
}


def load_cohorts() -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    source = pd.read_csv(DATA_DIR / "geriatria-controle-alzheimerLabel.csv")
    target = pd.read_csv(DATA_DIR / "neurologia-controle-alzheimerLabel.csv")

    source_features = [column for column in source.columns if column != LABEL]
    target_features = [column for column in target.columns if column != LABEL]
    if set(source_features) != set(target_features):
        raise ValueError("The source and target cohorts must have the same features.")

    return (
        source.loc[:, source_features],
        source[LABEL],
        target.loc[:, source_features],
        target[LABEL],
    )


def evaluate_methods() -> List[Tuple[str, float, str]]:
    np.random.seed(SEED)
    x_source_raw, y_source, x_target_raw, y_target = load_cohorts()

    model = make_pipeline(
        KNNImputer(n_neighbors=5),
        XGBClassifier(random_state=SEED),
    )

    cv_scores = cross_validate(
        clone(model),
        x_source_raw,
        y_source,
        cv=5,
        scoring={"f1_macro": "f1_macro"},
        n_jobs=1,
    )
    cv_f1 = float(np.mean(cv_scores["test_f1_macro"]))

    reference_model = clone(model).fit(x_source_raw, y_source)
    target_f1 = SCORERS["f1_macro"](
        y_target, reference_model.predict(x_target_raw)
    )
    results = [
        ("Cross-validation", abs(cv_f1 - target_f1)),
    ]

    methods = [
        (
            "ConfidenceThresholdEvaluator",
            ConfidenceThresholdEvaluator(model=clone(model), scorer=SCORERS),
            (x_source_raw, y_source),
            {},
            {"threshold": 0.80, "limit_to_top_class": True},
        ),
        (
            "RegressionEvaluator",
            RegressionEvaluator(model=clone(model), scorer=SCORERS),
            ([x_source_raw], [y_source]),
            {"n_splits": 100},
            {},
        ),
        (
            "RegressionNoiseEvaluator",
            RegressionNoiseEvaluator(model=clone(model), scorer=SCORERS),
            ([x_source_raw], [y_source]),
            {
                "n_splits": 5,
                "noise_cfg": {"start": 80, "end": 100, "step": 5},
            },
            {},
        ),
        (
            "AgreementEvaluator",
            AgreementEvaluator(
                model=clone(model),
                sec_model=clone(model),
                scorer=SCORERS,
            ),
            (x_source_raw, y_source),
            {},
            {},
        ),
        (
            "ShapEvaluator",
            ShapEvaluator(
                model=clone(model),
                scorer=SCORERS,
                inner_clf=XGBClassifier(random_state=SEED),
            ),
            (x_source_raw, y_source),
            {},
            {"n_pred": 79},
        ),
    ]

    for name, evaluator, fit_args, fit_kwargs, estimate_kwargs in methods:
        evaluator.fit(*fit_args, **fit_kwargs)
        estimated = evaluator.estimate(x_target_raw, **estimate_kwargs)
        results.append(
            (name, abs(float(estimated["f1_macro"]) - target_f1))
        )

    return [(name, error, COLORS[name]) for name, error in results]


def create_plot(results: List[Tuple[str, float, str]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15.48, 7.69))
    bars = ax.bar(
        range(len(results)),
        [value for _, value, _ in results],
        color=[color for _, _, color in results],
        width=0.72,
    )

    for bar, (_, value, _) in zip(bars, results):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=16,
        )

    ax.set_ylabel("Absolute error (F1 Macro)", fontsize=20)
    upper_limit = max(
        0.25,
        math.ceil((max(value for _, value, _ in results) + 0.15) / 0.05) * 0.05,
    )
    ax.set_ylim(0, upper_limit)
    ax.set_yticks(
        [round(step * 0.05, 2) for step in range(int(upper_limit / 0.05) + 1)]
    )
    ax.set_xticks([])
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)

    legend_order = [0, 1, 2, 3, 4, 5]
    ax.legend(
        [bars[index] for index in legend_order],
        [results[index][0] for index in legend_order],
        loc="upper right",
        ncol=3,
        fontsize=17,
        frameon=True,
    )

    fig.subplots_adjust(left=0.063, right=0.993, top=0.974, bottom=0.033)
    fig.savefig(output_path, dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the evaluators and plot their F1 Macro absolute errors."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("f1_macro-plot.png"),
        help="Output image path (default: f1_macro-plot.png).",
    )
    args = parser.parse_args()
    results = evaluate_methods()
    create_plot(results, args.output)
    for name, error, _ in results:
        print(f"{name}: {error:.3f}")


if __name__ == "__main__":
    main()
