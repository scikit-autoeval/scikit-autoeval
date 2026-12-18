# Authors: The scikit-autoeval developers
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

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


@dataclass
class MethodSummary:
    name: str
    mean: float
    std: Optional[float]
    color: str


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


def evaluate_deterministic_methods(
    x_source_raw: pd.DataFrame,
    y_source: pd.Series,
    x_target_raw: pd.DataFrame,
    target_f1: float,
    model: Any,
) -> Dict[str, float]:
    from skeval.evaluators.agreement import AgreementEvaluator
    from skeval.evaluators.confidence import ConfidenceThresholdEvaluator

    cv_scores = cross_validate(
        clone(model),
        x_source_raw,
        y_source,
        cv=5,
        scoring={"f1_macro": "f1_macro"},
        n_jobs=1,
    )
    cv_f1 = float(np.mean(cv_scores["test_f1_macro"]))

    results = {"Cross-validation": abs(cv_f1 - target_f1)}

    confidence_evaluator = ConfidenceThresholdEvaluator(
        model=clone(model), scorer=SCORERS
    )
    confidence_evaluator.fit(x_source_raw, y_source)
    confidence_estimated = confidence_evaluator.estimate(
        x_target_raw, threshold=0.80, limit_to_top_class=True
    )
    results["ConfidenceThresholdEvaluator"] = abs(
        float(confidence_estimated["f1_macro"]) - target_f1
    )

    agreement_evaluator = AgreementEvaluator(
        model=clone(model),
        sec_model=make_pipeline(KNNImputer(n_neighbors=5), GaussianNB()),
        scorer=SCORERS,
    )
    agreement_evaluator.fit(x_source_raw, y_source)
    agreement_estimated = agreement_evaluator.estimate(x_target_raw)
    results["AgreementEvaluator"] = abs(
        float(agreement_estimated["f1_macro"]) - target_f1
    )
    return results


def evaluate_stochastic_methods(
    x_source_raw: pd.DataFrame,
    y_source: pd.Series,
    x_target_raw: pd.DataFrame,
    target_f1: float,
    model: Any,
    random_state: int,
) -> Dict[str, float]:
    from skeval.evaluators.regression import RegressionEvaluator
    from skeval.evaluators.regression_noise import RegressionNoiseEvaluator
    from skeval.evaluators.shap import ShapEvaluator

    regression_evaluator = RegressionEvaluator(
        model=clone(model),
        scorer=SCORERS,
        random_state=random_state,
    )
    regression_evaluator.fit([x_source_raw], [y_source], n_splits=100)
    regression_estimated = regression_evaluator.estimate(x_target_raw)

    noise_evaluator = RegressionNoiseEvaluator(
        model=clone(model),
        scorer=SCORERS,
        random_state=random_state,
    )
    noise_evaluator.fit(
        [x_source_raw],
        [y_source],
        n_splits=5,
        noise_cfg={"start": 80, "end": 100, "step": 5},
    )
    noise_estimated = noise_evaluator.estimate(x_target_raw)

    shap_evaluator = ShapEvaluator(
        model=clone(model),
        scorer=SCORERS,
        inner_clf=XGBClassifier(random_state=SEED),
    )
    shap_evaluator.fit(x_source_raw, y_source)
    np.random.seed(random_state)
    shap_estimated = shap_evaluator.estimate(x_target_raw, n_pred=79)

    return {
        "RegressionEvaluator": abs(float(regression_estimated["f1_macro"]) - target_f1),
        "RegressionNoiseEvaluator": abs(float(noise_estimated["f1_macro"]) - target_f1),
        "ShapEvaluator": abs(float(shap_estimated["f1_macro"]) - target_f1),
    }


def summarize_errors(errors: List[float]) -> Tuple[float, Optional[float]]:
    if not errors:
        raise ValueError("At least one execution result is required.")

    mean = float(np.mean(errors))
    std = float(np.std(errors, ddof=1)) if len(errors) > 1 else None
    return mean, std


def run_repeated_benchmark(
    n_runs: int,
) -> Tuple[List[MethodSummary], Dict[str, List[float]]]:
    x_source_raw, y_source, x_target_raw, y_target = load_cohorts()
    model = make_pipeline(
        KNNImputer(n_neighbors=5),
        XGBClassifier(random_state=SEED),
    )

    reference_model = clone(model).fit(x_source_raw, y_source)
    target_f1 = SCORERS["f1_macro"](y_target, reference_model.predict(x_target_raw))
    deterministic_errors = evaluate_deterministic_methods(
        x_source_raw,
        y_source,
        x_target_raw,
        target_f1,
        model,
    )

    stochastic_names = [
        "RegressionEvaluator",
        "RegressionNoiseEvaluator",
        "ShapEvaluator",
    ]
    stochastic_errors = {name: [] for name in stochastic_names}
    for run_index in range(n_runs):
        run_errors = evaluate_stochastic_methods(
            x_source_raw,
            y_source,
            x_target_raw,
            target_f1,
            model,
            random_state=SEED + run_index,
        )
        for name in stochastic_names:
            stochastic_errors[name].append(run_errors[name])

    summaries = []
    for name in COLORS:
        if name in deterministic_errors:
            summaries.append(
                MethodSummary(name, deterministic_errors[name], None, COLORS[name])
            )
        else:
            mean, std = summarize_errors(stochastic_errors[name])
            summaries.append(MethodSummary(name, mean, std, COLORS[name]))
    return summaries, stochastic_errors


def create_plot(results: List[MethodSummary], output_path: Path, n_runs: int) -> None:
    fig, ax = plt.subplots(figsize=(15.48, 7.69))
    bars = ax.bar(
        range(len(results)),
        [result.mean for result in results],
        color=[result.color for result in results],
        width=0.72,
    )

    for bar, result in zip(bars, results):
        value = result.mean
        label = f"{value:.3f}"
        if result.std is not None:
            ax.errorbar(
                bar.get_x() + bar.get_width() / 2,
                value,
                yerr=result.std,
                fmt="none",
                ecolor="black",
                capsize=5,
            )
            value += result.std
            label = f"{result.mean:.3f} ± {result.std:.3f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            label,
            ha="center",
            va="bottom",
            fontsize=20,
        )

    ax.set_ylabel("Absolute error (F1 Macro)", fontsize=24)
    upper_limit = max(
        0.25,
        math.ceil(
            (max(result.mean + (result.std or 0.0) for result in results) + 0.15) / 0.05
        )
        * 0.05,
    )
    ax.set_ylim(0, upper_limit)
    ax.set_yticks(
        [round(step * 0.05, 2) for step in range(int(upper_limit / 0.05) + 1)]
    )
    ax.set_xticks([])
    ax.set_title(
        "Stochastic methods: mean ± sample SD; "
        f"deterministic methods shown once (stochastic n={n_runs})",
        fontsize=18,
        pad=24,
    )
    ax.tick_params(axis="y", labelsize=18)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)

    legend_order = [0, 1, 2, 3, 4, 5]
    ax.legend(
        [bars[index] for index in legend_order],
        [results[index].name for index in legend_order],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        fontsize=20,
        frameon=True,
        columnspacing=1.8,
        handletextpad=0.8,
    )

    fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.24)
    fig.savefig(output_path, dpi=100, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def parse_run_count(value: str) -> int:
    try:
        n_runs = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Run count must be an integer.") from exc
    if n_runs < 2:
        raise argparse.ArgumentTypeError(
            "At least two runs are required to calculate sample standard deviation."
        )
    return n_runs


def save_results(results: List[MethodSummary], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["name", "mean", "std"],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "name": result.name,
                    "mean": result.mean,
                    "std": "" if result.std is None else result.std,
                }
            )


def load_results(input_path: Path) -> List[MethodSummary]:
    with input_path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames != ["name", "mean", "std"]:
            raise argparse.ArgumentTypeError(
                "Results CSV must contain name, mean and std columns."
            )

        results = []
        for row in reader:
            name = row["name"]
            if name not in COLORS:
                raise argparse.ArgumentTypeError(
                    f"Unknown benchmark method in results CSV: {name}"
                )
            std_text = row["std"].strip()
            results.append(
                MethodSummary(
                    name=name,
                    mean=float(row["mean"]),
                    std=None if not std_text else float(std_text),
                    color=COLORS[name],
                )
            )
    if not results:
        raise argparse.ArgumentTypeError("Results CSV contains no benchmark results.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the evaluators and plot their F1 Macro absolute errors."
    )
    parser.add_argument(
        "--runs",
        type=parse_run_count,
        default=30,
        help="Number of stochastic evaluator runs (default: 30; minimum: 2).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("f1_macro-plot.png"),
        help="Output image path (default: f1_macro-plot.png).",
    )
    parser.add_argument(
        "--save-csv",
        type=Path,
        help="Save benchmark summaries to CSV (default: no CSV file).",
    )
    parser.add_argument(
        "--from-csv",
        type=Path,
        help="Generate only the plot from a previous benchmark CSV.",
    )
    args = parser.parse_args()

    if args.from_csv:
        results = load_results(args.from_csv)
        n_runs = args.runs
        create_plot(results, args.output, n_runs)
        print(f"Generated plot from {args.from_csv}: {args.output}")
        for result in results:
            if result.std is None:
                print(f"{result.name}: {result.mean:.3f} (single deterministic run)")
            else:
                print(
                    f"{result.name}: mean={result.mean:.3f}, "
                    f"sample_std={result.std:.3f}"
                )
        return

    results, run_errors = run_repeated_benchmark(args.runs)
    create_plot(results, args.output, args.runs)
    if args.save_csv:
        save_results(results, args.save_csv)

    print("Individual stochastic-run absolute errors (seed = 42 + run index):")
    print("run\tseed\t" + "\t".join(run_errors))
    for run_index in range(args.runs):
        values = [f"{run_errors[name][run_index]:.6f}" for name in run_errors]
        print(f"{run_index + 1}\t{SEED + run_index}\t" + "\t".join(values))

    print("\nSummary:")
    for result in results:
        if result.std is None:
            print(f"{result.name}: {result.mean:.3f} (single deterministic run)")
        else:
            print(
                f"{result.name}: mean={result.mean:.3f}, "
                f"sample_std={result.std:.3f}, n={args.runs}"
            )


if __name__ == "__main__":
    main()
