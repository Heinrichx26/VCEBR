from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from decision_band_core import evaluate_policies_from_scores, evaluate_policy_sensitivity_from_scores, fit_score_model
from risk_data_registry import get_dataset_keys, load_dataset


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_review_sensitivity"
RAW_PATH = RESULTS_DIR / "review_sensitivity_raw.json"
SUMMARY_PATH = RESULTS_DIR / "review_sensitivity_summary.csv"

SEEDS = (
    13,
    29,
    47,
    71,
    101,
    131,
    167,
    199,
    239,
    277,
    313,
    353,
    389,
    431,
    463,
    509,
    547,
    593,
    631,
    673,
)
POLICIES = ("cost_sensitive_auto", "optimized_band", "cost_sensitive_floor_band", "contextual_residual_routing")
REVIEW_UNIT_COSTS = (0.00, 0.02, 0.05, 0.10)
REVIEW_ACCURACIES = (1.00, 0.98, 0.95, 0.90)


def collect_rows(dataset_keys: tuple[str, ...] | None = None, seeds: tuple[int, ...] | None = None) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if dataset_keys is None:
        dataset_keys = tuple(get_dataset_keys(task_family="aviation", smoke_only=True))
    if seeds is None:
        seeds = SEEDS

    raw_payload: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []

    for key in dataset_keys:
        frame, spec = load_dataset(key)
        y = (frame[spec.target_col] == spec.positive_label).astype(int)
        x = frame.drop(columns=[spec.target_col])

        for seed in seeds:
            scored = fit_score_model(
                x,
                y,
                random_state=seed,
                scorer_name="lightgbm",
            )
            results = evaluate_policies_from_scores(
                scored,
                random_state=seed,
                review_budgets=(0.2,),
            )
            selected_results = [item for item in results if item["policy"] in POLICIES]
            raw_payload.append({
                "dataset_key": key,
                "dataset_title": spec.title,
                "seed": seed,
                "results": selected_results,
            })

            for item in selected_results:
                for review_unit_cost in REVIEW_UNIT_COSTS:
                    for review_accuracy in REVIEW_ACCURACIES:
                        rows.append({
                            "dataset_key": key,
                            "dataset_title": spec.title,
                            "seed": seed,
                            "policy": item["policy"],
                            "review_unit_cost": float(review_unit_cost),
                            "review_accuracy": float(review_accuracy),
                            "sensitivity_expected_cost": evaluate_policy_sensitivity_from_scores(
                                y_true=scored.y_test,
                                score=scored.test_score,
                                policy_name=str(item["policy"]),
                                policy_metrics=item,
                                review_unit_cost=review_unit_cost,
                                review_accuracy=review_accuracy,
                                scored=scored,
                                random_state=seed,
                            ),
                            "auto_expected_cost": float(item["auto_expected_cost"]),
                            "positive_capture_rate": float(item["positive_capture_rate"]),
                            "review_rate": float(item["review_rate"]),
                        })

    return raw_payload, rows


def summarize(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    summary = (
        frame.groupby(
            ["dataset_key", "dataset_title", "policy", "review_unit_cost", "review_accuracy"],
            dropna=False,
        )
        .agg(
            sensitivity_expected_cost_mean=("sensitivity_expected_cost", "mean"),
            sensitivity_expected_cost_std=("sensitivity_expected_cost", "std"),
            auto_expected_cost_mean=("auto_expected_cost", "mean"),
            positive_capture_rate_mean=("positive_capture_rate", "mean"),
            review_rate_mean=("review_rate", "mean"),
            n_runs=("seed", "count"),
        )
        .reset_index()
        .sort_values(["dataset_key", "review_unit_cost", "review_accuracy", "policy"])
    )
    return summary


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_payload, rows = collect_rows()
    RAW_PATH.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = summarize(rows)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    display = summary[
        summary["review_unit_cost"].isin([0.00, 0.05])
        & summary["review_accuracy"].isin([1.00, 0.95, 0.90])
    ]
    print(display.to_string(index=False))
    print(f"\nWrote: {RAW_PATH}")
    print(f"Wrote: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
