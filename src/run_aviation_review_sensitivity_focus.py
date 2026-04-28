from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from decision_band_core import evaluate_policies_from_scores, evaluate_policy_sensitivity_from_scores, fit_score_model
from risk_data_registry import get_dataset_keys, load_dataset


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_review_sensitivity_focus"
RAW_PATH = RESULTS_DIR / "review_sensitivity_focus_raw.json"
SUMMARY_PATH = RESULTS_DIR / "review_sensitivity_focus_summary.csv"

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
POLICIES = ("cost_sensitive_auto", "cost_sensitive_floor_band", "contextual_residual_routing")
SCENARIOS = (
    ("moderate", 0.05, 0.95),
    ("stressed", 0.10, 0.90),
)


def collect_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    raw_payload: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []

    for key in get_dataset_keys(task_family="aviation", smoke_only=True):
        frame, spec = load_dataset(key)
        y = (frame[spec.target_col] == spec.positive_label).astype(int)
        x = frame.drop(columns=[spec.target_col])

        for seed in SEEDS:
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
                for scenario_name, review_unit_cost, review_accuracy in SCENARIOS:
                    rows.append({
                        "dataset_key": key,
                        "dataset_title": spec.title,
                        "seed": seed,
                        "policy": item["policy"],
                        "scenario": scenario_name,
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
            ["dataset_key", "dataset_title", "policy", "scenario", "review_unit_cost", "review_accuracy"],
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
        .sort_values(["dataset_key", "scenario", "policy"])
    )
    return summary


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_payload, rows = collect_rows()
    RAW_PATH.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = summarize(rows)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print(f"\nWrote: {RAW_PATH}")
    print(f"Wrote: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
