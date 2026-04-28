from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from decision_band_core import run_single_experiment
from risk_data_registry import get_dataset_keys, load_dataset


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_strict_budget"
RAW_PATH = RESULTS_DIR / "multi_seed_raw_results.json"
SUMMARY_CSV_PATH = RESULTS_DIR / "strict_budget_summary.csv"
COMPARISON_CSV_PATH = RESULTS_DIR / "strict_budget_comparison.csv"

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
POLICIES = (
    "optimized_band",
    "strict_optimized_band",
    "cost_sensitive_floor_band",
    "strict_cost_sensitive_floor_band",
)


def collect_runs() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    raw_payload: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []

    for key in get_dataset_keys(task_family="aviation", smoke_only=True):
        frame, spec = load_dataset(key)
        y = (frame[spec.target_col] == spec.positive_label).astype(int)
        x = frame.drop(columns=[spec.target_col])

        for seed in SEEDS:
            run_result = run_single_experiment(
                x,
                y,
                random_state=seed,
                review_budgets=(0.2,),
                scorer_name="lightgbm",
            )
            filtered_results = [item for item in run_result["results"] if item["policy"] in POLICIES]
            raw_payload.append({
                "dataset_key": key,
                "dataset_title": spec.title,
                "seed": seed,
                "results": filtered_results,
            })

            for item in filtered_results:
                rows.append({
                    "dataset_key": key,
                    "dataset_title": spec.title,
                    "seed": seed,
                    **item,
                })

    return raw_payload, rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_payload, rows = collect_runs()
    RAW_PATH.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    frame = pd.DataFrame(rows)
    summary = (
        frame.groupby(["dataset_key", "dataset_title", "policy"])
        .agg(
            auto_expected_cost_mean=("auto_expected_cost", "mean"),
            auto_expected_cost_std=("auto_expected_cost", "std"),
            positive_capture_rate_mean=("positive_capture_rate", "mean"),
            positive_capture_rate_std=("positive_capture_rate", "std"),
            review_rate_mean=("review_rate", "mean"),
            review_rate_std=("review_rate", "std"),
            review_count_mean=("review_count", "mean"),
        )
        .reset_index()
        .sort_values(["dataset_key", "policy"])
    )
    summary.to_csv(SUMMARY_CSV_PATH, index=False, encoding="utf-8-sig")

    comparison_rows: list[dict[str, object]] = []
    for dataset_key, dataset_frame in frame.groupby("dataset_key"):
        pivot = dataset_frame.pivot_table(
            index="seed",
            columns="policy",
            values=["auto_expected_cost", "positive_capture_rate", "review_rate"],
        )
        for base_policy, strict_policy in (
            ("optimized_band", "strict_optimized_band"),
            ("cost_sensitive_floor_band", "strict_cost_sensitive_floor_band"),
        ):
            comparison_rows.append({
                "dataset_key": dataset_key,
                "base_policy": base_policy,
                "strict_policy": strict_policy,
                "cost_delta_mean": float((pivot[("auto_expected_cost", strict_policy)] - pivot[("auto_expected_cost", base_policy)]).mean()),
                "capture_delta_mean": float((pivot[("positive_capture_rate", strict_policy)] - pivot[("positive_capture_rate", base_policy)]).mean()),
                "review_rate_delta_mean": float((pivot[("review_rate", strict_policy)] - pivot[("review_rate", base_policy)]).mean()),
            })
    comparisons = pd.DataFrame(comparison_rows)
    comparisons.to_csv(COMPARISON_CSV_PATH, index=False, encoding="utf-8-sig")

    print(summary.to_string(index=False))
    print(f"\nWrote: {RAW_PATH}")
    print(f"Wrote: {SUMMARY_CSV_PATH}")
    print(f"Wrote: {COMPARISON_CSV_PATH}")


if __name__ == "__main__":
    main()
