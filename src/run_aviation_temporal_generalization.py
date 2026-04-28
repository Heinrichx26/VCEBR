from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

from decision_band_core import (
    SplitData,
    evaluate_policies_from_scores,
    fit_score_model_from_split,
    temporal_order_index,
)
from risk_data_registry import load_dataset


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_temporal_generalization"
RAW_PATH = RESULTS_DIR / "temporal_generalization_raw.json"
SUMMARY_PATH = RESULTS_DIR / "temporal_generalization_summary.csv"
COMPARISON_PATH = RESULTS_DIR / "temporal_generalization_comparisons.csv"

SCORER_NAME = "lightgbm"
REVIEW_BUDGET = 0.2
POLICIES = (
    "cost_sensitive_auto",
    "cost_sensitive_random_review",
    "optimized_band",
    "cost_sensitive_floor_band",
    "contextual_residual_routing",
)
POLICY_COMPARISONS = (
    ("contextual_residual_routing", 0.2, "cost_sensitive_auto", 0.0),
    ("contextual_residual_routing", 0.2, "optimized_band", 0.2),
    ("contextual_residual_routing", 0.2, "cost_sensitive_floor_band", 0.2),
)
WITHIN_QUARTER_KEYS = (
    "bts_ontime_q1_2024_depdel15_predeparture_sample120k",
    "bts_ontime_q2_2024_depdel15_predeparture_sample120k",
    "bts_ontime_q3_2024_depdel15_predeparture_sample120k",
)


def ci95_half_width(series: pd.Series) -> float:
    if len(series) <= 1:
        return 0.0
    return float(1.96 * series.std(ddof=1) / (len(series) ** 0.5))


def cohort_label(dataset_key: str) -> str:
    if "_q1_" in dataset_key:
        return "Q1 2024"
    if "_q2_" in dataset_key:
        return "Q2 2024"
    if "_q3_" in dataset_key:
        return "Q3 2024"
    return dataset_key


def load_xy(dataset_key: str) -> tuple[pd.DataFrame, pd.Series, str]:
    frame, spec = load_dataset(dataset_key)
    y = (frame[spec.target_col] == spec.positive_label).astype(int)
    x = frame.drop(columns=[spec.target_col])
    return x.reset_index(drop=True), y.reset_index(drop=True), spec.title


def take_ordered_split(
    x: pd.DataFrame,
    y: pd.Series,
    train_fraction: float,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    order = temporal_order_index(x)
    ordered_x = x.iloc[order].reset_index(drop=True)
    ordered_y = y.iloc[order].reset_index(drop=True)
    n_train = int(round(len(ordered_x) * train_fraction))
    n_train = max(1, min(n_train, len(ordered_x) - 1))
    return (
        ordered_x.iloc[:n_train].reset_index(drop=True),
        ordered_y.iloc[:n_train].reset_index(drop=True),
        ordered_x.iloc[n_train:].reset_index(drop=True),
        ordered_y.iloc[n_train:].reset_index(drop=True),
    )


def temporal_split_for_dataset(dataset_key: str) -> tuple[SplitData, str]:
    x, y, title = load_xy(dataset_key)
    x_train, y_train, x_holdout, y_holdout = take_ordered_split(x, y, train_fraction=0.6)
    x_valid, y_valid, x_test, y_test = take_ordered_split(x_holdout, y_holdout, train_fraction=0.5)
    split = SplitData(
        x_train=x_train,
        x_valid=x_valid,
        x_test=x_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
    )
    return split, title


def cross_quarter_split() -> tuple[SplitData, str]:
    x_train, y_train, _ = load_xy(WITHIN_QUARTER_KEYS[0])
    x_valid, y_valid, _ = load_xy(WITHIN_QUARTER_KEYS[1])
    x_test, y_test, _ = load_xy(WITHIN_QUARTER_KEYS[2])
    shared_columns = x_train.columns.tolist()
    x_valid = x_valid.loc[:, shared_columns]
    x_test = x_test.loc[:, shared_columns]

    split = SplitData(
        x_train=x_train,
        x_valid=x_valid,
        x_test=x_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
    )
    return split, "Cross-quarter rolling (Q1 train, Q2 valid, Q3 test)"


def next_quarter_split() -> tuple[SplitData, str]:
    x_q1, y_q1, _ = load_xy(WITHIN_QUARTER_KEYS[0])
    x_q2, y_q2, _ = load_xy(WITHIN_QUARTER_KEYS[1])
    x_train, y_train, x_valid, y_valid = take_ordered_split(x_q1, y_q1, train_fraction=0.8)
    split = SplitData(
        x_train=x_train,
        x_valid=x_valid,
        x_test=x_q2.loc[:, x_train.columns].reset_index(drop=True),
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_q2.reset_index(drop=True),
    )
    return split, "Next-quarter rolling (Q1 early train, Q1 late valid, Q2 test)"


def expanding_history_split() -> tuple[SplitData, str]:
    x_q1, y_q1, _ = load_xy(WITHIN_QUARTER_KEYS[0])
    x_q2, y_q2, _ = load_xy(WITHIN_QUARTER_KEYS[1])
    x_q3, y_q3, _ = load_xy(WITHIN_QUARTER_KEYS[2])
    x_q2_train, y_q2_train, x_q2_valid, y_q2_valid = take_ordered_split(x_q2, y_q2, train_fraction=0.8)

    x_train = pd.concat([x_q1, x_q2_train], axis=0, ignore_index=True)
    y_train = pd.concat([y_q1, y_q2_train], axis=0, ignore_index=True)
    x_valid = x_q2_valid.reset_index(drop=True)
    y_valid = y_q2_valid.reset_index(drop=True)
    x_test = x_q3.loc[:, x_train.columns].reset_index(drop=True)
    y_test = y_q3.reset_index(drop=True)

    split = SplitData(
        x_train=x_train,
        x_valid=x_valid,
        x_test=x_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
    )
    return split, "Expanding-history rolling (Q1 plus early Q2 train, late Q2 valid, Q3 test)"


def collect_runs(smoke: bool = False) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    scenarios: list[tuple[str, str, SplitData]] = []
    within_keys = WITHIN_QUARTER_KEYS[:1] if smoke else WITHIN_QUARTER_KEYS
    for dataset_key in within_keys:
        split, _ = temporal_split_for_dataset(dataset_key)
        scenario_name = f"Within-quarter chronological {cohort_label(dataset_key)}"
        scenarios.append((dataset_key, scenario_name, split))

    cross_split, cross_title = cross_quarter_split()
    scenarios.append(("bts_ontime_q1q2q3_cross_quarter", cross_title, cross_split))
    next_split, next_title = next_quarter_split()
    scenarios.append(("bts_ontime_q1_to_q2_next_quarter", next_title, next_split))
    expanding_split, expanding_title = expanding_history_split()
    scenarios.append(("bts_ontime_q1q2_to_q3_expanding_history", expanding_title, expanding_split))

    rows: list[dict[str, object]] = []
    raw_payload: list[dict[str, object]] = []

    for scenario_key, scenario_title, split in scenarios:
        scored = fit_score_model_from_split(
            split,
            random_state=13,
            scorer_name=SCORER_NAME,
        )
        run_result = evaluate_policies_from_scores(
            scored,
            random_state=13,
            review_budgets=(REVIEW_BUDGET,),
        )
        filtered_results = [
            item
            for item in run_result
            if item["policy"] in POLICIES and item["budget"] in (0.0, REVIEW_BUDGET)
        ]
        raw_payload.append({
            "scenario_key": scenario_key,
            "scenario_title": scenario_title,
            "rows_train": scored.rows_train,
            "rows_valid": scored.rows_valid,
            "rows_test": scored.rows_test,
            "positive_rate_test": scored.positive_rate_test,
            "results": filtered_results,
        })
        for item in filtered_results:
            rows.append({
                "scenario_key": scenario_key,
                "scenario_title": scenario_title,
                "rows_train": scored.rows_train,
                "rows_valid": scored.rows_valid,
                "rows_test": scored.rows_test,
                "positive_rate_test": scored.positive_rate_test,
                **item,
            })

    return raw_payload, rows


def summarize(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(["scenario_key", "scenario_title", "policy", "budget"], dropna=False)
    summary = grouped.agg(
        auto_expected_cost_mean=("auto_expected_cost", "mean"),
        positive_capture_rate_mean=("positive_capture_rate", "mean"),
        review_rate_mean=("review_rate", "mean"),
        automation_rate_mean=("automation_rate", "mean"),
        rows_train=("rows_train", "first"),
        rows_valid=("rows_valid", "first"),
        rows_test=("rows_test", "first"),
        positive_rate_test=("positive_rate_test", "first"),
        floor_feasible=("floor_feasible", "first"),
    ).reset_index()

    comparison_rows: list[dict[str, object]] = []
    for scenario_key, group in frame.groupby("scenario_key", dropna=False):
        scenario_title = str(group["scenario_title"].iloc[0])
        lookup = {
            (str(row["policy"]), float(row["budget"])): row
            for _, row in group.iterrows()
        }
        for left_policy, left_budget, right_policy, right_budget in POLICY_COMPARISONS:
            left_row = lookup.get((left_policy, float(left_budget)))
            right_row = lookup.get((right_policy, float(right_budget)))
            if left_row is None or right_row is None:
                continue

            comparison_rows.append({
                "scenario_key": scenario_key,
                "scenario_title": scenario_title,
                "left_policy": left_policy,
                "left_budget": float(left_budget),
                "right_policy": right_policy,
                "right_budget": float(right_budget),
                "cost_delta_mean": float(left_row["auto_expected_cost"] - right_row["auto_expected_cost"]),
                "cost_delta_ci95": 0.0,
                "capture_delta_mean": float(left_row["positive_capture_rate"] - right_row["positive_capture_rate"]),
                "capture_delta_ci95": 0.0,
                "review_delta_mean": float(left_row["review_rate"] - right_row["review_rate"]),
                "review_delta_ci95": 0.0,
            })

    comparisons = pd.DataFrame(comparison_rows)
    if not comparisons.empty:
        for metric in ("cost_delta", "capture_delta", "review_delta"):
            comparisons[f"{metric}_ci95_low"] = comparisons[f"{metric}_mean"] - comparisons[f"{metric}_ci95"]
            comparisons[f"{metric}_ci95_high"] = comparisons[f"{metric}_mean"] + comparisons[f"{metric}_ci95"]

    return summary, comparisons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_payload, rows = collect_runs(smoke=args.smoke)
    RAW_PATH.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary, comparisons = summarize(rows)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    comparisons.to_csv(COMPARISON_PATH, index=False, encoding="utf-8-sig")

    display = summary[summary["policy"].isin(POLICIES)][
        [
            "scenario_title",
            "policy",
            "budget",
            "auto_expected_cost_mean",
            "positive_capture_rate_mean",
            "review_rate_mean",
        ]
    ].sort_values(["scenario_title", "budget", "policy"])
    print(display.to_string(index=False))
    print(f"\nWrote: {RAW_PATH}")
    print(f"Wrote: {SUMMARY_PATH}")
    print(f"Wrote: {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
