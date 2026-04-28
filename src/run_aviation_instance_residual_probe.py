from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from decision_band_core import (
    SplitData,
    binary_metrics,
    build_conditional_positive_instance_policy_outputs,
    build_instance_residual_policy_outputs,
    evaluate_policies_from_scores,
    fit_score_model_from_split,
    optimize_cost_sensitive_single_threshold,
    temporal_order_index,
)
from risk_data_registry import load_dataset


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_instance_residual_probe"
SUMMARY_PATH = RESULTS_DIR / "probe_summary.csv"

SCORER_NAME = "lightgbm"
REVIEW_BUDGET = 0.2
POLICIES = (
    "cost_sensitive_auto",
    "contextual_residual_routing",
    "instance_residual_routing",
    "conditional_positive_instance_routing",
)


def load_xy(dataset_key: str) -> tuple[pd.DataFrame, pd.Series]:
    frame, spec = load_dataset(dataset_key)
    y = (frame[spec.target_col] == spec.positive_label).astype(int)
    x = frame.drop(columns=[spec.target_col])
    return x.reset_index(drop=True), y.reset_index(drop=True)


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


def build_scenarios() -> list[tuple[str, SplitData]]:
    scenarios: list[tuple[str, SplitData]] = []

    x_q2, y_q2 = load_xy("bts_ontime_q2_2024_depdel15_predeparture_sample120k")
    x_train, y_train, x_holdout, y_holdout = take_ordered_split(x_q2, y_q2, train_fraction=0.6)
    x_valid, y_valid, x_test, y_test = take_ordered_split(x_holdout, y_holdout, train_fraction=0.5)
    scenarios.append((
        "Within-quarter chronological Q2 2024",
        SplitData(x_train=x_train, x_valid=x_valid, x_test=x_test, y_train=y_train, y_valid=y_valid, y_test=y_test),
    ))

    x_q1, y_q1 = load_xy("bts_ontime_q1_2024_depdel15_predeparture_sample120k")
    q1_order = temporal_order_index(x_q1)
    x_q1 = x_q1.iloc[q1_order].reset_index(drop=True)
    y_q1 = y_q1.iloc[q1_order].reset_index(drop=True)
    q1_cut = int(round(len(x_q1) * 0.8))
    x_q2_full, y_q2_full = load_xy("bts_ontime_q2_2024_depdel15_predeparture_sample120k")
    scenarios.append((
        "Next-quarter rolling (Q1 early train, Q1 late valid, Q2 test)",
        SplitData(
            x_train=x_q1.iloc[:q1_cut].reset_index(drop=True),
            x_valid=x_q1.iloc[q1_cut:].reset_index(drop=True),
            x_test=x_q2_full.reset_index(drop=True),
            y_train=y_q1.iloc[:q1_cut].reset_index(drop=True),
            y_valid=y_q1.iloc[q1_cut:].reset_index(drop=True),
            y_test=y_q2_full.reset_index(drop=True),
        ),
    ))

    x_q1_full, y_q1_full = load_xy("bts_ontime_q1_2024_depdel15_predeparture_sample120k")
    x_q2_full, y_q2_full = load_xy("bts_ontime_q2_2024_depdel15_predeparture_sample120k")
    x_q3_full, y_q3_full = load_xy("bts_ontime_q3_2024_depdel15_predeparture_sample120k")
    scenarios.append((
        "Cross-quarter rolling (Q1 train, Q2 valid, Q3 test)",
        SplitData(
            x_train=x_q1_full,
            x_valid=x_q2_full,
            x_test=x_q3_full,
            y_train=y_q1_full,
            y_valid=y_q2_full,
            y_test=y_q3_full,
        ),
    ))

    return scenarios


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for scenario_name, split in build_scenarios():
        scored = fit_score_model_from_split(split, random_state=13, scorer_name=SCORER_NAME)
        results = evaluate_policies_from_scores(
            scored,
            random_state=13,
            review_budgets=(REVIEW_BUDGET,),
        )
        threshold, _ = optimize_cost_sensitive_single_threshold(scored.y_valid, scored.valid_score)
        valid_auto = binary_metrics(scored.y_valid, scored.valid_score, decision_threshold=threshold)
        floor = float(valid_auto["baseline_positive_recall"])

        instance_outputs = build_instance_residual_policy_outputs(
            scored=scored,
            random_state=13,
            budget=REVIEW_BUDGET,
            decision_threshold=threshold,
            positive_capture_floor=floor,
        )
        instance_metrics = dict(instance_outputs["test_metrics"])
        instance_metrics.pop("decision_threshold", None)
        instance_outputs.pop("review_mask", None)
        instance_outputs.pop("test_metrics", None)
        results.append({
            "policy": "instance_residual_routing",
            "budget": float(REVIEW_BUDGET),
            "constraint_source": "cost_sensitive_auto",
            **instance_outputs,
            **instance_metrics,
        })

        conditional_outputs = build_conditional_positive_instance_policy_outputs(
            scored=scored,
            random_state=13,
            budget=REVIEW_BUDGET,
            decision_threshold=threshold,
            positive_capture_floor=floor,
        )
        conditional_metrics = dict(conditional_outputs["test_metrics"])
        conditional_metrics.pop("decision_threshold", None)
        conditional_outputs.pop("review_mask", None)
        conditional_outputs.pop("test_metrics", None)
        results.append({
            "policy": "conditional_positive_instance_routing",
            "budget": float(REVIEW_BUDGET),
            "constraint_source": "cost_sensitive_auto",
            **conditional_outputs,
            **conditional_metrics,
        })

        for item in results:
            if item["policy"] not in POLICIES:
                continue
            rows.append({
                "scenario": scenario_name,
                "policy": item["policy"],
                "expected_cost": float(item["auto_expected_cost"]),
                "positive_capture_rate": float(item["positive_capture_rate"]),
                "review_rate": float(item["review_rate"]),
                "floor_feasible": item.get("floor_feasible"),
                "test_positive_review_count": item.get("test_positive_review_count"),
                "used_instance_positive_queue": item.get("used_instance_positive_queue"),
            })

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print(f"\nWrote: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
