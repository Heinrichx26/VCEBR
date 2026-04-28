from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from decision_band_core import (
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST,
    build_dual_queue_review_mask,
    evaluate_review_policy,
    fit_score_model,
    optimize_cost_sensitive_single_threshold,
    project_dual_queue_review_counts,
    search_dual_queue_review_counts,
)
from risk_data_registry import get_dataset_keys, load_dataset
from run_aviation_budget_mechanism_analysis import (
    SCORER_NAME,
    SEEDS,
    ci95_half_width,
    fit_custom_contextual_risk_model,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_context_leave_one_out"
SUMMARY_PATH = RESULTS_DIR / "context_leave_one_out_summary.csv"
COMPARISON_PATH = RESULTS_DIR / "context_leave_one_out_comparisons.csv"

REVIEW_BUDGET = 0.20
CONTEXT_FIELDS = (
    "source_month",
    "marketing_airline_code",
    "origin_airport",
    "dest_airport",
    "origin_state",
    "dest_state",
    "scheduled_departure_block",
)

VARIANTS = (
    ("full_context", "Full context", CONTEXT_FIELDS, True),
    (
        "minus_month",
        "Minus month",
        tuple(field for field in CONTEXT_FIELDS if field != "source_month"),
        True,
    ),
    (
        "minus_airline",
        "Minus airline code",
        tuple(field for field in CONTEXT_FIELDS if field != "marketing_airline_code"),
        True,
    ),
    (
        "minus_origin_airport",
        "Minus origin airport",
        tuple(field for field in CONTEXT_FIELDS if field != "origin_airport"),
        True,
    ),
    (
        "minus_dest_airport",
        "Minus destination airport",
        tuple(field for field in CONTEXT_FIELDS if field != "dest_airport"),
        True,
    ),
    (
        "minus_states",
        "Minus origin/destination states",
        tuple(field for field in CONTEXT_FIELDS if field not in {"origin_state", "dest_state"}),
        True,
    ),
    (
        "minus_departure_block",
        "Minus departure block",
        tuple(field for field in CONTEXT_FIELDS if field != "scheduled_departure_block"),
        True,
    ),
    ("minus_score_bin", "Minus score bin", CONTEXT_FIELDS, False),
    ("all_context_removed", "All context removed", tuple(), False),
)


def cohort_label(dataset_key: str) -> str:
    if "_q1_" in dataset_key:
        return "Q1 2024"
    if "_q2_" in dataset_key:
        return "Q2 2024"
    if "_q3_" in dataset_key:
        return "Q3 2024"
    return dataset_key


def positive_capture_floor(y_true: np.ndarray, score: np.ndarray, threshold: float) -> float:
    positive_mask = y_true == 1
    positive_count = int(positive_mask.sum())
    if positive_count == 0:
        return 0.0
    return float(((score >= threshold) & positive_mask).sum() / positive_count)


def build_variant_outputs(
    scored,
    *,
    context_columns: tuple[str, ...],
    include_score_bin: bool,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> dict[str, object]:
    decision_threshold, _ = optimize_cost_sensitive_single_threshold(
        scored.y_valid,
        scored.valid_score,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )
    capture_floor = positive_capture_floor(scored.y_valid, scored.valid_score, decision_threshold)

    valid_negative_mask = scored.valid_score < decision_threshold
    valid_positive_mask = ~valid_negative_mask
    test_negative_mask = scored.test_score < decision_threshold
    test_positive_mask = ~test_negative_mask

    if context_columns:
        valid_negative_frame = scored.x_valid.loc[valid_negative_mask, list(context_columns)].reset_index(drop=True)
        valid_positive_frame = scored.x_valid.loc[valid_positive_mask, list(context_columns)].reset_index(drop=True)
        test_negative_frame = scored.x_test.loc[test_negative_mask, list(context_columns)].reset_index(drop=True)
        test_positive_frame = scored.x_test.loc[test_positive_mask, list(context_columns)].reset_index(drop=True)
    else:
        valid_negative_frame = pd.DataFrame(index=range(int(valid_negative_mask.sum())))
        valid_positive_frame = pd.DataFrame(index=range(int(valid_positive_mask.sum())))
        test_negative_frame = pd.DataFrame(index=range(int(test_negative_mask.sum())))
        test_positive_frame = pd.DataFrame(index=range(int(test_positive_mask.sum())))

    valid_negative_error = scored.y_valid[valid_negative_mask]
    valid_positive_error = 1 - scored.y_valid[valid_positive_mask]

    valid_negative_risk, test_negative_risk = fit_custom_contextual_risk_model(
        valid_negative_frame,
        scored.valid_score[valid_negative_mask],
        valid_negative_error,
        test_negative_frame,
        scored.test_score[test_negative_mask],
        base_positive=True,
        include_context=bool(context_columns),
        include_main_score=True,
        include_score_bin=include_score_bin,
    )
    valid_positive_risk, test_positive_risk = fit_custom_contextual_risk_model(
        valid_positive_frame,
        scored.valid_score[valid_positive_mask],
        valid_positive_error,
        test_positive_frame,
        scored.test_score[test_positive_mask],
        base_positive=False,
        include_context=bool(context_columns),
        include_main_score=True,
        include_score_bin=include_score_bin,
    )

    valid_negative_indices = np.flatnonzero(valid_negative_mask)
    valid_positive_indices = np.flatnonzero(valid_positive_mask)

    ranked_valid_negative = valid_negative_indices[np.lexsort((-scored.valid_score[valid_negative_indices], -valid_negative_risk))]
    ranked_valid_positive = valid_positive_indices[np.lexsort((scored.valid_score[valid_positive_indices], -valid_positive_risk))]

    (
        validation_negative_review_count,
        validation_positive_review_count,
        floor_feasible,
        validation_capture_estimate,
    ) = search_dual_queue_review_counts(
        y_true=scored.y_valid,
        score=scored.valid_score,
        decision_threshold=decision_threshold,
        budget=REVIEW_BUDGET,
        positive_capture_floor=capture_floor,
        ranked_negative_indices=ranked_valid_negative,
        ranked_positive_indices=ranked_valid_positive,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )

    test_negative_review_count, test_positive_review_count = project_dual_queue_review_counts(
        valid_negative_review_count=int(validation_negative_review_count),
        valid_positive_review_count=int(validation_positive_review_count),
        test_size=len(scored.y_test),
        budget=REVIEW_BUDGET,
        available_negative=int(test_negative_mask.sum()),
        available_positive=int(test_positive_mask.sum()),
    )

    test_review_mask, _, _ = build_dual_queue_review_mask(
        scored.test_score,
        decision_threshold=decision_threshold,
        negative_risk=np.asarray(test_negative_risk, dtype=float),
        positive_risk=np.asarray(test_positive_risk, dtype=float),
        negative_review_count=int(test_negative_review_count),
        positive_review_count=int(test_positive_review_count),
    )
    metrics = evaluate_review_policy(
        scored.y_test,
        scored.test_score,
        test_review_mask,
        decision_threshold=decision_threshold,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )

    return {
        "review_mask": np.asarray(test_review_mask, dtype=bool),
        "decision_threshold": float(decision_threshold),
        "positive_capture_floor": float(capture_floor),
        "validation_negative_review_count": int(validation_negative_review_count),
        "validation_positive_review_count": int(validation_positive_review_count),
        "test_negative_review_count": int(test_negative_review_count),
        "test_positive_review_count": int(test_positive_review_count),
        "floor_feasible": bool(floor_feasible),
        "validation_capture_estimate": float(validation_capture_estimate),
        **metrics,
    }


def collect_rows(smoke: bool) -> list[dict[str, object]]:
    seeds = SEEDS[:2] if smoke else SEEDS
    dataset_keys = get_dataset_keys(task_family="aviation", smoke_only=True)
    if smoke:
        dataset_keys = dataset_keys[:1]

    rows: list[dict[str, object]] = []
    for dataset_key in dataset_keys:
        frame, spec = load_dataset(dataset_key)
        y = (frame[spec.target_col] == spec.positive_label).astype(int)
        x = frame.drop(columns=[spec.target_col])

        for seed in seeds:
            scored = fit_score_model(
                x,
                y,
                random_state=seed,
                scorer_name=SCORER_NAME,
            )
            for variant_key, variant_label, context_columns, include_score_bin in VARIANTS:
                outputs = build_variant_outputs(
                    scored,
                    context_columns=context_columns,
                    include_score_bin=include_score_bin,
                )
                rows.append({
                    "dataset_key": dataset_key,
                    "dataset_title": spec.title,
                    "cohort": cohort_label(dataset_key),
                    "seed": seed,
                    "variant_key": variant_key,
                    "variant_label": variant_label,
                    "uses_score_bin": include_score_bin,
                    "context_field_count": len(context_columns),
                    **outputs,
                })
    return rows


def summarize_rows(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(
        ["dataset_key", "dataset_title", "cohort", "variant_key", "variant_label"],
        dropna=False,
    )
    summary = grouped.agg(
        n_runs=("seed", "count"),
        auto_expected_cost_mean=("auto_expected_cost", "mean"),
        auto_expected_cost_std=("auto_expected_cost", "std"),
        positive_capture_rate_mean=("positive_capture_rate", "mean"),
        positive_capture_rate_std=("positive_capture_rate", "std"),
        review_rate_mean=("review_rate", "mean"),
        floor_feasible_runs=("floor_feasible", "sum"),
    ).reset_index()
    summary["auto_expected_cost_ci95"] = grouped["auto_expected_cost"].apply(ci95_half_width).values
    summary["positive_capture_rate_ci95"] = grouped["positive_capture_rate"].apply(ci95_half_width).values

    comparison_rows: list[dict[str, object]] = []
    for dataset_key, dataset_frame in frame.groupby("dataset_key"):
        pivot = dataset_frame.pivot_table(
            index="seed",
            columns="variant_key",
            values=["auto_expected_cost", "positive_capture_rate"],
        )
        for variant_key, variant_label, _, _ in VARIANTS:
            if variant_key == "full_context":
                continue
            cost_delta = pivot[("auto_expected_cost", variant_key)] - pivot[("auto_expected_cost", "full_context")]
            capture_delta = pivot[("positive_capture_rate", variant_key)] - pivot[("positive_capture_rate", "full_context")]
            comparison_rows.append({
                "dataset_key": dataset_key,
                "cohort": cohort_label(dataset_key),
                "variant_key": variant_key,
                "variant_label": variant_label,
                "n_runs": int(cost_delta.shape[0]),
                "cost_delta_mean": float(cost_delta.mean()),
                "cost_delta_ci95": ci95_half_width(cost_delta),
                "capture_delta_mean": float(capture_delta.mean()),
                "capture_delta_ci95": ci95_half_width(capture_delta),
                "full_context_cost_wins": int((cost_delta > 0).sum()),
                "full_context_capture_wins": int((capture_delta < 0).sum()),
            })
    comparisons = pd.DataFrame(comparison_rows)
    return summary, comparisons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = collect_rows(smoke=args.smoke)
    summary, comparisons = summarize_rows(rows)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    comparisons.to_csv(COMPARISON_PATH, index=False, encoding="utf-8-sig")

    print(summary.to_string(index=False))
    print(f"\nWrote: {SUMMARY_PATH}")
    print(f"Wrote: {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
