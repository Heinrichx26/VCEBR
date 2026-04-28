from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from decision_band_core import (
    binary_metrics,
    build_dual_queue_policy_outputs,
    build_dual_queue_review_mask,
    clip_probability,
    evaluate_policies_from_scores,
    evaluate_review_policy,
    fit_score_model,
    project_dual_queue_review_counts,
    safe_logit,
    safe_sigmoid,
    search_dual_queue_review_counts,
    smooth_context_group_rates,
    optimize_cost_sensitive_single_threshold,
)
from risk_data_registry import get_dataset_keys, load_dataset


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_budget_mechanism"
RAW_PATH = RESULTS_DIR / "budget_mechanism_raw.json"
BUDGET_SUMMARY_PATH = RESULTS_DIR / "budget_sensitivity_summary.csv"
BUDGET_COMPARISON_PATH = RESULTS_DIR / "budget_sensitivity_comparisons.csv"
ABLATION_SUMMARY_PATH = RESULTS_DIR / "mechanism_ablation_summary.csv"
ABLATION_COMPARISON_PATH = RESULTS_DIR / "mechanism_ablation_comparisons.csv"
HOTSPOT_DETAIL_PATH = RESULTS_DIR / "hotspot_stability_details.csv"
HOTSPOT_SUMMARY_PATH = RESULTS_DIR / "hotspot_stability_summary.csv"
REVIEW_YIELD_PATH = RESULTS_DIR / "review_yield_summary.csv"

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
REVIEW_BUDGETS = (0.05, 0.10, 0.20, 0.30)
SCORER_NAME = "lightgbm"
BUDGET_POLICIES = (
    "cost_sensitive_auto",
    "cost_sensitive_random_review",
    "optimized_band",
    "cost_sensitive_floor_band",
    "contextual_residual_routing",
)
ABLATION_VARIANTS = (
    "score_only_loss_ranked",
    "score_bin_only_residual_routing",
    "context_only_residual_routing",
    "contextual_residual_no_floor",
    "contextual_residual_routing",
    "cost_sensitive_floor_band",
)
GROUP_SPECS = (
    ("marketing_airline_code", "Airline", 0.05),
    ("origin_airport", "Origin airport", 0.02),
    ("carrier_block", "Carrier-time block", 0.01),
)
BUDGET_COMPARISONS = (
    ("contextual_residual_routing", "cost_sensitive_auto"),
    ("contextual_residual_routing", "optimized_band"),
    ("contextual_residual_routing", "cost_sensitive_floor_band"),
)
ABLATION_COMPARISONS = (
    ("contextual_residual_routing", "cost_sensitive_floor_band"),
    ("contextual_residual_routing", "score_only_loss_ranked"),
    ("contextual_residual_routing", "score_bin_only_residual_routing"),
    ("contextual_residual_routing", "context_only_residual_routing"),
    ("contextual_residual_routing", "contextual_residual_no_floor"),
)


def ci95_half_width(series: pd.Series) -> float:
    if len(series) <= 1:
        return 0.0
    return float(1.96 * series.std(ddof=1) / (len(series) ** 0.5))


def count_true(series: pd.Series) -> int:
    cleaned = pd.Series(series, dtype="boolean").fillna(False)
    return int(cleaned.astype(bool).sum())


def cohort_label(dataset_key: str) -> str:
    if "_q1_" in dataset_key:
        return "Q1 2024"
    if "_q2_" in dataset_key:
        return "Q2 2024"
    if "_q3_" in dataset_key:
        return "Q3 2024"
    return dataset_key


def fit_custom_contextual_risk_model(
    x_valid_side: pd.DataFrame,
    valid_score_side: np.ndarray,
    y_error_valid: np.ndarray,
    x_test_side: pd.DataFrame,
    test_score_side: np.ndarray,
    base_positive: bool,
    *,
    include_context: bool,
    include_main_score: bool,
    include_score_bin: bool,
    alpha: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    if len(x_valid_side) == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    x_valid_local = x_valid_side.reset_index(drop=True).copy() if include_context else pd.DataFrame(index=range(len(x_valid_side)))
    x_test_local = x_test_side.reset_index(drop=True).copy() if include_context else pd.DataFrame(index=range(len(x_test_side)))

    if include_main_score:
        x_valid_local["main_score"] = np.asarray(valid_score_side, dtype=float)
        x_test_local["main_score"] = np.asarray(test_score_side, dtype=float)

    if include_score_bin:
        try:
            valid_bins = pd.qcut(pd.Series(valid_score_side), q=10, duplicates="drop")
            x_valid_local["score_bin"] = valid_bins.astype(str)
            x_test_local["score_bin"] = pd.cut(pd.Series(test_score_side), valid_bins.cat.categories).astype(str)
        except ValueError:
            x_valid_local["score_bin"] = "all"
            x_test_local["score_bin"] = "all"

    label_col = "__context_error_label__"
    x_valid_local[label_col] = np.asarray(y_error_valid, dtype=int)

    candidate_group_cols = [col for col in x_valid_local.columns if col != label_col]
    if not candidate_group_cols:
        base_risk = clip_probability(valid_score_side if base_positive else 1.0 - np.asarray(valid_score_side, dtype=float))
        test_base_risk = clip_probability(test_score_side if base_positive else 1.0 - np.asarray(test_score_side, dtype=float))
        return np.asarray(base_risk, dtype=float), np.asarray(test_base_risk, dtype=float)

    selected_group_cols: list[str] = []
    max_unique = max(2, len(x_valid_local) // 5)
    for col in candidate_group_cols:
        unique_count = x_valid_local[col].astype(str).nunique(dropna=False)
        if unique_count <= max_unique:
            selected_group_cols.append(col)

    if not selected_group_cols:
        base_risk = clip_probability(valid_score_side if base_positive else 1.0 - np.asarray(valid_score_side, dtype=float))
        test_base_risk = clip_probability(test_score_side if base_positive else 1.0 - np.asarray(test_score_side, dtype=float))
        return np.asarray(base_risk, dtype=float), np.asarray(test_base_risk, dtype=float)

    global_rate, group_tables = smooth_context_group_rates(
        x_valid_local,
        label_col=label_col,
        group_cols=selected_group_cols,
        alpha=alpha,
    )
    global_rate = float(clip_probability(global_rate))
    global_logit = float(safe_logit(global_rate))

    def predict(frame: pd.DataFrame, base_score: np.ndarray) -> np.ndarray:
        base_risk = clip_probability(base_score if base_positive else 1.0 - np.asarray(base_score, dtype=float))
        adjustment_sum = np.zeros(len(frame), dtype=float)
        adjustment_weight = np.zeros(len(frame), dtype=float)

        for col in selected_group_cols:
            values = frame[col].astype(str).tolist()
            table = group_tables[col]
            for row_idx, value in enumerate(values):
                rate_and_count = table.get(value)
                if rate_and_count is None:
                    continue
                rate, count = rate_and_count
                weight = float(np.log1p(count))
                adjustment_sum[row_idx] += weight * (float(safe_logit(rate)) - global_logit)
                adjustment_weight[row_idx] += weight

        mean_adjustment = np.divide(
            adjustment_sum,
            np.where(adjustment_weight > 0.0, adjustment_weight, 1.0),
        )
        return safe_sigmoid(safe_logit(base_risk) + mean_adjustment)

    valid_risk = predict(x_valid_local, np.asarray(valid_score_side, dtype=float))
    test_risk = predict(x_test_local, np.asarray(test_score_side, dtype=float))
    return valid_risk, test_risk


def build_custom_dual_queue_outputs(
    scored,
    *,
    budget: float,
    decision_threshold: float,
    positive_capture_floor: float,
    fp_cost: float,
    fn_cost: float,
    variant_name: str,
) -> dict[str, object]:
    valid_negative_mask = scored.valid_score < decision_threshold
    valid_positive_mask = ~valid_negative_mask
    test_negative_mask = scored.test_score < decision_threshold
    test_positive_mask = ~test_negative_mask

    valid_negative_frame = scored.x_valid.loc[valid_negative_mask].reset_index(drop=True)
    valid_positive_frame = scored.x_valid.loc[valid_positive_mask].reset_index(drop=True)
    test_negative_frame = scored.x_test.loc[test_negative_mask].reset_index(drop=True)
    test_positive_frame = scored.x_test.loc[test_positive_mask].reset_index(drop=True)

    valid_negative_error = scored.y_valid[valid_negative_mask]
    valid_positive_error = 1 - scored.y_valid[valid_positive_mask]

    if variant_name == "score_only_loss_ranked":
        valid_negative_risk = np.asarray(scored.valid_score[valid_negative_mask], dtype=float)
        test_negative_risk = np.asarray(scored.test_score[test_negative_mask], dtype=float)
        valid_positive_risk = np.asarray(1.0 - scored.valid_score[valid_positive_mask], dtype=float)
        test_positive_risk = np.asarray(1.0 - scored.test_score[test_positive_mask], dtype=float)
    else:
        variant_flags = {
            "score_bin_only_residual_routing": dict(include_context=False, include_main_score=False, include_score_bin=True),
            "context_only_residual_routing": dict(include_context=True, include_main_score=False, include_score_bin=False),
            "contextual_residual_no_floor": dict(include_context=True, include_main_score=True, include_score_bin=True),
            "contextual_residual_routing": dict(include_context=True, include_main_score=True, include_score_bin=True),
        }
        flags = variant_flags[variant_name]
        valid_negative_risk, test_negative_risk = fit_custom_contextual_risk_model(
            valid_negative_frame,
            scored.valid_score[valid_negative_mask],
            valid_negative_error,
            test_negative_frame,
            scored.test_score[test_negative_mask],
            base_positive=True,
            **flags,
        )
        valid_positive_risk, test_positive_risk = fit_custom_contextual_risk_model(
            valid_positive_frame,
            scored.valid_score[valid_positive_mask],
            valid_positive_error,
            test_positive_frame,
            scored.test_score[test_positive_mask],
            base_positive=False,
            **flags,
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
        budget=budget,
        positive_capture_floor=positive_capture_floor,
        ranked_negative_indices=ranked_valid_negative,
        ranked_positive_indices=ranked_valid_positive,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )

    test_negative_review_count, test_positive_review_count = project_dual_queue_review_counts(
        valid_negative_review_count=int(validation_negative_review_count),
        valid_positive_review_count=int(validation_positive_review_count),
        test_size=len(scored.y_test),
        budget=budget,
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
    test_metrics = evaluate_review_policy(
        scored.y_test,
        scored.test_score,
        test_review_mask,
        decision_threshold=decision_threshold,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )

    return {
        "policy": variant_name,
        "budget": float(budget),
        "reference_decision_threshold": float(decision_threshold),
        "positive_capture_floor": float(positive_capture_floor),
        "validation_negative_review_count": int(validation_negative_review_count),
        "validation_positive_review_count": int(validation_positive_review_count),
        "test_negative_review_count": int(test_negative_review_count),
        "test_positive_review_count": int(test_positive_review_count),
        "floor_feasible": bool(floor_feasible),
        "validation_capture_estimate": float(validation_capture_estimate),
        "review_mask": np.asarray(test_review_mask, dtype=bool),
        **test_metrics,
    }


def collect_hotspot_rows(
    dataset_key: str,
    dataset_title: str,
    seed: int,
    scored,
    dual_queue_outputs: dict[str, object],
) -> list[dict[str, object]]:
    detail_rows: list[dict[str, object]] = []
    review_mask = np.asarray(dual_queue_outputs["review_mask"], dtype=bool)

    test_frame = scored.x_test.reset_index(drop=True).copy()
    test_frame["reviewed"] = review_mask.astype(int)
    test_frame["dep_del15"] = scored.y_test
    test_frame["carrier_block"] = (
        test_frame["marketing_airline_code"].astype(str)
        + "-"
        + test_frame["scheduled_departure_block"].astype(str)
    )

    total_reviewed = max(int(review_mask.sum()), 1)
    total_flights = len(test_frame)

    for group_name, group_label, min_flight_share in GROUP_SPECS:
        grouped = (
            test_frame.groupby(group_name, dropna=False)
            .agg(
                reviewed_count=("reviewed", "sum"),
                group_size=("reviewed", "count"),
            )
            .reset_index()
        )
        grouped = grouped[grouped["reviewed_count"] > 0].copy()
        grouped["flight_share"] = grouped["group_size"] / total_flights
        grouped["review_share"] = grouped["reviewed_count"] / total_reviewed
        grouped["review_share_gap"] = grouped["review_share"] - grouped["flight_share"]
        grouped["review_lift"] = grouped["review_share"] / grouped["flight_share"]
        grouped["eligible"] = grouped["flight_share"] >= min_flight_share
        grouped = grouped.sort_values(
            ["eligible", "review_share_gap", "review_lift", "reviewed_count"],
            ascending=[False, False, False, False],
        ).reset_index(drop=True)
        grouped["seed_rank"] = np.arange(1, len(grouped) + 1)
        grouped["top1_flag"] = grouped["seed_rank"] == 1
        grouped["top3_flag"] = grouped["seed_rank"] <= 3

        for _, row in grouped.iterrows():
            detail_rows.append({
                "dataset_key": dataset_key,
                "dataset_title": dataset_title,
                "cohort": cohort_label(dataset_key),
                "seed": seed,
                "group_type": group_name,
                "group_label": group_label,
                "group_value": str(row[group_name]),
                "flight_share": float(row["flight_share"]),
                "review_share": float(row["review_share"]),
                "review_share_gap": float(row["review_share_gap"]),
                "review_lift": float(row["review_lift"]),
                "reviewed_count": int(row["reviewed_count"]),
                "group_size": int(row["group_size"]),
                "eligible": bool(row["eligible"]),
                "seed_rank": int(row["seed_rank"]),
                "top1_flag": int(row["top1_flag"]),
                "top3_flag": int(row["top3_flag"]),
            })

    return detail_rows


def collect_review_yield_row(
    dataset_key: str,
    dataset_title: str,
    seed: int,
    scored,
    dual_queue_outputs: dict[str, object],
) -> dict[str, object]:
    review_mask = np.asarray(dual_queue_outputs["review_mask"], dtype=bool)
    decision_threshold = float(dual_queue_outputs["reference_decision_threshold"])
    negative_queue_mask = np.logical_and(scored.test_score < decision_threshold, review_mask)
    positive_queue_mask = np.logical_and(scored.test_score >= decision_threshold, review_mask)

    negative_review_true = scored.y_test[negative_queue_mask]
    positive_review_true = scored.y_test[positive_queue_mask]

    return {
        "dataset_key": dataset_key,
        "dataset_title": dataset_title,
        "cohort": cohort_label(dataset_key),
        "seed": seed,
        "review_rate": float(review_mask.mean()),
        "negative_slot_share": float(negative_queue_mask.sum() / max(review_mask.sum(), 1)),
        "positive_slot_share": float(positive_queue_mask.sum() / max(review_mask.sum(), 1)),
        "negative_review_delay_rate": float(negative_review_true.mean()) if negative_review_true.size else 0.0,
        "positive_review_nondelay_rate": float((1 - positive_review_true).mean()) if positive_review_true.size else 0.0,
        "negative_review_count": int(negative_queue_mask.sum()),
        "positive_review_count": int(positive_queue_mask.sum()),
    }


def collect_runs(smoke: bool = False) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    dataset_keys = tuple(get_dataset_keys(task_family="aviation", smoke_only=True))
    if smoke:
        dataset_keys = dataset_keys[:1]
        seeds = SEEDS[:2]
    else:
        seeds = SEEDS

    raw_payload: list[dict[str, object]] = []
    budget_rows: list[dict[str, object]] = []
    ablation_rows: list[dict[str, object]] = []
    hotspot_rows: list[dict[str, object]] = []
    review_yield_rows: list[dict[str, object]] = []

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
            run_result = evaluate_policies_from_scores(
                scored,
                random_state=seed,
                review_budgets=REVIEW_BUDGETS,
            )
            filtered_budget_results = [
                item for item in run_result
                if item["policy"] in BUDGET_POLICIES
                and ((item["policy"] == "cost_sensitive_auto" and item["budget"] == 0.0) or item["budget"] in REVIEW_BUDGETS)
            ]
            raw_payload.append({
                "dataset_key": dataset_key,
                "dataset_title": spec.title,
                "seed": seed,
                "budget_results": filtered_budget_results,
            })
            for item in filtered_budget_results:
                budget_rows.append({
                    "dataset_key": dataset_key,
                    "dataset_title": spec.title,
                    "cohort": cohort_label(dataset_key),
                    "seed": seed,
                    **item,
                })

            threshold, _ = optimize_cost_sensitive_single_threshold(scored.y_valid, scored.valid_score)
            valid_cost_sensitive = binary_metrics(
                scored.y_valid,
                scored.valid_score,
                decision_threshold=threshold,
            )
            capture_floor = float(valid_cost_sensitive["baseline_positive_recall"])
            budget20_floor_result = next(
                item
                for item in filtered_budget_results
                if item["policy"] == "cost_sensitive_floor_band" and abs(float(item["budget"]) - 0.20) <= 1e-12
            )
            budget20_context_result = next(
                item
                for item in filtered_budget_results
                if item["policy"] == "contextual_residual_routing" and abs(float(item["budget"]) - 0.20) <= 1e-12
            )

            floor_row = {
                "dataset_key": dataset_key,
                "dataset_title": spec.title,
                "cohort": cohort_label(dataset_key),
                "seed": seed,
                **budget20_floor_result,
            }
            ablation_rows.append(floor_row)

            for variant_name in (
                "score_only_loss_ranked",
                "score_bin_only_residual_routing",
                "context_only_residual_routing",
                "contextual_residual_no_floor",
            ):
                floor_value = 0.0 if variant_name == "contextual_residual_no_floor" else capture_floor
                outputs = build_custom_dual_queue_outputs(
                    scored,
                    budget=0.20,
                    decision_threshold=float(threshold),
                    positive_capture_floor=float(floor_value),
                    fp_cost=1.0,
                    fn_cost=5.0,
                    variant_name=variant_name,
                )
                review_mask = outputs.pop("review_mask")
                ablation_rows.append({
                    "dataset_key": dataset_key,
                    "dataset_title": spec.title,
                    "cohort": cohort_label(dataset_key),
                    "seed": seed,
                    **outputs,
                })

            ablation_rows.append({
                "dataset_key": dataset_key,
                "dataset_title": spec.title,
                "cohort": cohort_label(dataset_key),
                "seed": seed,
                **budget20_context_result,
            })

            dual_queue_outputs = build_dual_queue_policy_outputs(
                scored=scored,
                random_state=seed,
                budget=0.20,
                decision_threshold=float(budget20_context_result["reference_decision_threshold"]),
                positive_capture_floor=float(budget20_context_result["positive_capture_floor"]),
                validation_negative_review_count=int(budget20_context_result["validation_negative_review_count"]),
                validation_positive_review_count=int(budget20_context_result["validation_positive_review_count"]),
            )
            hotspot_rows.extend(collect_hotspot_rows(dataset_key, spec.title, seed, scored, dual_queue_outputs))
            review_yield_rows.append(collect_review_yield_row(dataset_key, spec.title, seed, scored, dual_queue_outputs))

    return raw_payload, budget_rows, ablation_rows, hotspot_rows, review_yield_rows


def summarize_budget_rows(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(["dataset_key", "dataset_title", "cohort", "policy", "budget"], dropna=False)
    summary = grouped.agg(
        n_runs=("seed", "count"),
        auto_expected_cost_mean=("auto_expected_cost", "mean"),
        auto_expected_cost_std=("auto_expected_cost", "std"),
        positive_capture_rate_mean=("positive_capture_rate", "mean"),
        positive_capture_rate_std=("positive_capture_rate", "std"),
        review_rate_mean=("review_rate", "mean"),
        review_rate_std=("review_rate", "std"),
        floor_feasible_runs=("floor_feasible", count_true),
    ).reset_index()

    ci = grouped.agg(
        auto_expected_cost_ci95=("auto_expected_cost", ci95_half_width),
        positive_capture_rate_ci95=("positive_capture_rate", ci95_half_width),
        review_rate_ci95=("review_rate", ci95_half_width),
    ).reset_index()
    summary = summary.merge(
        ci,
        on=["dataset_key", "dataset_title", "cohort", "policy", "budget"],
        how="left",
    )

    comparison_rows: list[dict[str, object]] = []
    for (dataset_key, budget), group in frame.groupby(["dataset_key", "budget"], dropna=False):
        cohort = str(group["cohort"].iloc[0])
        pivot = group.pivot_table(
            index="seed",
            columns="policy",
            values=["auto_expected_cost", "positive_capture_rate", "review_rate"],
        )
        auto_pivot = frame[
            (frame["dataset_key"] == dataset_key)
            & (frame["policy"] == "cost_sensitive_auto")
            & (frame["budget"] == 0.0)
        ].pivot_table(
            index="seed",
            columns="policy",
            values=["auto_expected_cost", "positive_capture_rate", "review_rate"],
        )
        combined = pivot.copy()
        if not auto_pivot.empty:
            combined[("auto_expected_cost", "cost_sensitive_auto")] = auto_pivot[("auto_expected_cost", "cost_sensitive_auto")]
            combined[("positive_capture_rate", "cost_sensitive_auto")] = auto_pivot[("positive_capture_rate", "cost_sensitive_auto")]
            combined[("review_rate", "cost_sensitive_auto")] = auto_pivot[("review_rate", "cost_sensitive_auto")]
        for left_policy, right_policy in BUDGET_COMPARISONS:
            left_cost_key = ("auto_expected_cost", left_policy)
            right_cost_key = ("auto_expected_cost", right_policy)
            left_capture_key = ("positive_capture_rate", left_policy)
            right_capture_key = ("positive_capture_rate", right_policy)
            left_review_key = ("review_rate", left_policy)
            right_review_key = ("review_rate", right_policy)
            if left_cost_key not in combined.columns or right_cost_key not in combined.columns:
                continue
            cost_delta = combined[left_cost_key] - combined[right_cost_key]
            capture_delta = combined[left_capture_key] - combined[right_capture_key]
            review_delta = combined[left_review_key] - combined[right_review_key]
            comparison_rows.append({
                "dataset_key": dataset_key,
                "cohort": cohort,
                "budget": float(budget),
                "left_policy": left_policy,
                "right_policy": right_policy,
                "n_runs": int(cost_delta.shape[0]),
                "cost_delta_mean": float(cost_delta.mean()),
                "cost_delta_ci95": ci95_half_width(cost_delta),
                "capture_delta_mean": float(capture_delta.mean()),
                "capture_delta_ci95": ci95_half_width(capture_delta),
                "review_delta_mean": float(review_delta.mean()),
                "review_delta_ci95": ci95_half_width(review_delta),
                "cost_win_count": int((cost_delta < 0).sum()),
            })

    comparisons = pd.DataFrame(comparison_rows)
    if not comparisons.empty:
        for metric in ("cost_delta", "capture_delta", "review_delta"):
            comparisons[f"{metric}_ci95_low"] = comparisons[f"{metric}_mean"] - comparisons[f"{metric}_ci95"]
            comparisons[f"{metric}_ci95_high"] = comparisons[f"{metric}_mean"] + comparisons[f"{metric}_ci95"]

    return summary, comparisons


def summarize_ablation_rows(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)
    frame = frame[frame["policy"].isin(ABLATION_VARIANTS)].copy()
    grouped = frame.groupby(["dataset_key", "dataset_title", "cohort", "policy"], dropna=False)
    summary = grouped.agg(
        n_runs=("seed", "count"),
        auto_expected_cost_mean=("auto_expected_cost", "mean"),
        auto_expected_cost_std=("auto_expected_cost", "std"),
        positive_capture_rate_mean=("positive_capture_rate", "mean"),
        positive_capture_rate_std=("positive_capture_rate", "std"),
        review_rate_mean=("review_rate", "mean"),
        review_rate_std=("review_rate", "std"),
        floor_feasible_runs=("floor_feasible", count_true),
    ).reset_index()
    ci = grouped.agg(
        auto_expected_cost_ci95=("auto_expected_cost", ci95_half_width),
        positive_capture_rate_ci95=("positive_capture_rate", ci95_half_width),
    ).reset_index()
    summary = summary.merge(ci, on=["dataset_key", "dataset_title", "cohort", "policy"], how="left")

    comparison_rows: list[dict[str, object]] = []
    for dataset_key, group in frame.groupby("dataset_key", dropna=False):
        cohort = str(group["cohort"].iloc[0])
        pivot = group.pivot_table(
            index="seed",
            columns="policy",
            values=["auto_expected_cost", "positive_capture_rate", "review_rate"],
        )
        for left_policy, right_policy in ABLATION_COMPARISONS:
            left_cost_key = ("auto_expected_cost", left_policy)
            right_cost_key = ("auto_expected_cost", right_policy)
            left_capture_key = ("positive_capture_rate", left_policy)
            right_capture_key = ("positive_capture_rate", right_policy)
            if left_cost_key not in pivot.columns or right_cost_key not in pivot.columns:
                continue
            cost_delta = pivot[left_cost_key] - pivot[right_cost_key]
            capture_delta = pivot[left_capture_key] - pivot[right_capture_key]
            comparison_rows.append({
                "dataset_key": dataset_key,
                "cohort": cohort,
                "left_policy": left_policy,
                "right_policy": right_policy,
                "n_runs": int(cost_delta.shape[0]),
                "cost_delta_mean": float(cost_delta.mean()),
                "cost_delta_ci95": ci95_half_width(cost_delta),
                "capture_delta_mean": float(capture_delta.mean()),
                "capture_delta_ci95": ci95_half_width(capture_delta),
                "cost_win_count": int((cost_delta < 0).sum()),
            })

    comparisons = pd.DataFrame(comparison_rows)
    if not comparisons.empty:
        for metric in ("cost_delta", "capture_delta"):
            comparisons[f"{metric}_ci95_low"] = comparisons[f"{metric}_mean"] - comparisons[f"{metric}_ci95"]
            comparisons[f"{metric}_ci95_high"] = comparisons[f"{metric}_mean"] + comparisons[f"{metric}_ci95"]

    return summary, comparisons


def summarize_hotspot_rows(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail = pd.DataFrame(rows)
    grouped = detail.groupby(
        ["dataset_key", "dataset_title", "cohort", "group_type", "group_label", "group_value"],
        dropna=False,
    )
    summary = grouped.agg(
        mean_review_lift=("review_lift", "mean"),
        std_review_lift=("review_lift", "std"),
        mean_review_share_gap=("review_share_gap", "mean"),
        mean_flight_share=("flight_share", "mean"),
        mean_review_share=("review_share", "mean"),
        top1_frequency=("top1_flag", "mean"),
        top3_frequency=("top3_flag", "mean"),
        eligible_frequency=("eligible", "mean"),
        observed_seeds=("seed", "nunique"),
    ).reset_index()
    summary["review_lift_ci95"] = grouped["review_lift"].apply(ci95_half_width).to_numpy()
    summary["review_lift_ci95_low"] = summary["mean_review_lift"] - summary["review_lift_ci95"]
    summary["review_lift_ci95_high"] = summary["mean_review_lift"] + summary["review_lift_ci95"]
    summary = summary.sort_values(
        ["dataset_key", "group_type", "top3_frequency", "mean_review_lift", "mean_review_share_gap"],
        ascending=[True, True, False, False, False],
    )

    compact_rows: list[dict[str, object]] = []
    for (dataset_key, group_type), group in summary.groupby(["dataset_key", "group_type"], dropna=False):
        row = group.iloc[0]
        compact_rows.append({
            "dataset_key": dataset_key,
            "dataset_title": row["dataset_title"],
            "cohort": row["cohort"],
            "group_type": group_type,
            "group_label": row["group_label"],
            "group_value": row["group_value"],
            "mean_flight_share": float(row["mean_flight_share"]),
            "mean_review_share": float(row["mean_review_share"]),
            "mean_review_lift": float(row["mean_review_lift"]),
            "review_lift_ci95_low": float(row["review_lift_ci95_low"]),
            "review_lift_ci95_high": float(row["review_lift_ci95_high"]),
            "top1_frequency": float(row["top1_frequency"]),
            "top3_frequency": float(row["top3_frequency"]),
        })

    return detail, pd.DataFrame(compact_rows)


def summarize_review_yield(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["dataset_key", "dataset_title", "cohort"], dropna=False).agg(
        negative_slot_share_mean=("negative_slot_share", "mean"),
        positive_slot_share_mean=("positive_slot_share", "mean"),
        negative_review_delay_rate_mean=("negative_review_delay_rate", "mean"),
        positive_review_nondelay_rate_mean=("positive_review_nondelay_rate", "mean"),
        review_rate_mean=("review_rate", "mean"),
    ).reset_index()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_payload, budget_rows, ablation_rows, hotspot_rows, review_yield_rows = collect_runs(smoke=args.smoke)
    RAW_PATH.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    budget_summary, budget_comparisons = summarize_budget_rows(budget_rows)
    ablation_summary, ablation_comparisons = summarize_ablation_rows(ablation_rows)
    hotspot_detail, hotspot_summary = summarize_hotspot_rows(hotspot_rows)
    review_yield_summary = summarize_review_yield(review_yield_rows)

    budget_summary.to_csv(BUDGET_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    budget_comparisons.to_csv(BUDGET_COMPARISON_PATH, index=False, encoding="utf-8-sig")
    ablation_summary.to_csv(ABLATION_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    ablation_comparisons.to_csv(ABLATION_COMPARISON_PATH, index=False, encoding="utf-8-sig")
    hotspot_detail.to_csv(HOTSPOT_DETAIL_PATH, index=False, encoding="utf-8-sig")
    hotspot_summary.to_csv(HOTSPOT_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    review_yield_summary.to_csv(REVIEW_YIELD_PATH, index=False, encoding="utf-8-sig")

    display = budget_summary[
        (budget_summary["policy"] == "contextual_residual_routing")
        & (budget_summary["budget"].isin(REVIEW_BUDGETS))
    ][[
        "cohort",
        "budget",
        "auto_expected_cost_mean",
        "positive_capture_rate_mean",
        "review_rate_mean",
    ]].sort_values(["cohort", "budget"])
    print(display.to_string(index=False))
    print(f"\nWrote: {RAW_PATH}")
    print(f"Wrote: {BUDGET_SUMMARY_PATH}")
    print(f"Wrote: {BUDGET_COMPARISON_PATH}")
    print(f"Wrote: {ABLATION_SUMMARY_PATH}")
    print(f"Wrote: {ABLATION_COMPARISON_PATH}")
    print(f"Wrote: {HOTSPOT_DETAIL_PATH}")
    print(f"Wrote: {HOTSPOT_SUMMARY_PATH}")
    print(f"Wrote: {REVIEW_YIELD_PATH}")


if __name__ == "__main__":
    main()
