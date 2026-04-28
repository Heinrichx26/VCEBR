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
    fit_score_model,
    optimize_cost_sensitive_single_threshold,
    random_review_mask,
)
from risk_data_registry import get_dataset_keys, load_dataset
from run_aviation_budget_mechanism_analysis import (
    SCORER_NAME,
    SEEDS,
    build_custom_dual_queue_outputs,
    cohort_label,
)


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_review_allocation_diagnostics"
RAW_PATH = RESULTS_DIR / "review_allocation_raw.json"
REVIEW_YIELD_SUMMARY_PATH = RESULTS_DIR / "review_yield_comparison_summary.csv"
REVIEW_YIELD_COMPARISON_PATH = RESULTS_DIR / "review_yield_comparisons.csv"
AIRPORT_CONTROL_DETAIL_PATH = RESULTS_DIR / "airport_size_control_details.csv"
AIRPORT_CONTROL_SUMMARY_PATH = RESULTS_DIR / "airport_size_control_summary.csv"
BUDGET_BINDING_SUMMARY_PATH = RESULTS_DIR / "budget_binding_10to1_summary.csv"

REVIEW_BUDGET = 0.2
POLICY_ORDER = (
    "cost_sensitive_random_review",
    "score_only_loss_ranked",
    "contextual_residual_routing",
)
POLICY_LABELS = {
    "cost_sensitive_random_review": "Cost-sensitive random review",
    "score_only_loss_ranked": "Score-only exact-budget routing",
    "contextual_residual_routing": "Contextual residual routing",
}
SIZE_TIER_LABELS = ("Small", "Medium", "Large")


def ci95_half_width(series: pd.Series) -> float:
    if len(series) <= 1:
        return 0.0
    return float(1.96 * series.std(ddof=1) / (len(series) ** 0.5))


def build_policy_outputs(scored, seed: int) -> dict[str, dict[str, object]]:
    threshold, _ = optimize_cost_sensitive_single_threshold(scored.y_valid, scored.valid_score)
    valid_cost_sensitive = binary_metrics(
        scored.y_valid,
        scored.valid_score,
        decision_threshold=threshold,
    )
    capture_floor = float(valid_cost_sensitive["baseline_positive_recall"])

    random_mask = random_review_mask(len(scored.y_test), REVIEW_BUDGET, seed=seed + 2000)
    random_outputs = {
        "policy": "cost_sensitive_random_review",
        "reference_decision_threshold": float(threshold),
        "review_mask": np.asarray(random_mask, dtype=bool),
    }

    score_only_outputs = build_custom_dual_queue_outputs(
        scored,
        budget=REVIEW_BUDGET,
        decision_threshold=float(threshold),
        positive_capture_floor=float(capture_floor),
        fp_cost=1.0,
        fn_cost=5.0,
        variant_name="score_only_loss_ranked",
    )

    contextual_outputs = build_dual_queue_policy_outputs(
        scored=scored,
        random_state=seed,
        budget=REVIEW_BUDGET,
        decision_threshold=float(threshold),
        positive_capture_floor=float(capture_floor),
        fp_cost=1.0,
        fn_cost=5.0,
    )
    contextual_outputs = {
        "policy": "contextual_residual_routing",
        "reference_decision_threshold": float(threshold),
        **contextual_outputs,
    }

    return {
        "cost_sensitive_random_review": random_outputs,
        "score_only_loss_ranked": score_only_outputs,
        "contextual_residual_routing": contextual_outputs,
    }


def collect_review_yield_row(
    dataset_key: str,
    dataset_title: str,
    seed: int,
    scored,
    policy_name: str,
    outputs: dict[str, object],
) -> dict[str, object]:
    review_mask = np.asarray(outputs["review_mask"], dtype=bool)
    decision_threshold = float(outputs["reference_decision_threshold"])
    negative_queue_mask = np.logical_and(scored.test_score < decision_threshold, review_mask)
    positive_queue_mask = np.logical_and(scored.test_score >= decision_threshold, review_mask)

    negative_review_true = scored.y_test[negative_queue_mask]
    positive_review_true = scored.y_test[positive_queue_mask]

    return {
        "dataset_key": dataset_key,
        "dataset_title": dataset_title,
        "cohort": cohort_label(dataset_key),
        "seed": seed,
        "policy": policy_name,
        "policy_label": POLICY_LABELS[policy_name],
        "negative_slot_share": float(negative_queue_mask.sum() / max(review_mask.sum(), 1)),
        "positive_slot_share": float(positive_queue_mask.sum() / max(review_mask.sum(), 1)),
        "negative_review_delay_rate": float(negative_review_true.mean()) if negative_review_true.size else 0.0,
        "positive_review_nondelay_rate": float((1 - positive_review_true).mean()) if positive_review_true.size else 0.0,
        "negative_review_count": int(negative_queue_mask.sum()),
        "positive_review_count": int(positive_queue_mask.sum()),
        "review_rate": float(review_mask.mean()),
    }


def assign_size_tiers(group_sizes: pd.Series) -> pd.Series:
    ranked = group_sizes.rank(method="first")
    tiers = pd.qcut(ranked, q=3, labels=list(SIZE_TIER_LABELS))
    return tiers.astype(str)


def collect_airport_size_rows(
    dataset_key: str,
    dataset_title: str,
    seed: int,
    scored,
    outputs: dict[str, object],
) -> list[dict[str, object]]:
    review_mask = np.asarray(outputs["review_mask"], dtype=bool)
    test_frame = scored.x_test.reset_index(drop=True).copy()
    test_frame["reviewed"] = review_mask.astype(int)

    grouped = (
        test_frame.groupby("origin_airport", dropna=False)
        .agg(
            reviewed_count=("reviewed", "sum"),
            group_size=("reviewed", "count"),
        )
        .reset_index()
    )
    grouped["size_tier"] = assign_size_tiers(grouped["group_size"])
    grouped["flight_share"] = grouped["group_size"] / len(test_frame)
    total_reviewed = max(int(review_mask.sum()), 1)
    grouped["review_share"] = grouped["reviewed_count"] / total_reviewed
    grouped["review_share_gap"] = grouped["review_share"] - grouped["flight_share"]
    grouped["review_lift"] = np.divide(
        grouped["review_share"],
        np.where(grouped["flight_share"] > 0.0, grouped["flight_share"], 1.0),
    )

    detail_rows: list[dict[str, object]] = []
    for size_tier, tier_frame in grouped.groupby("size_tier", dropna=False):
        tier_sorted = tier_frame.sort_values(
            ["review_share_gap", "review_lift", "reviewed_count"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        tier_sorted["tier_rank"] = np.arange(1, len(tier_sorted) + 1)
        tier_sorted["top1_flag"] = tier_sorted["tier_rank"] == 1
        for _, row in tier_sorted.iterrows():
            detail_rows.append({
                "dataset_key": dataset_key,
                "dataset_title": dataset_title,
                "cohort": cohort_label(dataset_key),
                "seed": seed,
                "size_tier": str(size_tier),
                "origin_airport": str(row["origin_airport"]),
                "group_size": int(row["group_size"]),
                "reviewed_count": int(row["reviewed_count"]),
                "flight_share": float(row["flight_share"]),
                "review_share": float(row["review_share"]),
                "review_share_gap": float(row["review_share_gap"]),
                "review_lift": float(row["review_lift"]),
                "tier_rank": int(row["tier_rank"]),
                "top1_flag": int(row["top1_flag"]),
            })
    return detail_rows


def build_budget_binding_summary() -> pd.DataFrame:
    frame = pd.read_csv(ROOT / "results" / "aviation_cost_ratio_sensitivity" / "cost_ratio_infeasibility_summary.csv")
    rows: list[dict[str, object]] = []
    for cohort, group in frame.groupby("cohort", dropna=False):
        auto_row = group[(group["feasibility_subset"] == "All splits") & (group["policy"] == "cost_sensitive_auto")].iloc[0]
        floor_row = group[(group["feasibility_subset"] == "All splits") & (group["policy"] == "cost_sensitive_floor_band")].iloc[0]
        feasible_rows = group[(group["feasibility_subset"] == "CRR feasible splits") & (group["policy"] == "contextual_residual_routing")]
        infeasible_rows = group[(group["feasibility_subset"] == "CRR infeasible splits") & (group["policy"] == "contextual_residual_routing")]

        feasible_row = feasible_rows.iloc[0] if not feasible_rows.empty else None
        infeasible_row = infeasible_rows.iloc[0] if not infeasible_rows.empty else None

        def positive_share(row) -> float | None:
            if row is None:
                return None
            total = float(row["test_negative_review_count_mean"]) + float(row["test_positive_review_count_mean"])
            if total <= 0:
                return None
            return float(row["test_positive_review_count_mean"] / total)

        rows.append({
            "cohort": cohort,
            "auto_expected_cost": float(auto_row["auto_expected_cost_mean"]),
            "auto_positive_capture": float(auto_row["positive_capture_rate_mean"]),
            "floor_expected_cost": float(floor_row["auto_expected_cost_mean"]),
            "floor_positive_capture": float(floor_row["positive_capture_rate_mean"]),
            "feasible_runs": int(feasible_row["n_runs"]) if feasible_row is not None else 0,
            "fallback_runs": int(infeasible_row["n_runs"]) if infeasible_row is not None else 0,
            "crr_feasible_expected_cost": float(feasible_row["auto_expected_cost_mean"]) if feasible_row is not None else np.nan,
            "crr_feasible_positive_capture": float(feasible_row["positive_capture_rate_mean"]) if feasible_row is not None else np.nan,
            "crr_feasible_positive_slot_share": positive_share(feasible_row),
            "crr_fallback_expected_cost": float(infeasible_row["auto_expected_cost_mean"]) if infeasible_row is not None else np.nan,
            "crr_fallback_positive_capture": float(infeasible_row["positive_capture_rate_mean"]) if infeasible_row is not None else np.nan,
            "crr_fallback_positive_slot_share": positive_share(infeasible_row),
        })
    return pd.DataFrame(rows).sort_values("cohort")


def collect_runs(smoke: bool = False) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    dataset_keys = tuple(get_dataset_keys(task_family="aviation", smoke_only=True))
    seeds = SEEDS[:2] if smoke else SEEDS
    if smoke:
        dataset_keys = dataset_keys[:1]

    raw_payload: list[dict[str, object]] = []
    review_yield_rows: list[dict[str, object]] = []
    airport_size_rows: list[dict[str, object]] = []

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
            policy_outputs = build_policy_outputs(scored, seed)
            raw_payload.append({
                "dataset_key": dataset_key,
                "dataset_title": spec.title,
                "seed": seed,
                "policies": {
                    policy_name: {
                        key: value
                        for key, value in outputs.items()
                        if key != "review_mask"
                    }
                    for policy_name, outputs in policy_outputs.items()
                },
            })

            for policy_name in POLICY_ORDER:
                outputs = policy_outputs[policy_name]
                review_yield_rows.append(
                    collect_review_yield_row(dataset_key, spec.title, seed, scored, policy_name, outputs)
                )
                if policy_name == "contextual_residual_routing":
                    airport_size_rows.extend(
                        collect_airport_size_rows(dataset_key, spec.title, seed, scored, outputs)
                    )

    return raw_payload, review_yield_rows, airport_size_rows


def summarize_review_yield(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(["dataset_key", "dataset_title", "cohort", "policy", "policy_label"], dropna=False)
    summary = grouped.agg(
        n_runs=("seed", "count"),
        negative_slot_share_mean=("negative_slot_share", "mean"),
        positive_slot_share_mean=("positive_slot_share", "mean"),
        negative_review_delay_rate_mean=("negative_review_delay_rate", "mean"),
        positive_review_nondelay_rate_mean=("positive_review_nondelay_rate", "mean"),
        review_rate_mean=("review_rate", "mean"),
    ).reset_index()

    ci = grouped.agg(
        negative_slot_share_ci95=("negative_slot_share", ci95_half_width),
        positive_slot_share_ci95=("positive_slot_share", ci95_half_width),
        negative_review_delay_rate_ci95=("negative_review_delay_rate", ci95_half_width),
        positive_review_nondelay_rate_ci95=("positive_review_nondelay_rate", ci95_half_width),
    ).reset_index()
    summary = summary.merge(
        ci,
        on=["dataset_key", "dataset_title", "cohort", "policy", "policy_label"],
        how="left",
    )

    comparison_rows: list[dict[str, object]] = []
    pivot = frame.pivot_table(
        index=["dataset_key", "seed"],
        columns="policy",
        values=[
            "negative_slot_share",
            "positive_slot_share",
            "negative_review_delay_rate",
            "positive_review_nondelay_rate",
        ],
    )
    for dataset_key, dataset_frame in frame.groupby("dataset_key", dropna=False):
        cohort = str(dataset_frame["cohort"].iloc[0])
        sub = pivot.loc[dataset_key]
        for left_policy, right_policy in (
            ("contextual_residual_routing", "cost_sensitive_random_review"),
            ("contextual_residual_routing", "score_only_loss_ranked"),
        ):
            comparison_rows.append({
                "dataset_key": dataset_key,
                "cohort": cohort,
                "left_policy": left_policy,
                "right_policy": right_policy,
                "negative_delay_rate_delta_mean": float((sub[("negative_review_delay_rate", left_policy)] - sub[("negative_review_delay_rate", right_policy)]).mean()),
                "positive_nondelay_rate_delta_mean": float((sub[("positive_review_nondelay_rate", left_policy)] - sub[("positive_review_nondelay_rate", right_policy)]).mean()),
                "positive_slot_share_delta_mean": float((sub[("positive_slot_share", left_policy)] - sub[("positive_slot_share", right_policy)]).mean()),
            })
    comparisons = pd.DataFrame(comparison_rows)
    return summary, comparisons


def summarize_airport_size_control(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail = pd.DataFrame(rows)
    grouped = detail.groupby(
        ["dataset_key", "dataset_title", "cohort", "size_tier", "origin_airport"],
        dropna=False,
    )
    summary = grouped.agg(
        mean_flight_share=("flight_share", "mean"),
        mean_review_share=("review_share", "mean"),
        mean_review_lift=("review_lift", "mean"),
        top1_frequency=("top1_flag", "mean"),
        observed_seeds=("seed", "nunique"),
    ).reset_index()
    summary["review_lift_ci95"] = grouped["review_lift"].apply(ci95_half_width).to_numpy()
    summary["review_lift_ci95_low"] = summary["mean_review_lift"] - summary["review_lift_ci95"]
    summary["review_lift_ci95_high"] = summary["mean_review_lift"] + summary["review_lift_ci95"]
    compact_rows: list[dict[str, object]] = []
    for (dataset_key, size_tier), group in summary.groupby(["dataset_key", "size_tier"], dropna=False):
        row = group.sort_values(
            ["top1_frequency", "mean_review_lift", "mean_review_share"],
            ascending=[False, False, False],
        ).iloc[0]
        compact_rows.append({
            "dataset_key": dataset_key,
            "dataset_title": row["dataset_title"],
            "cohort": row["cohort"],
            "size_tier": size_tier,
            "origin_airport": row["origin_airport"],
            "mean_flight_share": float(row["mean_flight_share"]),
            "mean_review_share": float(row["mean_review_share"]),
            "mean_review_lift": float(row["mean_review_lift"]),
            "review_lift_ci95_low": float(row["review_lift_ci95_low"]),
            "review_lift_ci95_high": float(row["review_lift_ci95_high"]),
            "top1_frequency": float(row["top1_frequency"]),
        })
    compact = pd.DataFrame(compact_rows).sort_values(["cohort", "size_tier"])
    return detail, compact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_payload, review_yield_rows, airport_size_rows = collect_runs(smoke=args.smoke)
    RAW_PATH.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    review_summary, review_comparisons = summarize_review_yield(review_yield_rows)
    airport_detail, airport_summary = summarize_airport_size_control(airport_size_rows)
    budget_binding_summary = build_budget_binding_summary()

    review_summary.to_csv(REVIEW_YIELD_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    review_comparisons.to_csv(REVIEW_YIELD_COMPARISON_PATH, index=False, encoding="utf-8-sig")
    airport_detail.to_csv(AIRPORT_CONTROL_DETAIL_PATH, index=False, encoding="utf-8-sig")
    airport_summary.to_csv(AIRPORT_CONTROL_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    budget_binding_summary.to_csv(BUDGET_BINDING_SUMMARY_PATH, index=False, encoding="utf-8-sig")

    print(review_summary[[
        "cohort",
        "policy_label",
        "negative_review_delay_rate_mean",
        "positive_review_nondelay_rate_mean",
        "negative_slot_share_mean",
        "positive_slot_share_mean",
    ]].to_string(index=False))
    print(f"\nWrote: {RAW_PATH}")
    print(f"Wrote: {REVIEW_YIELD_SUMMARY_PATH}")
    print(f"Wrote: {REVIEW_YIELD_COMPARISON_PATH}")
    print(f"Wrote: {AIRPORT_CONTROL_DETAIL_PATH}")
    print(f"Wrote: {AIRPORT_CONTROL_SUMMARY_PATH}")
    print(f"Wrote: {BUDGET_BINDING_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
