from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

from decision_band_core import (
    SplitData,
    binary_metrics,
    build_conditional_positive_instance_policy_outputs,
    build_validation_selected_positive_instance_policy_outputs,
    evaluate_policies_from_scores,
    fit_score_model,
    fit_score_model_from_split,
    optimize_cost_sensitive_single_threshold,
    temporal_order_index,
)
from risk_data_registry import load_dataset


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_budget_binding_extension"
RAW_PATH = RESULTS_DIR / "budget_binding_extension_raw.json"
SUMMARY_PATH = RESULTS_DIR / "budget_binding_extension_summary.csv"
COMPARISON_PATH = RESULTS_DIR / "budget_binding_extension_comparisons.csv"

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
SCORER_NAME = "lightgbm"
REVIEW_BUDGET = 0.2
FP_COST = 1.0
TEMPORAL_FN_COST = 5.0
BINDING_FN_COST = 10.0
FOCUS_POLICIES = (
    "cost_sensitive_auto",
    "cost_sensitive_floor_band",
    "contextual_residual_routing",
    "conditional_positive_instance_routing",
    "validation_selected_positive_instance_routing",
)
POLICY_COMPARISONS = (
    ("validation_selected_positive_instance_routing", 0.2, "contextual_residual_routing", 0.2),
    ("validation_selected_positive_instance_routing", 0.2, "conditional_positive_instance_routing", 0.2),
    ("validation_selected_positive_instance_routing", 0.2, "cost_sensitive_auto", 0.0),
    ("validation_selected_positive_instance_routing", 0.2, "cost_sensitive_floor_band", 0.2),
    ("conditional_positive_instance_routing", 0.2, "contextual_residual_routing", 0.2),
    ("conditional_positive_instance_routing", 0.2, "cost_sensitive_auto", 0.0),
    ("conditional_positive_instance_routing", 0.2, "cost_sensitive_floor_band", 0.2),
)


def ci95_half_width(series: pd.Series) -> float:
    if len(series) <= 1:
        return 0.0
    return float(1.96 * series.std(ddof=1) / (len(series) ** 0.5))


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


def build_temporal_scenarios() -> list[tuple[str, str, SplitData, float]]:
    scenarios: list[tuple[str, str, SplitData, float]] = []

    x_q1, y_q1 = load_xy("bts_ontime_q1_2024_depdel15_predeparture_sample120k")
    x_train, y_train, x_holdout, y_holdout = take_ordered_split(x_q1, y_q1, train_fraction=0.6)
    x_valid, y_valid, x_test, y_test = take_ordered_split(x_holdout, y_holdout, train_fraction=0.5)
    scenarios.append((
        "temporal_q1_chronological",
        "Within-quarter chronological Q1 2024",
        SplitData(
            x_train=x_train,
            x_valid=x_valid,
            x_test=x_test,
            y_train=y_train,
            y_valid=y_valid,
            y_test=y_test,
        ),
        TEMPORAL_FN_COST,
    ))

    x_q2, y_q2 = load_xy("bts_ontime_q2_2024_depdel15_predeparture_sample120k")
    x_train, y_train, x_holdout, y_holdout = take_ordered_split(x_q2, y_q2, train_fraction=0.6)
    x_valid, y_valid, x_test, y_test = take_ordered_split(x_holdout, y_holdout, train_fraction=0.5)
    scenarios.append((
        "temporal_q2_chronological",
        "Within-quarter chronological Q2 2024",
        SplitData(
            x_train=x_train,
            x_valid=x_valid,
            x_test=x_test,
            y_train=y_train,
            y_valid=y_valid,
            y_test=y_test,
        ),
        TEMPORAL_FN_COST,
    ))

    x_q2_full, y_q2_full = load_xy("bts_ontime_q2_2024_depdel15_predeparture_sample120k")
    q1_order = temporal_order_index(x_q1)
    x_q1_ordered = x_q1.iloc[q1_order].reset_index(drop=True)
    y_q1_ordered = y_q1.iloc[q1_order].reset_index(drop=True)
    q1_cut = int(round(len(x_q1_ordered) * 0.8))
    scenarios.append((
        "temporal_next_quarter_q1_to_q2",
        "Next-quarter rolling (Q1 early train, Q1 late valid, Q2 test)",
        SplitData(
            x_train=x_q1_ordered.iloc[:q1_cut].reset_index(drop=True),
            x_valid=x_q1_ordered.iloc[q1_cut:].reset_index(drop=True),
            x_test=x_q2_full.loc[:, x_q1.columns].reset_index(drop=True),
            y_train=y_q1_ordered.iloc[:q1_cut].reset_index(drop=True),
            y_valid=y_q1_ordered.iloc[q1_cut:].reset_index(drop=True),
            y_test=y_q2_full.reset_index(drop=True),
        ),
        TEMPORAL_FN_COST,
    ))

    return scenarios


def build_conditional_policy_row(
    scored,
    seed: int,
    scenario_key: str,
    scenario_title: str,
    fn_cost: float,
    base_fields: dict[str, object],
) -> dict[str, object]:
    threshold, _ = optimize_cost_sensitive_single_threshold(
        scored.y_valid,
        scored.valid_score,
        fp_cost=FP_COST,
        fn_cost=fn_cost,
    )
    valid_auto = binary_metrics(
        scored.y_valid,
        scored.valid_score,
        decision_threshold=threshold,
        fp_cost=FP_COST,
        fn_cost=fn_cost,
    )
    floor = float(valid_auto["baseline_positive_recall"])

    outputs = build_conditional_positive_instance_policy_outputs(
        scored=scored,
        random_state=seed,
        budget=REVIEW_BUDGET,
        decision_threshold=threshold,
        positive_capture_floor=floor,
        fp_cost=FP_COST,
        fn_cost=fn_cost,
    )
    metrics = dict(outputs["test_metrics"])
    metrics.pop("decision_threshold", None)
    outputs.pop("review_mask", None)
    outputs.pop("test_metrics", None)

    return {
        **base_fields,
        "scenario_key": scenario_key,
        "scenario_title": scenario_title,
        "seed": int(seed),
        "policy": "conditional_positive_instance_routing",
        "budget": float(REVIEW_BUDGET),
        "constraint_source": "cost_sensitive_auto",
        **outputs,
        **metrics,
    }


def build_validation_selected_policy_row(
    scored,
    seed: int,
    scenario_key: str,
    scenario_title: str,
    fn_cost: float,
    base_fields: dict[str, object],
) -> dict[str, object]:
    threshold, _ = optimize_cost_sensitive_single_threshold(
        scored.y_valid,
        scored.valid_score,
        fp_cost=FP_COST,
        fn_cost=fn_cost,
    )
    valid_auto = binary_metrics(
        scored.y_valid,
        scored.valid_score,
        decision_threshold=threshold,
        fp_cost=FP_COST,
        fn_cost=fn_cost,
    )
    floor = float(valid_auto["baseline_positive_recall"])

    outputs = build_validation_selected_positive_instance_policy_outputs(
        scored=scored,
        random_state=seed,
        budget=REVIEW_BUDGET,
        decision_threshold=threshold,
        positive_capture_floor=floor,
        fp_cost=FP_COST,
        fn_cost=fn_cost,
    )
    metrics = dict(outputs["test_metrics"])
    metrics.pop("decision_threshold", None)
    outputs.pop("review_mask", None)
    outputs.pop("test_metrics", None)

    return {
        **base_fields,
        "scenario_key": scenario_key,
        "scenario_title": scenario_title,
        "seed": int(seed),
        "policy": "validation_selected_positive_instance_routing",
        "budget": float(REVIEW_BUDGET),
        "constraint_source": "cost_sensitive_auto",
        **outputs,
        **metrics,
    }


def add_capture_gap_vs_auto(frame: pd.DataFrame) -> pd.DataFrame:
    auto_lookup = (
        frame[frame["policy"] == "cost_sensitive_auto"][
            ["scenario_key", "seed", "positive_capture_rate"]
        ]
        .rename(columns={"positive_capture_rate": "auto_positive_capture_rate"})
        .copy()
    )
    merged = frame.merge(auto_lookup, on=["scenario_key", "seed"], how="left")
    merged["capture_gap_vs_cost_sensitive_auto"] = (
        merged["positive_capture_rate"] - merged["auto_positive_capture_rate"]
    )
    return merged


def collect_runs(seeds: tuple[int, ...]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    raw_payload: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []

    temporal_scenarios = build_temporal_scenarios()
    for scenario_key, scenario_title, split, fn_cost in temporal_scenarios:
        for seed in seeds:
            scored = fit_score_model_from_split(
                split,
                random_state=seed,
                scorer_name=SCORER_NAME,
            )
            run_result = evaluate_policies_from_scores(
                scored,
                random_state=seed,
                review_budgets=(REVIEW_BUDGET,),
                fp_cost=FP_COST,
                fn_cost=fn_cost,
            )
            filtered = [
                {
                    "scenario_key": scenario_key,
                    "scenario_title": scenario_title,
                    "seed": int(seed),
                    "fn_cost": float(fn_cost),
                    "scenario_family": "temporal",
                    "rows_train": scored.rows_train,
                    "rows_valid": scored.rows_valid,
                    "rows_test": scored.rows_test,
                    "positive_rate_test": scored.positive_rate_test,
                    **item,
                }
                for item in run_result
                if item["policy"] in ("cost_sensitive_auto", "cost_sensitive_floor_band", "contextual_residual_routing")
                and item["budget"] in (0.0, REVIEW_BUDGET)
            ]
            conditional_row = build_conditional_policy_row(
                scored=scored,
                seed=seed,
                scenario_key=scenario_key,
                scenario_title=scenario_title,
                fn_cost=fn_cost,
                base_fields={
                    "scenario_family": "temporal",
                    "rows_train": scored.rows_train,
                    "rows_valid": scored.rows_valid,
                    "rows_test": scored.rows_test,
                    "positive_rate_test": scored.positive_rate_test,
                    "fn_cost": float(fn_cost),
                },
            )
            filtered.append(conditional_row)
            validation_selected_row = build_validation_selected_policy_row(
                scored=scored,
                seed=seed,
                scenario_key=scenario_key,
                scenario_title=scenario_title,
                fn_cost=fn_cost,
                base_fields={
                    "scenario_family": "temporal",
                    "rows_train": scored.rows_train,
                    "rows_valid": scored.rows_valid,
                    "rows_test": scored.rows_test,
                    "positive_rate_test": scored.positive_rate_test,
                    "fn_cost": float(fn_cost),
                },
            )
            filtered.append(validation_selected_row)
            raw_payload.append({
                "scenario_key": scenario_key,
                "scenario_title": scenario_title,
                "seed": int(seed),
                "fn_cost": float(fn_cost),
                "scenario_family": "temporal",
                "results": filtered,
            })
            rows.extend(filtered)

    binding_keys = (
        "bts_ontime_q1_2024_depdel15_predeparture_sample120k",
        "bts_ontime_q2_2024_depdel15_predeparture_sample120k",
        "bts_ontime_q3_2024_depdel15_predeparture_sample120k",
    )
    for dataset_key in binding_keys:
        x, y = load_xy(dataset_key)
        quarter_label = "Q1 2024" if "_q1_" in dataset_key else "Q2 2024" if "_q2_" in dataset_key else "Q3 2024"
        scenario_key = f"binding_10to1_{quarter_label.lower().replace(' ', '_')}"
        scenario_title = f"Budget-binding sensitivity {quarter_label} (10:1 cost ratio)"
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
                review_budgets=(REVIEW_BUDGET,),
                fp_cost=FP_COST,
                fn_cost=BINDING_FN_COST,
            )
            filtered = [
                {
                    "scenario_key": scenario_key,
                    "scenario_title": scenario_title,
                    "seed": int(seed),
                    "fn_cost": float(BINDING_FN_COST),
                    "scenario_family": "budget_binding",
                    "rows_train": scored.rows_train,
                    "rows_valid": scored.rows_valid,
                    "rows_test": scored.rows_test,
                    "positive_rate_test": scored.positive_rate_test,
                    **item,
                }
                for item in run_result
                if item["policy"] in ("cost_sensitive_auto", "cost_sensitive_floor_band", "contextual_residual_routing")
                and item["budget"] in (0.0, REVIEW_BUDGET)
            ]
            conditional_row = build_conditional_policy_row(
                scored=scored,
                seed=seed,
                scenario_key=scenario_key,
                scenario_title=scenario_title,
                fn_cost=BINDING_FN_COST,
                base_fields={
                    "scenario_family": "budget_binding",
                    "rows_train": scored.rows_train,
                    "rows_valid": scored.rows_valid,
                    "rows_test": scored.rows_test,
                    "positive_rate_test": scored.positive_rate_test,
                    "fn_cost": float(BINDING_FN_COST),
                },
            )
            filtered.append(conditional_row)
            validation_selected_row = build_validation_selected_policy_row(
                scored=scored,
                seed=seed,
                scenario_key=scenario_key,
                scenario_title=scenario_title,
                fn_cost=BINDING_FN_COST,
                base_fields={
                    "scenario_family": "budget_binding",
                    "rows_train": scored.rows_train,
                    "rows_valid": scored.rows_valid,
                    "rows_test": scored.rows_test,
                    "positive_rate_test": scored.positive_rate_test,
                    "fn_cost": float(BINDING_FN_COST),
                },
            )
            filtered.append(validation_selected_row)
            raw_payload.append({
                "scenario_key": scenario_key,
                "scenario_title": scenario_title,
                "seed": int(seed),
                "fn_cost": float(BINDING_FN_COST),
                "scenario_family": "budget_binding",
                "results": filtered,
            })
            rows.extend(filtered)

    rows = add_capture_gap_vs_auto(pd.DataFrame(rows)).to_dict("records")
    return raw_payload, rows


def summarize(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)
    frame = frame[
        frame["policy"].isin(FOCUS_POLICIES)
        & (
            ((frame["policy"] == "cost_sensitive_auto") & (frame["budget"] == 0.0))
            | ((frame["policy"] != "cost_sensitive_auto") & (frame["budget"] == REVIEW_BUDGET))
        )
    ].copy()

    for column in ("floor_feasible", "used_instance_positive_queue"):
        if column not in frame.columns:
            frame[column] = pd.NA

    grouped = frame.groupby(
        ["scenario_family", "scenario_key", "scenario_title", "fn_cost", "policy", "budget"],
        dropna=False,
    )
    summary = grouped.agg(
        n_runs=("seed", "count"),
        auto_expected_cost_mean=("auto_expected_cost", "mean"),
        auto_expected_cost_std=("auto_expected_cost", "std"),
        positive_capture_rate_mean=("positive_capture_rate", "mean"),
        positive_capture_rate_std=("positive_capture_rate", "std"),
        review_rate_mean=("review_rate", "mean"),
        review_rate_std=("review_rate", "std"),
        capture_gap_vs_cost_sensitive_auto_mean=("capture_gap_vs_cost_sensitive_auto", "mean"),
        capture_gap_vs_cost_sensitive_auto_std=("capture_gap_vs_cost_sensitive_auto", "std"),
        floor_feasible_rate=("floor_feasible", lambda s: float(pd.Series(s).dropna().astype(float).mean()) if pd.Series(s).dropna().shape[0] else float("nan")),
        used_instance_positive_queue_rate=("used_instance_positive_queue", lambda s: float(pd.Series(s).dropna().astype(float).mean()) if pd.Series(s).dropna().shape[0] else float("nan")),
    ).reset_index()

    ci = grouped.agg(
        auto_expected_cost_ci95=("auto_expected_cost", ci95_half_width),
        positive_capture_rate_ci95=("positive_capture_rate", ci95_half_width),
        review_rate_ci95=("review_rate", ci95_half_width),
        capture_gap_vs_cost_sensitive_auto_ci95=("capture_gap_vs_cost_sensitive_auto", ci95_half_width),
    ).reset_index()
    summary = summary.merge(
        ci,
        on=["scenario_family", "scenario_key", "scenario_title", "fn_cost", "policy", "budget"],
        how="left",
    )

    comparison_rows: list[dict[str, object]] = []
    for scenario_key, group in frame.groupby("scenario_key", dropna=False):
        scenario_title = str(group["scenario_title"].iloc[0])
        scenario_family = str(group["scenario_family"].iloc[0])
        fn_cost = float(group["fn_cost"].iloc[0])
        pivot = group.pivot_table(
            index="seed",
            columns=["budget", "policy"],
            values=[
                "auto_expected_cost",
                "positive_capture_rate",
                "review_rate",
                "capture_gap_vs_cost_sensitive_auto",
            ],
        )
        left_meta = (
            group[group["policy"] == "conditional_positive_instance_routing"][
                ["seed", "used_instance_positive_queue", "floor_feasible"]
            ]
            .drop_duplicates(subset=["seed"])
            .copy()
            .set_index("seed")
        )

        for left_policy, left_budget, right_policy, right_budget in POLICY_COMPARISONS:
            left_cost_key = ("auto_expected_cost", left_budget, left_policy)
            right_cost_key = ("auto_expected_cost", right_budget, right_policy)
            left_capture_key = ("positive_capture_rate", left_budget, left_policy)
            right_capture_key = ("positive_capture_rate", right_budget, right_policy)
            left_review_key = ("review_rate", left_budget, left_policy)
            right_review_key = ("review_rate", right_budget, right_policy)
            left_gap_key = ("capture_gap_vs_cost_sensitive_auto", left_budget, left_policy)
            right_gap_key = ("capture_gap_vs_cost_sensitive_auto", right_budget, right_policy)
            if left_cost_key not in pivot.columns or right_cost_key not in pivot.columns:
                continue

            cost_delta = pivot[left_cost_key] - pivot[right_cost_key]
            capture_delta = pivot[left_capture_key] - pivot[right_capture_key]
            review_delta = pivot[left_review_key] - pivot[right_review_key]
            capture_gap_delta = pivot[left_gap_key] - pivot[right_gap_key]

            comparison_rows.append({
                "scenario_family": scenario_family,
                "scenario_key": scenario_key,
                "scenario_title": scenario_title,
                "fn_cost": fn_cost,
                "left_policy": left_policy,
                "left_budget": float(left_budget),
                "right_policy": right_policy,
                "right_budget": float(right_budget),
                "n_runs": int(cost_delta.shape[0]),
                "cost_delta_mean": float(cost_delta.mean()),
                "cost_delta_std": float(cost_delta.std(ddof=1)) if cost_delta.shape[0] > 1 else 0.0,
                "cost_delta_ci95": ci95_half_width(cost_delta),
                "capture_delta_mean": float(capture_delta.mean()),
                "capture_delta_std": float(capture_delta.std(ddof=1)) if capture_delta.shape[0] > 1 else 0.0,
                "capture_delta_ci95": ci95_half_width(capture_delta),
                "review_delta_mean": float(review_delta.mean()),
                "review_delta_std": float(review_delta.std(ddof=1)) if review_delta.shape[0] > 1 else 0.0,
                "review_delta_ci95": ci95_half_width(review_delta),
                "capture_gap_delta_mean": float(capture_gap_delta.mean()),
                "capture_gap_delta_std": float(capture_gap_delta.std(ddof=1)) if capture_gap_delta.shape[0] > 1 else 0.0,
                "capture_gap_delta_ci95": ci95_half_width(capture_gap_delta),
                "cost_win_count": int((cost_delta < 0).sum()),
                "capture_nonloss_count": int((capture_delta >= -1e-12).sum()),
                "joint_improvement_count": int(((cost_delta < 0) & (capture_delta >= -1e-12)).sum()),
                "used_instance_positive_queue_rate_left": float(left_meta["used_instance_positive_queue"].dropna().astype(float).mean()) if "used_instance_positive_queue" in left_meta else float("nan"),
                "floor_feasible_rate_left": float(left_meta["floor_feasible"].dropna().astype(float).mean()) if "floor_feasible" in left_meta else float("nan"),
            })

    comparisons = pd.DataFrame(comparison_rows)
    if not comparisons.empty:
        for metric in ("cost_delta", "capture_delta", "review_delta", "capture_gap_delta"):
            comparisons[f"{metric}_ci95_low"] = comparisons[f"{metric}_mean"] - comparisons[f"{metric}_ci95"]
            comparisons[f"{metric}_ci95_high"] = comparisons[f"{metric}_mean"] + comparisons[f"{metric}_ci95"]

    return summary, comparisons


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-seeds", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    seeds = SEEDS[:3] if args.smoke else SEEDS
    if args.max_seeds is not None:
        seeds = seeds[: max(int(args.max_seeds), 1)]

    raw_payload, rows = collect_runs(seeds=tuple(seeds))
    RAW_PATH.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary, comparisons = summarize(rows)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    comparisons.to_csv(COMPARISON_PATH, index=False, encoding="utf-8-sig")

    display = comparisons[
        (comparisons["left_policy"] == "validation_selected_positive_instance_routing")
        & (comparisons["right_policy"] == "contextual_residual_routing")
    ][[
        "scenario_title",
        "n_runs",
        "cost_delta_mean",
        "capture_delta_mean",
        "cost_win_count",
        "capture_nonloss_count",
        "joint_improvement_count",
        "used_instance_positive_queue_rate_left",
        "floor_feasible_rate_left",
    ]].sort_values("scenario_title")
    print(display.to_string(index=False))
    print(f"\nWrote: {RAW_PATH}")
    print(f"Wrote: {SUMMARY_PATH}")
    print(f"Wrote: {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
