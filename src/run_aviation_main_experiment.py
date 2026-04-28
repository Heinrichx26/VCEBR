from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from decision_band_core import DEFAULT_REVIEW_BUDGETS, run_single_experiment
from risk_data_registry import get_dataset_keys, load_dataset


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_main"
RAW_PATH = RESULTS_DIR / "multi_seed_raw_results.json"
SUMMARY_CSV_PATH = RESULTS_DIR / "policy_summary.csv"
FOCUS_CSV_PATH = RESULTS_DIR / "budget20_focus_summary.csv"
COMPARISON_CSV_PATH = RESULTS_DIR / "paired_cost_comparisons.csv"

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
POLICY_COMPARISONS = (
    ("contextual_residual_routing", 0.2, "cost_sensitive_auto", 0.0),
    ("contextual_residual_routing", 0.2, "optimized_band", 0.2),
    ("contextual_residual_routing", 0.2, "cost_sensitive_floor_band", 0.2),
    ("contextual_residual_routing", 0.2, "global_error_floor_routing", 0.2),
    ("contextual_residual_routing", 0.2, "threshold_margin_review", 0.2),
    ("contextual_residual_routing", 0.2, "score_global_triage", 0.2),
    ("contextual_residual_routing", 0.2, "global_error_defer", 0.2),
)


def ci95_half_width(series: pd.Series) -> float:
    if len(series) <= 1:
        return 0.0
    return float(1.96 * series.std(ddof=1) / (len(series) ** 0.5))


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
                review_budgets=DEFAULT_REVIEW_BUDGETS,
                scorer_name=SCORER_NAME,
            )
            raw_payload.append({
                "dataset_key": key,
                "dataset_title": spec.title,
                "seed": seed,
                **run_result,
            })

            for item in run_result["results"]:
                rows.append({
                    "dataset_key": key,
                    "dataset_title": spec.title,
                    "seed": seed,
                    **item,
                })

    return raw_payload, rows


def summarize(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)

    grouped = frame.groupby(["dataset_key", "dataset_title", "policy", "budget"], dropna=False)
    summary = grouped.agg(
        n_runs=("seed", "count"),
        auto_expected_cost_mean=("auto_expected_cost", "mean"),
        auto_expected_cost_std=("auto_expected_cost", "std"),
        positive_capture_rate_mean=("positive_capture_rate", "mean"),
        positive_capture_rate_std=("positive_capture_rate", "std"),
        review_rate_mean=("review_rate", "mean"),
        review_rate_std=("review_rate", "std"),
        automation_rate_mean=("automation_rate", "mean"),
        roc_auc_mean=("roc_auc", "mean"),
        pr_auc_mean=("pr_auc", "mean"),
        baseline_expected_cost_mean=("baseline_expected_cost", "mean"),
    ).reset_index()

    ci = grouped.agg(
        auto_expected_cost_ci95=("auto_expected_cost", ci95_half_width),
        positive_capture_rate_ci95=("positive_capture_rate", ci95_half_width),
        review_rate_ci95=("review_rate", ci95_half_width),
    ).reset_index()
    summary = summary.merge(ci, on=["dataset_key", "dataset_title", "policy", "budget"], how="left")

    for metric in ("auto_expected_cost", "positive_capture_rate", "review_rate"):
        summary[f"{metric}_ci95_low"] = summary[f"{metric}_mean"] - summary[f"{metric}_ci95"]
        summary[f"{metric}_ci95_high"] = summary[f"{metric}_mean"] + summary[f"{metric}_ci95"]

    focus = summary[summary["budget"].isin([0.0, 0.2])].copy()
    focus["budget_label"] = focus["budget"].map({0.0: "0%", 0.2: "20%"})
    focus = focus.sort_values(["dataset_key", "budget", "policy"])

    comparison_rows: list[dict[str, object]] = []
    for dataset_key, dataset_frame in frame.groupby("dataset_key"):
        dataset_title = str(dataset_frame["dataset_title"].iloc[0])
        pivot = dataset_frame.pivot_table(
            index="seed",
            columns=["budget", "policy"],
            values=["auto_expected_cost", "positive_capture_rate"],
        )
        for left_policy, left_budget, right_policy, right_budget in POLICY_COMPARISONS:
            left_cost_key = ("auto_expected_cost", left_budget, left_policy)
            right_cost_key = ("auto_expected_cost", right_budget, right_policy)
            left_capture_key = ("positive_capture_rate", left_budget, left_policy)
            right_capture_key = ("positive_capture_rate", right_budget, right_policy)
            if left_cost_key not in pivot.columns or right_cost_key not in pivot.columns:
                continue

            cost_delta = pivot[left_cost_key] - pivot[right_cost_key]
            capture_delta = pivot[left_capture_key] - pivot[right_capture_key]
            comparison_rows.append({
                "dataset_key": dataset_key,
                "dataset_title": dataset_title,
                "left_policy": left_policy,
                "left_budget": float(left_budget),
                "right_policy": right_policy,
                "right_budget": float(right_budget),
                "n_runs": int(cost_delta.shape[0]),
                "cost_delta_mean": float(cost_delta.mean()),
                "cost_delta_std": float(cost_delta.std(ddof=1)),
                "cost_delta_ci95": ci95_half_width(cost_delta),
                "capture_delta_mean": float(capture_delta.mean()),
                "capture_delta_std": float(capture_delta.std(ddof=1)),
                "capture_delta_ci95": ci95_half_width(capture_delta),
                "cost_win_count": int((cost_delta < 0).sum()),
                "capture_noninferior_count": int((capture_delta >= -1e-12).sum()),
            })

    comparisons = pd.DataFrame(comparison_rows)
    if not comparisons.empty:
        comparisons["cost_delta_ci95_low"] = comparisons["cost_delta_mean"] - comparisons["cost_delta_ci95"]
        comparisons["cost_delta_ci95_high"] = comparisons["cost_delta_mean"] + comparisons["cost_delta_ci95"]
        comparisons["capture_delta_ci95_low"] = comparisons["capture_delta_mean"] - comparisons["capture_delta_ci95"]
        comparisons["capture_delta_ci95_high"] = comparisons["capture_delta_mean"] + comparisons["capture_delta_ci95"]

    return summary, focus, comparisons


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_payload, rows = collect_runs()
    RAW_PATH.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary, focus, comparisons = summarize(rows)
    summary.to_csv(SUMMARY_CSV_PATH, index=False, encoding="utf-8-sig")
    focus.to_csv(FOCUS_CSV_PATH, index=False, encoding="utf-8-sig")
    comparisons.to_csv(COMPARISON_CSV_PATH, index=False, encoding="utf-8-sig")

    display = focus[
        (focus["budget"] == 0.2)
        & (focus["policy"].isin([
            "cost_sensitive_auto",
            "global_error_floor_routing",
            "threshold_margin_review",
            "score_global_triage",
            "global_error_defer",
            "cost_sensitive_floor_band",
            "contextual_residual_routing",
        ]))
    ][[
        "dataset_key",
        "policy",
        "auto_expected_cost_mean",
        "auto_expected_cost_ci95_low",
        "auto_expected_cost_ci95_high",
        "positive_capture_rate_mean",
        "positive_capture_rate_ci95_low",
        "positive_capture_rate_ci95_high",
        "review_rate_mean",
    ]]
    print(display.to_string(index=False))
    print(f"\nWrote: {RAW_PATH}")
    print(f"Wrote: {SUMMARY_CSV_PATH}")
    print(f"Wrote: {FOCUS_CSV_PATH}")
    print(f"Wrote: {COMPARISON_CSV_PATH}")


if __name__ == "__main__":
    main()
