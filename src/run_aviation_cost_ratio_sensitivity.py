from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from decision_band_core import evaluate_policies_from_scores, fit_score_model
from risk_data_registry import get_dataset_keys, load_dataset


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_cost_ratio_sensitivity"
RAW_PATH = RESULTS_DIR / "cost_ratio_raw_results.json"
SUMMARY_PATH = RESULTS_DIR / "cost_ratio_summary.csv"
COMPARISON_PATH = RESULTS_DIR / "cost_ratio_comparisons.csv"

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
COST_RATIOS = (3.0, 5.0, 10.0)
SCORER_NAME = "lightgbm"
REVIEW_BUDGET = 0.2
FOCUS_POLICIES = (
    "cost_sensitive_auto",
    "cost_sensitive_floor_band",
    "contextual_residual_routing",
)
POLICY_COMPARISONS = (
    ("contextual_residual_routing", 0.2, "cost_sensitive_auto", 0.0),
    ("contextual_residual_routing", 0.2, "cost_sensitive_floor_band", 0.2),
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
            scored = fit_score_model(x, y, random_state=seed, scorer_name=SCORER_NAME)
            for fn_cost in COST_RATIOS:
                run_result = evaluate_policies_from_scores(
                    scored,
                    random_state=seed,
                    review_budgets=(REVIEW_BUDGET,),
                    fp_cost=1.0,
                    fn_cost=fn_cost,
                )
                raw_payload.append({
                    "dataset_key": key,
                    "dataset_title": spec.title,
                    "seed": seed,
                    "scorer_name": SCORER_NAME,
                    "fp_cost": 1.0,
                    "fn_cost": fn_cost,
                    "cost_ratio_label": f"{int(fn_cost)}:1",
                    "results": run_result,
                })
                for item in run_result:
                    rows.append({
                        "dataset_key": key,
                        "dataset_title": spec.title,
                        "seed": seed,
                        "scorer_name": SCORER_NAME,
                        "fp_cost": 1.0,
                        "fn_cost": fn_cost,
                        "cost_ratio_label": f"{int(fn_cost)}:1",
                        **item,
                    })

    return raw_payload, rows


def summarize(rows: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)
    frame = frame[frame["policy"].isin(FOCUS_POLICIES)].copy()
    frame = frame[
        ((frame["budget"] == REVIEW_BUDGET) & (frame["policy"] != "cost_sensitive_auto"))
        | ((frame["budget"] == 0.0) & (frame["policy"] == "cost_sensitive_auto"))
    ].copy()

    grouped = frame.groupby(
        ["dataset_key", "dataset_title", "cost_ratio_label", "fn_cost", "policy", "budget"],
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
    ).reset_index()

    ci = grouped.agg(
        auto_expected_cost_ci95=("auto_expected_cost", ci95_half_width),
        positive_capture_rate_ci95=("positive_capture_rate", ci95_half_width),
        review_rate_ci95=("review_rate", ci95_half_width),
    ).reset_index()
    summary = summary.merge(
        ci,
        on=["dataset_key", "dataset_title", "cost_ratio_label", "fn_cost", "policy", "budget"],
        how="left",
    )

    comparison_rows: list[dict[str, object]] = []
    for (dataset_key, fn_cost), group in frame.groupby(["dataset_key", "fn_cost"], dropna=False):
        dataset_title = str(group["dataset_title"].iloc[0])
        cost_ratio_label = str(group["cost_ratio_label"].iloc[0])
        pivot = group.pivot_table(
            index="seed",
            columns=["budget", "policy"],
            values=["auto_expected_cost", "positive_capture_rate", "review_rate"],
        )
        for left_policy, left_budget, right_policy, right_budget in POLICY_COMPARISONS:
            left_cost_key = ("auto_expected_cost", left_budget, left_policy)
            right_cost_key = ("auto_expected_cost", right_budget, right_policy)
            left_capture_key = ("positive_capture_rate", left_budget, left_policy)
            right_capture_key = ("positive_capture_rate", right_budget, right_policy)
            left_review_key = ("review_rate", left_budget, left_policy)
            right_review_key = ("review_rate", right_budget, right_policy)
            if left_cost_key not in pivot.columns or right_cost_key not in pivot.columns:
                continue

            cost_delta = pivot[left_cost_key] - pivot[right_cost_key]
            capture_delta = pivot[left_capture_key] - pivot[right_capture_key]
            review_delta = pivot[left_review_key] - pivot[right_review_key]
            comparison_rows.append({
                "dataset_key": dataset_key,
                "dataset_title": dataset_title,
                "cost_ratio_label": cost_ratio_label,
                "fn_cost": float(fn_cost),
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
                "review_delta_mean": float(review_delta.mean()),
                "review_delta_std": float(review_delta.std(ddof=1)),
                "review_delta_ci95": ci95_half_width(review_delta),
                "cost_win_count": int((cost_delta < 0).sum()),
                "capture_nonloss_count": int((capture_delta >= -1e-12).sum()),
            })

    comparisons = pd.DataFrame(comparison_rows)
    if not comparisons.empty:
        for metric in ("cost_delta", "capture_delta", "review_delta"):
            comparisons[f"{metric}_ci95_low"] = comparisons[f"{metric}_mean"] - comparisons[f"{metric}_ci95"]
            comparisons[f"{metric}_ci95_high"] = comparisons[f"{metric}_mean"] + comparisons[f"{metric}_ci95"]

    return summary, comparisons


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_payload, rows = collect_runs()
    RAW_PATH.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary, comparisons = summarize(rows)
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    comparisons.to_csv(COMPARISON_PATH, index=False, encoding="utf-8-sig")

    display = summary[summary["policy"] == "contextual_residual_routing"][
        [
            "dataset_key",
            "fn_cost",
            "cost_ratio_label",
            "auto_expected_cost_mean",
            "positive_capture_rate_mean",
            "review_rate_mean",
        ]
    ].sort_values(["dataset_key", "fn_cost"])
    print(display.to_string(index=False))
    print(f"\nWrote: {RAW_PATH}")
    print(f"Wrote: {SUMMARY_PATH}")
    print(f"Wrote: {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
