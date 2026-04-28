from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from decision_band_core import (
    build_dual_queue_policy_outputs,
    fit_score_model,
)
from risk_data_registry import load_dataset


warnings.filterwarnings("ignore", message=".*force_all_finite.*")


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "aviation_context_diagnostics"
DETAIL_PATH = RESULTS_DIR / "context_review_lift_details.csv"
SUMMARY_PATH = RESULTS_DIR / "top_context_review_groups.csv"

DATASET_KEYS = (
    "bts_ontime_q1_2024_depdel15_predeparture_sample120k",
    "bts_ontime_q2_2024_depdel15_predeparture_sample120k",
    "bts_ontime_q3_2024_depdel15_predeparture_sample120k",
)
SEED = 13
BUDGET = 0.2
SCORER_NAME = "lightgbm"
GROUP_SPECS = (
    ("marketing_airline_code", "Airline", 0.05),
    ("origin_airport", "Origin airport", 0.02),
    ("carrier_block", "Carrier-time block", 0.01),
)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    detail_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for dataset_key in DATASET_KEYS:
        frame, spec = load_dataset(dataset_key)
        y = (frame[spec.target_col] == spec.positive_label).astype(int)
        x = frame.drop(columns=[spec.target_col])

        scored = fit_score_model(x, y, random_state=SEED, scorer_name=SCORER_NAME)
        outputs = build_dual_queue_policy_outputs(
            scored=scored,
            random_state=SEED,
            budget=BUDGET,
            decision_threshold=float(outputs_threshold(scored, y=None)),
            positive_capture_floor=float(outputs_capture_floor(scored)),
        )

        review_mask = outputs["review_mask"]
        test_frame = scored.x_test.reset_index(drop=True).copy()
        test_frame["reviewed"] = review_mask.astype(int)
        test_frame["dep_del15"] = scored.y_test
        test_frame["route"] = test_frame["origin_airport"].astype(str) + "-" + test_frame["dest_airport"].astype(str)
        test_frame["state_pair"] = test_frame["origin_state"].astype(str) + "-" + test_frame["dest_state"].astype(str)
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
                    positive_rate=("dep_del15", "mean"),
                )
                .reset_index()
            )
            grouped = grouped[grouped["reviewed_count"] > 0].copy()
            grouped["flight_share"] = grouped["group_size"] / total_flights
            grouped["review_share"] = grouped["reviewed_count"] / total_reviewed
            grouped["review_share_gap"] = grouped["review_share"] - grouped["flight_share"]
            grouped["review_lift"] = grouped["review_share"] / grouped["flight_share"]
            grouped["review_share_within_group"] = grouped["reviewed_count"] / grouped["group_size"]
            grouped["review_share_of_budget"] = grouped["review_share"]
            grouped["group_label"] = group_label

            eligible = grouped[grouped["flight_share"] >= min_flight_share].copy()
            if eligible.empty:
                eligible = grouped.copy()

            hotspot = eligible.sort_values(
                ["review_share_gap", "review_lift", "reviewed_count"],
                ascending=[False, False, False],
            ).head(1)
            for _, row in hotspot.iterrows():
                summary_rows.append({
                    "dataset_key": dataset_key,
                    "dataset_title": spec.title,
                    "group_type": group_name,
                    "group_label": group_label,
                    "group_value": str(row[group_name]),
                    "flight_share": float(row["flight_share"]),
                    "review_share": float(row["review_share"]),
                    "review_share_gap": float(row["review_share_gap"]),
                    "review_lift": float(row["review_lift"]),
                    "reviewed_count": int(row["reviewed_count"]),
                    "group_size": int(row["group_size"]),
                    "positive_rate": float(row["positive_rate"]),
                })

            grouped = grouped.sort_values(
                ["review_share_gap", "review_lift", "reviewed_count"],
                ascending=[False, False, False],
            )

            for _, row in grouped.iterrows():
                detail_rows.append({
                    "dataset_key": dataset_key,
                    "dataset_title": spec.title,
                    "group_type": group_name,
                    "group_label": group_label,
                    "group_value": str(row[group_name]),
                    "reviewed_count": int(row["reviewed_count"]),
                    "group_size": int(row["group_size"]),
                    "flight_share": float(row["flight_share"]),
                    "review_share": float(row["review_share"]),
                    "review_share_gap": float(row["review_share_gap"]),
                    "review_lift": float(row["review_lift"]),
                    "review_share_within_group": float(row["review_share_within_group"]),
                    "review_share_of_budget": float(row["review_share_of_budget"]),
                    "positive_rate": float(row["positive_rate"]),
                })

    pd.DataFrame(detail_rows).to_csv(DETAIL_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame(summary_rows).to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    print(f"Wrote: {DETAIL_PATH}")
    print(f"Wrote: {SUMMARY_PATH}")


def outputs_threshold(scored, y=None) -> float:
    from decision_band_core import optimize_cost_sensitive_single_threshold

    threshold, _ = optimize_cost_sensitive_single_threshold(scored.y_valid, scored.valid_score)
    return float(threshold)


def outputs_capture_floor(scored) -> float:
    from decision_band_core import binary_metrics

    threshold = outputs_threshold(scored)
    valid_metrics = binary_metrics(scored.y_valid, scored.valid_score, decision_threshold=threshold)
    return float(valid_metrics["baseline_positive_recall"])


if __name__ == "__main__":
    main()
