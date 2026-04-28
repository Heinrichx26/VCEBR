from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from decision_band_core import evaluate_policies_from_scores, fit_score_model
from risk_data_registry import load_dataset


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "results" / "aviation_main" / "smoke_dual_queue_q1_seed13.json"
DATASET_KEY = "bts_ontime_q1_2024_depdel15_predeparture_sample120k"
SEED = 13
POLICIES = (
    "cost_sensitive_auto",
    "threshold_margin_review",
    "score_global_triage",
    "global_error_defer",
    "global_error_floor_routing",
    "optimized_band",
    "cost_sensitive_floor_band",
    "contextual_residual_routing",
)


def main() -> None:
    frame, spec = load_dataset(DATASET_KEY)
    y = (frame[spec.target_col] == spec.positive_label).astype(int)
    x = frame.drop(columns=[spec.target_col])

    scored = fit_score_model(
        x,
        y,
        random_state=SEED,
        scorer_name="lightgbm",
    )
    results = evaluate_policies_from_scores(
        scored,
        random_state=SEED,
        review_budgets=(0.2,),
    )

    selected = [
        item for item in results
        if (item["policy"] in POLICIES and (item["budget"] in (0.0, 0.2)))
    ]
    display = pd.DataFrame(selected)[[
        "policy",
        "budget",
        "auto_expected_cost",
        "positive_capture_rate",
        "review_rate",
        "automation_rate",
    ]].sort_values(["budget", "policy"])
    print(display.to_string(index=False))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
