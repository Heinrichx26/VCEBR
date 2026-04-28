# VCEBR

VCEBR is a public code release for validation-calibrated exact-budget routing in pre-departure flight delay screening. The repository focuses on the deployment layer that converts delay scores into three actions under a fixed manual-review budget:

- automatic negative decision
- manual review
- automatic positive decision

The code uses public Bureau of Transportation Statistics (BTS) On-Time Performance data and reproduces the aviation experiments built from pre-departure fields only. Raw data, processed datasets, experiment outputs, manuscript files, and review materials are intentionally excluded from the public repository.

## Repository layout

```text
VCEBR/
  data/
    raw/
      bts_cache/
    processed/
  results/
  src/
```

## Data preparation

1. Download the 2024 BTS On-Time Performance monthly zip files for January to September.
2. Place the zip files in `data/raw/bts_cache/` with these names:
   - `bts_on_time_2024_01.zip`
   - `bts_on_time_2024_02.zip`
   - `bts_on_time_2024_03.zip`
   - `bts_on_time_2024_04.zip`
   - `bts_on_time_2024_05.zip`
   - `bts_on_time_2024_06.zip`
   - `bts_on_time_2024_07.zip`
   - `bts_on_time_2024_08.zip`
   - `bts_on_time_2024_09.zip`
3. Build the public pre-departure cohorts:

```bash
python src/prepare_bts_aviation_dataset.py
```

This script writes three processed quarterly samples to `data/processed/`:

- `bts_ontime_q1_2024_depdel15_predeparture_sample120k.csv`
- `bts_ontime_q2_2024_depdel15_predeparture_sample120k.csv`
- `bts_ontime_q3_2024_depdel15_predeparture_sample120k.csv`

## Quick smoke test

```bash
python src/smoke_test_dual_queue_policy.py
```

The smoke test runs one seed on the first-quarter cohort and writes a compact JSON summary to `results/aviation_main/`.

## Minimal reproduction path

Run the public aviation pipeline in this order:

```bash
python src/prepare_bts_aviation_dataset.py
python src/smoke_test_dual_queue_policy.py
python src/run_aviation_main_experiment.py
```

The first command builds the processed BTS cohorts, the second checks that the routing pipeline runs end to end, and the third produces the main multi-seed aviation comparison tables under `results/aviation_main/`.

## Main experiment scripts

- `src/run_aviation_main_experiment.py`: main multi-seed policy comparison
- `src/run_aviation_temporal_generalization.py`: temporal transfer experiments
- `src/run_aviation_cost_ratio_sensitivity.py`: operating cost ratio sensitivity
- `src/run_aviation_backbone_robustness.py`: scorer robustness with LightGBM, XGBoost, and CatBoost
- `src/run_aviation_review_sensitivity.py`: non-ideal manual review sensitivity
- `src/run_aviation_budget_mechanism_analysis.py`: mechanism and budget diagnostics

All scripts write their outputs under `results/`. Generated results are local artifacts and are not versioned in this repository.

## Python dependencies

Install the dependencies with:

```bash
pip install -r requirements.txt
```

The main experiments use LightGBM. The scorer-robustness script also uses XGBoost and CatBoost.

## Reproducibility scope

This repository contains the code required to reconstruct the public-data aviation experiments. Public BTS input files must be obtained separately from their original source.
