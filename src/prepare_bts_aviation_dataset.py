from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "raw" / "bts_cache"
OUTPUT_DIR = ROOT / "data" / "processed"
SAMPLE_SIZE = 120_000
RANDOM_STATE = 42
KEEP_COLUMNS = [
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "Marketing_Airline_Network",
    "IATA_Code_Marketing_Airline",
    "Origin",
    "Dest",
    "OriginState",
    "DestState",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "DistanceGroup",
    "DepTimeBlk",
    "DepDel15",
    "Cancelled",
    "Diverted",
]
RENAME_MAP = {
    "Month": "source_month",
    "DayofMonth": "day_of_month",
    "DayOfWeek": "day_of_week",
    "Marketing_Airline_Network": "marketing_airline_network",
    "IATA_Code_Marketing_Airline": "marketing_airline_code",
    "Origin": "origin_airport",
    "Dest": "dest_airport",
    "OriginState": "origin_state",
    "DestState": "dest_state",
    "CRSElapsedTime": "scheduled_elapsed_minutes",
    "Distance": "distance_miles",
    "DistanceGroup": "distance_group",
    "DepTimeBlk": "scheduled_departure_block",
}
DATASET_SPECS = (
    {
        "key": "bts_ontime_q1_2024_depdel15_predeparture_sample120k",
        "months": ("01", "02", "03"),
        "title": "BTS On-Time Q1 2024 Departure Delay Sample",
    },
    {
        "key": "bts_ontime_q2_2024_depdel15_predeparture_sample120k",
        "months": ("04", "05", "06"),
        "title": "BTS On-Time Q2 2024 Departure Delay Sample",
    },
    {
        "key": "bts_ontime_q3_2024_depdel15_predeparture_sample120k",
        "months": ("07", "08", "09"),
        "title": "BTS On-Time Q3 2024 Departure Delay Sample",
    },
)


def dataset_output_path(dataset_key: str) -> Path:
    return OUTPUT_DIR / f"{dataset_key}.csv"


def dataset_summary_path(dataset_key: str) -> Path:
    return OUTPUT_DIR / f"{dataset_key}_summary.json"


def load_month(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        csv_name = next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        with archive.open(csv_name) as file_obj:
            frame = pd.read_csv(file_obj, usecols=KEEP_COLUMNS, low_memory=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def hhmm_to_hour(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0).astype(int)
    return (numeric // 100).clip(0, 23)


def build_frame(months: tuple[str, ...]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for month in months:
        path = SOURCE_DIR / f"bts_on_time_2024_{month}.zip"
        if not path.exists():
            raise FileNotFoundError(f"Missing BTS cache file: {path}")
        parts.append(load_month(path))

    frame = pd.concat(parts, ignore_index=True)
    frame = frame[
        (frame["Cancelled"] == 0)
        & (frame["Diverted"] == 0)
        & frame["DepDel15"].notna()
    ].copy()
    frame["dep_del15"] = frame["DepDel15"].astype(int)
    frame["scheduled_departure_hour"] = hhmm_to_hour(frame["CRSDepTime"])
    frame["scheduled_arrival_hour"] = hhmm_to_hour(frame["CRSArrTime"])
    frame = frame.rename(columns=RENAME_MAP)
    keep_after_transform = [
        "source_month",
        "day_of_month",
        "day_of_week",
        "marketing_airline_network",
        "marketing_airline_code",
        "origin_airport",
        "dest_airport",
        "origin_state",
        "dest_state",
        "scheduled_departure_hour",
        "scheduled_arrival_hour",
        "scheduled_elapsed_minutes",
        "distance_miles",
        "distance_group",
        "scheduled_departure_block",
        "dep_del15",
    ]
    return frame[keep_after_transform].copy()


def stratified_sample(frame: pd.DataFrame, sample_size: int, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    if len(frame) <= sample_size:
        return frame.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    strata = (
        frame["source_month"].astype(str)
        + "_"
        + frame["dep_del15"].astype(str)
    )
    sampled, _ = train_test_split(
        frame,
        train_size=sample_size,
        stratify=strata,
        random_state=random_state,
    )
    return sampled.reset_index(drop=True)


def write_summary(dataset_key: str, dataset_title: str, frame: pd.DataFrame, months: tuple[str, ...]) -> None:
    summary = {
        "dataset_key": dataset_key,
        "dataset_title": dataset_title,
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "positive_rate": float(frame["dep_del15"].mean()),
        "months": [int(month) for month in months],
        "month_distribution": {
            str(int(month)): int(count)
            for month, count in frame["source_month"].value_counts().sort_index().items()
        },
        "label_distribution": {
            str(int(label)): int(count)
            for label, count in frame["dep_del15"].value_counts().sort_index().items()
        },
        "feature_note": "Only schedule-time, carrier, and airport attributes available before departure are retained.",
        "target_note": "dep_del15 equals 1 when departure delay is at least 15 minutes.",
    }
    dataset_summary_path(dataset_key).write_text(json.dumps(summary, indent=2), encoding="utf-8")


def build_one_dataset(spec: dict[str, object]) -> tuple[str, int, float]:
    dataset_key = str(spec["key"])
    dataset_title = str(spec["title"])
    months = tuple(str(month) for month in spec["months"])

    frame = build_frame(months)
    sampled = stratified_sample(frame, SAMPLE_SIZE)
    sampled.to_csv(dataset_output_path(dataset_key), index=False)
    write_summary(dataset_key, dataset_title, sampled, months)

    print(f"Wrote dataset: {dataset_output_path(dataset_key)}")
    print(f"Wrote summary: {dataset_summary_path(dataset_key)}")
    print(sampled.head().to_string(index=False))
    print(f"\nRows: {len(sampled)}")
    print(f"Positive rate: {sampled['dep_del15'].mean():.4f}\n")
    return dataset_key, len(sampled), float(sampled["dep_del15"].mean())


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for spec in DATASET_SPECS:
        dataset_key, rows, positive_rate = build_one_dataset(spec)
        manifest.append({
            "dataset_key": dataset_key,
            "rows": int(rows),
            "positive_rate": positive_rate,
        })

    manifest_path = OUTPUT_DIR / "bts_aviation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
