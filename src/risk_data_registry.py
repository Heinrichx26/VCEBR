from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    path: Path
    target_col: str
    positive_label: object
    include_in_smoke: bool
    note: str


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


DATASET_SPECS: dict[str, DatasetSpec] = {
    "bts_ontime_q1_2024_depdel15_predeparture_sample120k": DatasetSpec(
        key="bts_ontime_q1_2024_depdel15_predeparture_sample120k",
        title="BTS On-Time Q1 2024 Departure Delay Sample",
        path=ROOT / "data" / "processed" / "bts_ontime_q1_2024_depdel15_predeparture_sample120k.csv",
        target_col="dep_del15",
        positive_label=1,
        include_in_smoke=True,
        note="Pre-departure BTS sample with schedule, carrier, and airport attributes only.",
    ),
    "bts_ontime_q2_2024_depdel15_predeparture_sample120k": DatasetSpec(
        key="bts_ontime_q2_2024_depdel15_predeparture_sample120k",
        title="BTS On-Time Q2 2024 Departure Delay Sample",
        path=ROOT / "data" / "processed" / "bts_ontime_q2_2024_depdel15_predeparture_sample120k.csv",
        target_col="dep_del15",
        positive_label=1,
        include_in_smoke=True,
        note="Pre-departure BTS sample with schedule, carrier, and airport attributes only.",
    ),
    "bts_ontime_q3_2024_depdel15_predeparture_sample120k": DatasetSpec(
        key="bts_ontime_q3_2024_depdel15_predeparture_sample120k",
        title="BTS On-Time Q3 2024 Departure Delay Sample",
        path=ROOT / "data" / "processed" / "bts_ontime_q3_2024_depdel15_predeparture_sample120k.csv",
        target_col="dep_del15",
        positive_label=1,
        include_in_smoke=True,
        note="Pre-departure BTS sample with schedule, carrier, and airport attributes only.",
    ),
}


def get_dataset_keys(task_family: str | None = None, smoke_only: bool = False) -> list[str]:
    if task_family not in (None, "aviation"):
        return []
    keys: list[str] = []
    for key, spec in DATASET_SPECS.items():
        if smoke_only and not spec.include_in_smoke:
            continue
        keys.append(key)
    return keys


def load_dataset(key: str) -> tuple[pd.DataFrame, DatasetSpec]:
    spec = DATASET_SPECS[key]
    frame = load_csv(spec.path)
    if spec.target_col not in frame.columns:
        raise KeyError(f"Target column {spec.target_col!r} not found for dataset {key!r}")
    return frame, spec
