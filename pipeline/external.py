"""Bound the external training input before pre-processing or estimator allocation."""
import csv
import math
from pathlib import Path

import pandas as pd

from pipeline.preprocess import feature_columns


LIMITS = {
    "estimated_duration_days": (14, 800),
    "estimated_budget_k": (10, 5000),
    "team_size": (2, 44),
    "project_complexity": (1, 5),
    "resource_allocation": (0, 1),
    "risk_indicator_count": (0, 25),
    "outcome": (0, 2),
}
DISCRETE = {"team_size", "project_complexity", "risk_indicator_count", "outcome"}
MAX_BYTES = 6 * 1024**2
MAX_ROWS = 40_000


def read_projects(path: Path) -> pd.DataFrame:
    records = []
    with path.open("rb") as stream:
        total = 0
        while raw := stream.readline(1025):
            total += len(raw)
            if total > MAX_BYTES or len(raw) > 1024 or len(records) >= MAX_ROWS:
                raise ValueError("External CSV exceeds a byte, line or row limit")
            row = next(csv.reader([raw.decode("utf-8-sig" if total == len(raw) else "utf-8")], strict=True))
            if total == len(raw):
                if len(row) != len(LIMITS) or set(row) != set(LIMITS):
                    raise ValueError("Expected the six planning features and outcome only")
                columns = row
                continue
            if len(row) != len(columns) or any(len(v) > 64 for v in row):
                raise ValueError("Unexpected CSV field size or count")
            record = {}
            for name, value in zip(columns, row):
                number = float(value)
                lo, hi = LIMITS[name]
                if (not math.isfinite(number) or not lo <= number <= hi
                        or (name in DISCRETE and not number.is_integer())):
                    raise ValueError(f"Invalid value for {name} on row {len(records) + 2}")
                record[name] = number
            records.append(record)

    frame = pd.DataFrame(records, columns=feature_columns() + ["outcome"])
    counts = frame["outcome"].value_counts()
    if set(counts.index) != {0, 1, 2} or counts.min() < 20:
        raise ValueError("At least 20 examples of each outcome 0, 1 and 2 are required")
    return frame
