"""Create a small, uniformly sampled CSV from the mapped public source data."""
import argparse
import random
from pathlib import Path

import pandas as pd

from data_loader import _read_mapping, REAL_DATA_FILE


def mapped_columns(mapping: dict) -> tuple[list[str], list[str]]:
    keys = ("date_time", "date", "time", "latitude", "longitude", "severity",
            "weather", "junction", "pedestrian_crossing", "traffic_signal", "road_type")
    selected = list(dict.fromkeys(mapping[key] for key in keys if mapping.get(key)))
    required = [mapping[key] for key in ("latitude", "longitude", "severity") if mapping.get(key)]
    if mapping.get("date_time"):
        required.append(mapping["date_time"])
    else:
        required.extend(mapping[key] for key in ("date", "time") if mapping.get(key))
    if len(required) < 4:
        raise ValueError("Mapping must define latitude, longitude, severity, and a date/time.")
    return selected, required


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Downloaded source CSV path")
    parser.add_argument("--output", default=str(REAL_DATA_FILE), help="Sampled CSV output path")
    parser.add_argument("--rows", type=int, default=50_000, help="Maximum sample size")
    parser.add_argument("--chunksize", type=int, default=25_000, help="Rows read per CSV chunk")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible reservoir-sample seed")
    args = parser.parse_args()
    if args.rows < 1 or args.chunksize < 1:
        parser.error("--rows and --chunksize must be positive integers")

    source = Path(args.input)
    output = Path(args.output)
    if not source.is_file():
        parser.error(f"Source CSV not found: {source}")
    if source.resolve() == output.resolve():
        parser.error("Output must not overwrite the downloaded source CSV")

    mapping = _read_mapping()
    columns, required = mapped_columns(mapping)
    header = pd.read_csv(source, nrows=0, encoding="utf-8-sig").columns.tolist()
    missing = [column for column in required if column not in header]
    if missing:
        parser.error("Source CSV is missing required mapped columns: " + ", ".join(missing))
    selected_columns = set(columns)
    columns = [column for column in header if column in selected_columns]

    rng = random.Random(args.seed)
    reservoir = []
    seen = 0
    reader = pd.read_csv(
        source, usecols=columns, chunksize=args.chunksize, low_memory=False,
        encoding="utf-8-sig",
    )
    for chunk in reader:
        for row in chunk.itertuples(index=False, name=None):
            if seen < args.rows:
                reservoir.append(row)
            else:
                index = rng.randrange(seen + 1)
                if index < args.rows:
                    reservoir[index] = row
            seen += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(reservoir, columns=columns).to_csv(output, index=False)
    print(f"Read {seen:,} source rows; saved {len(reservoir):,} sampled rows to {output}")
    print(f"Kept source columns: {', '.join(columns)}")


if __name__ == "__main__":
    main()
