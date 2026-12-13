"""Shared CSV handling for the six measured-results reports."""

import argparse
import csv
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "poster/final/data"


def read(folder: Path, name: str) -> list[dict[str, str]]:
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No measurements in {name}")
    return rows


def by_arm(folder: Path, name: str) -> dict[str, dict[str, str]]:
    """Only for tables with one measurement per arm, not per-dataset results."""
    rows = read(folder, name)
    indexed = {row["arm"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate arm in {name}")
    return indexed


def write(stream, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("No matching measurements")
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def report(table):
    parser = argparse.ArgumentParser(description=table.__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Directory of aggregate CSVs")
    args = parser.parse_args()
    write(sys.stdout, table(args.data))
