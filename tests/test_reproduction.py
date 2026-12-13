"""Repository entry points must work without models, credentials or GPU access."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

from analysis import generate_tables
from experiments import batch_scaling
from experiments._tables import DATA
from scripts import quantize_replica
from steve.config import load_study

ROOT = Path(__file__).resolve().parents[1]


def test_reports_match_curated_references_and_refuse_overwrite(tmp_path):
    out = tmp_path / "tables"
    generate_tables.generate(out)
    expected = {
        "main_results": 8, "accuracy": 12, "slack_sweep": 10,
        "buffer_sweep": 18, "batch_scaling": 12, "replica_precision": 8,
    }
    assert {p.stem for p in out.glob("*.csv")} == expected.keys()
    for name, count in expected.items():
        path = out / f"{name}.csv"
        assert path.read_bytes() == (ROOT / "results/reference" / path.name).read_bytes()
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == count
        assert not ({"job", "gpu_uuid", "prompt", "completion"} & rows[0].keys())
    with pytest.raises(FileExistsError):
        generate_tables.generate(out)


def test_reference_check_requires_complete_byte_identical_csv_set(tmp_path):
    out = tmp_path / "tables"
    reference = ROOT / "results/reference"
    generate_tables.generate(out)
    generate_tables.verify(out, reference)
    table = out / "accuracy.csv"
    table.rename(out / "unexpected.csv")
    with pytest.raises(ValueError, match="missing=.*accuracy.csv.*unexpected.csv"):
        generate_tables.verify(out, reference)
    (out / "unexpected.csv").rename(table)
    table.write_bytes(table.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="accuracy.csv differs"):
        generate_tables.verify(out, reference)


def test_batch_report_rejects_duplicate_and_unpaired_measurements(tmp_path):
    batch = (DATA / "table_bsz_standard.csv").read_text()
    intervals = (DATA / "batch_intervals.csv").read_text().splitlines(keepends=True)
    (tmp_path / "table_bsz_standard.csv").write_text(batch)
    path = tmp_path / "batch_intervals.csv"
    path.write_text("".join(intervals + intervals[1:2]))
    with pytest.raises(ValueError, match="Duplicate arm"):
        list(batch_scaling.table(tmp_path))
    path.write_text("".join(intervals[:-1]))
    with pytest.raises(ValueError, match="confidence intervals"):
        list(batch_scaling.table(tmp_path))


def test_reproduction_refuses_existing_output_from_another_directory(tmp_path):
    marker = tmp_path / "do-not-replace"
    marker.write_text("saved")
    result = subprocess.run(
        [ROOT / "reproduce.sh", "--output", tmp_path], cwd=tmp_path,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": sys.prefix}, capture_output=True,
    )
    assert result.returncode != 0
    assert list(tmp_path.iterdir()) == [marker] and marker.read_text() == "saved"


def test_studies_resolve_without_staging_copies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_study() == load_study(ROOT / "configs/study.toml")
    for study in (ROOT / "configs").glob("study*.toml"):
        assert load_study(study.name) == load_study(study)
    pinned = ROOT / "experiments/studies/study.exp2.l40s.toml"
    assert load_study(pinned.name) == load_study(pinned)
    assert not list(tmp_path.iterdir())


def test_default_model_commands_plan_only(tmp_path):
    env = {**os.environ, "PYTHON": sys.executable, "HF_HUB_OFFLINE": "1"}
    result = subprocess.run(
        [ROOT / "scripts/download_models.sh"], cwd=tmp_path, env=env,
        check=True, capture_output=True, text=True,
    )
    model = load_study("study.exp2.l40s.toml")["models"]["qwen3_8b"]
    assert model["revision"] in result.stdout and model["head_revision"] in result.stdout
    plan = quantize_replica.main([
        "--root", str(tmp_path / "weights"), "--model", "qwen3_8b", "--precision", "int4",
    ])
    assert plan.scheme == "W4A16" and plan.revision == model["revision"]
    assert not (tmp_path / "weights").exists()
