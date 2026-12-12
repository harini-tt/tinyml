"""Release charts should need only plotting code and the committed aggregates."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from experiments import main_results
from experiments._tables import DATA

ROOT = Path(__file__).resolve().parents[1]


def test_paper_clis_without_runs_or_prebuilt_figures(tmp_path):
    # Exercise a minimal distribution, without .results, model code, or poster PDFs.
    for pattern in (
        "analysis/*.py", "experiments/*.py", "poster/final/data/*.csv",
        "poster/final/scripts/plot_figures.py", "poster/exp1_four_models/plot.py",
        "poster/exp1_four_models/data/gemma_decode_phases.csv",
    ):
        for source in ROOT.glob(pattern):
            dest = tmp_path / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)

    for target in ("tables", "figures"):
        subprocess.run(
            [sys.executable, "-m", f"analysis.generate_{target}", "--output", target],
            cwd=tmp_path, check=True,
        )
    report = (tmp_path / "tables/paper.md").read_text(encoding="utf-8")
    assert "Exact vs. stock DFlash" in report and "1.42× / 16.8" in report
    assert "Relaxed vs. tuned DFlash" in report and "1.68× / 45.7" in report
    assert "5.9680× [5.6010, 6.3711] | 1.6762× [1.6239, 1.7263]" in report
    assert "Untouched | RTX A6000 | 320 | 1 | 1.5816×" in report
    assert report.count("QuantSpec") == report.count("Unchecked 4-bit") == 2
    expected = {
        "readable-quality", "readable-baselines", "readable-slack", "readable-buffer",
        "readable-batch", "readable-precision", "readable-multibench",
        "fig_l40s_four_model", "fig_l40s_speedup_by_benchmark", "fig_gemma_decode_phases",
    }
    for stem in expected:
        assert (tmp_path / "figures" / f"{stem}.pdf").read_bytes().startswith(b"%PDF-")


def test_four_model_control_cannot_silently_switch_to_tuned_exact(tmp_path):
    source = DATA / "l40s_four_model_data.csv"
    rows = source.read_text(encoding="utf-8").replace("direct_stock_d0", "direct_d0", 1)
    (tmp_path / source.name).write_text(rows, encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected Exact baseline"):
        list(main_results.table(tmp_path))
