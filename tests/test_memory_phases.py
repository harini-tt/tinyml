import os
import sys

import pytest

from tools.engaging.memory_phases import run_sampled, summarize


def test_nvml_sampler_survives_engine_exit(tmp_path):
    pid_file = tmp_path / "engine-parent"
    receipt = tmp_path / "sampler-after-engine"
    engine = "import os,sys; from pathlib import Path; Path(sys.argv[1]).write_text(str(os.getppid()))"
    sampler = ("import os,sys; from pathlib import Path; print('GPU-test', flush=True); sys.stdin.read(); "
               "assert int(Path(sys.argv[1]).read_text()) == os.getppid(); "
               "Path(sys.argv[2]).write_text(str(os.getppid()))")
    run_sampled([sys.executable, "-c", sampler, str(pid_file), str(receipt)],
                [sys.executable, "-c", engine, str(pid_file)], "GPU-test")
    assert receipt.read_text() == str(os.getpid())


def test_sampled_high_water_uses_only_observed_window(tmp_path):
    f = tmp_path / "power.csv"
    f.write_text("mono_ns,used_bytes\n100,43\n110,75\n120,93\n130,28\n140,22\n")
    stats = summarize(f, [dict(name="load", start=110, end=125), dict(name="short/1", start=131, end=135)])
    assert stats["load"] == dict(samples=2, max_bytes=93, min_bytes=75, last_bytes=93, max_gap_ms=.00001)
    assert stats["short/1"]["samples"] == 0
    assert stats["short/1"]["max_bytes"] is None
    with pytest.raises(ValueError, match="No sample"):
        summarize(f, [dict(name="warmup", start=1000, end=2000)])
