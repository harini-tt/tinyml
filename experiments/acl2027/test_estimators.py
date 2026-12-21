"""Estimator fixtures including a completion which ends during shared prefill."""

import csv
import numpy as np
from . import diagnostics


def test_pooled_rate_and_prompt_pairs():
    from .inference import ci_throughput, token_hash

    idx = np.array([[0, 0], [1, 1], [0, 1]])
    got = ci_throughput([10, 30], [1, 3], [10, 20], [1, 1], idx)
    assert np.isclose(got["estimate"], (40 / 4) / (30 / 2))
    assert got["lo"] < got["estimate"] < got["hi"]
    assert token_hash([1, 2]) != token_hash([12])


def test_prefill_only_and_pairing(tmp_path, monkeypatch):
    rows = [
        dict(prompt_id="p1", n=1, dataset="chat"),
        dict(prompt_id="p2", n=2, dataset="chat"),
    ]

    def per_arm(_):
        for kind in ["shared", "direct", "native"]:
            stats = []
            for row in rows:
                n = row["n"] - int(kind == "direct")
                sums = {}
                for delta in [0.0, 0.25, 0.5, 1.0, 2.0]:
                    name = ("d" if kind == "direct" else "s") + str(delta)
                    tv = 0.01 * delta * (row["n"] - 1)
                    sums[name] = [delta * tv, delta * tv, tv]
                if kind != "direct":
                    sums["r"] = [0.05 * (row["n"] - 1)] * 3
                traces = [dict(n=n, sums=sums)] if n > 0 else []
                stats.append((row, traces))
            yield (
                kind,
                {"args": {"kl": True, "seed": 17}, "teacher_sha256": "toy"},
                stats,
            )

    monkeypatch.setattr(diagnostics, "selected", per_arm)
    diagnostics.divergence([tmp_path], tmp_path)
    with (tmp_path / "kl.csv").open() as f:
        summary = {r["method"]: r for r in csv.DictReader(f) if r["task"] == "all"}
    for method in ["d1.0", "s1.0"]:
        assert int(summary[method]["positions"]) == 3
        assert float(summary[method]["forward_kl_per_sequence"]) == 0.005
        assert float(summary[method]["forward_kl_per_token"]) == 0.01 / 3


def test_tight_binary_retention_bound():
    import pytest
    from .diagnostics import retention_bounds

    for delta in (0, 0.01, 0.25, 0.5, 1, 2):
        p = np.array([1, np.exp(delta)]) / (1 + np.exp(delta))
        s = p[::-1]
        m = np.abs(p - s).sum() / 2
        kl = (p * np.log(p / s)).sum()
        bounds = retention_bounds([m], [kl], [1], delta)
        assert np.isclose(bounds["upper_per_token"], kl)
        assert np.isclose(bounds["worst_per_token"], kl)
    with pytest.raises(AssertionError):
        retention_bounds([0.1], [0.11], [1], 1)


def test_screening_compares_only_paired_candidates(tmp_path, monkeypatch):
    cfg = dict(args={"screen": True, "panel": "smoke"}, env={"TINYML_HIER_DELTA": "1"})
    row = dict(prompt_id="smoke/one", dataset="smoke")
    block = dict(
        accepted=2,
        raw=[1, -1, 1, 1],
        replica=[2, 3, 1, 1],
        target=[2, 3, 3, 1],
        raw_gap=[2, 0, 1.5, 0],
        replica_gap=[0, 0, 1.5, 0],
    )

    def selected(_):
        yield "screen", cfg, [(row, [block])]

    monkeypatch.setattr(diagnostics, "selected", selected)
    diagnostics.screen(tmp_path, tmp_path)
    with (tmp_path / "screen.csv").open() as f:
        res = {(r["selection"], r["method"]): r for r in csv.DictReader(f) if r["task"] == "all"}
    assert int(res["reached", "raw"]["n"]) == 2
    assert int(res["all_submitted", "raw"]["n"]) == 3
    assert float(res["reached", "raw"]["reject_pct"]) == 100
    assert float(res["reached", "screened"]["reject_pct"]) == 50
