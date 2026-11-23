"""Regression checks for the experiment scaffold."""

import json
from collections import Counter

import pytest

from analysis import paired_comparison
from config import build_plan, configurations, load_study, schedules
from data import numeric_answer, prepare, read_jsonl, write_jsonl


def test_proposal_matrix_and_controls():
    study = load_study()
    counts = Counter(c.mode for c in configurations(study))
    assert counts == {
        "bf16_ar": 2,
        "direct": 8,
        "hierarchical": 24,
        "replica_to_target": 6,
        "replica_ar": 6,
        "head_to_replica": 24,
    }
    assert len(build_plan(study, "profile")) == 48
    assert len(schedules("hierarchical", study)) == 27


def test_tuning_budgets_match_and_relaxed_schedules_stay_locked():
    study = load_study()
    tuning = build_plan(study, "tune")
    counts = Counter(
        t.experiment.key for t in tuning if t.experiment.mode not in {"bf16_ar", "replica_ar"}
    )
    assert set(counts.values()) == {27}
    locks = {t.experiment.key: t.to_dict()["schedule"] for t in tuning}
    evaluation = build_plan(study, "evaluation", locks)
    assert len(evaluation) == 184
    for trial in evaluation:
        if trial.experiment.mode not in {"bf16_ar", "replica_ar"}:
            assert trial.to_dict()["schedule"] == locks[trial.experiment.key]


def test_evaluation_requires_schedule_locks():
    with pytest.raises(ValueError, match="Missing calibration"):
        build_plan(load_study(), "evaluation")
    assert len(build_plan(load_study(), "evaluation", modes=["bf16_ar"])) == 2


def test_disjoint_reproducible_manifest_and_source_hashes(tmp_path):
    gsm = tmp_path / "gsm.jsonl"
    human = tmp_path / "human.jsonl"
    write_jsonl(gsm, [{"question": f"Problem {i}", "answer": "#### 1"} for i in range(80)])
    write_jsonl(
        human,
        [
            {
                "task_id": f"HumanEval/{i}",
                "prompt": "def f():",
                "entry_point": "f",
                "test": "assert True",
            }
            for i in range(80)
        ],
    )
    for directory in (tmp_path / "a", tmp_path / "b"):
        prepare(str(gsm), str(human), str(directory), load_study())
    calibration = read_jsonl(tmp_path / "a/calibration.jsonl")
    evaluation = read_jsonl(tmp_path / "a/evaluation.jsonl")
    assert len(calibration) == 32 and len(evaluation) == 128
    assert not {r["prompt_id"] for r in calibration} & {r["prompt_id"] for r in evaluation}
    assert calibration == read_jsonl(tmp_path / "b/calibration.jsonl")
    assert json.loads((tmp_path / "a/provenance.json").read_text())["sources"]["gsm8k"]["sha256"]


def test_numeric_final_answer_ignores_reasoning():
    assert numeric_answer("There are 99 items.\n#### 1,234.00") == 1234
    assert numeric_answer("99 was an intermediate result") is None
    assert numeric_answer("#### -3.5") == -3.5


def rows(times, correct):
    return [
        {
            "prompt_id": str(i),
            "latency_s": time,
            "correct": ok,
            "expected_repetitions": 1,
            "repetition": 0,
        }
        for i, (time, ok) in enumerate(zip(times, correct, strict=False))
    ]


def test_speedup_is_ratio_of_totals_and_failures_count():
    result = paired_comparison(
        rows([10, 2], [True, True]), rows([2, 2], [True, False]), samples=100
    )
    assert result["speedup"] == 3
    assert result["accuracy"] == 0.5
    assert result["accuracy_loss"] == 0.5
    assert result == paired_comparison(
        rows([10, 2], [True, True]), rows([2, 2], [True, False]), samples=100
    )


def test_analysis_rejects_missing_pairs_and_unscored_code():
    with pytest.raises(ValueError, match="identical prompt sets"):
        paired_comparison(rows([1, 2], [True, True]), rows([1], [True]))
    with pytest.raises(ValueError, match="unscored"):
        paired_comparison(rows([1], [True]), rows([1], [None]))
