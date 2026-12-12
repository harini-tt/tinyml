"""Regression checks for the experiment scaffold."""

import json
from collections import Counter

import pytest

from benchmarks.metrics import paired_comparison
from steve.config import build_plan, configurations, generation_budget, load_study, schedules, split_counts
from benchmarks.datasets import format_prompt, grade, numeric_answer, prepare
from steve.utils import read_jsonl, write_jsonl
from benchmarks.evaluate import validate_manifest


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
    study = load_study()
    gsm = tmp_path / "gsm.jsonl"
    human = tmp_path / "human.jsonl"
    write_jsonl(gsm, [{"question": f"Problem {i}", "answer": "#### 1"} for i in range(1319)])
    write_jsonl(
        human,
        [
            {
                "task_id": f"HumanEval/{i}",
                "prompt": "def f():",
                "entry_point": "f",
                "test": "assert True",
            }
            for i in range(164)
        ],
    )
    for directory in (tmp_path / "a", tmp_path / "b"):
        prepare(str(gsm), str(human), str(directory), study)
    calibration = read_jsonl(tmp_path / "a/calibration.jsonl")
    evaluation = read_jsonl(tmp_path / "a/evaluation.jsonl")
    assert Counter(r["dataset"] for r in calibration) == {"gsm8k": 16, "humaneval": 16}
    assert Counter(r["dataset"] for r in evaluation) == {"gsm8k": 128, "humaneval": 128}
    assert not {r["prompt_id"] for r in calibration} & {r["prompt_id"] for r in evaluation}
    assert calibration == read_jsonl(tmp_path / "b/calibration.jsonl")
    assert evaluation == read_jsonl(tmp_path / "b/evaluation.jsonl")
    provenance = json.loads((tmp_path / "a/provenance.json").read_text())
    assert provenance["sources"]["gsm8k"]["sha256"]
    assert provenance["evaluation_per_dataset"] == {"gsm8k": 128, "humaneval": 128}
    for path in ("configs/study.toml", "configs/study.sglang.toml"):
        settings = load_study(path)
        validate_manifest(calibration, "tune", settings)
        validate_manifest(evaluation, "evaluation", settings)
    with pytest.raises(ValueError, match="Expected 128 gsm8k"):
        validate_manifest(evaluation[1:], "evaluation", study)


@pytest.mark.parametrize(
    "counts", [0, -1, True, 1.5, {}, {"gsm8k": 10}, {"gsm8k": 10, "humaneval": 0},
               {"gsm8k": 10, "humaneval": 2.5}, {"gsm8k": 10, "humaneval": 2, "other": 3}]
)
def test_invalid_dataset_counts_are_rejected(counts):
    with pytest.raises(ValueError):
        split_counts({"evaluation_per_dataset": counts}, "evaluation")


def test_a_study_may_declare_its_own_ungraded_datasets():
    study = {"datasets": ["chat", "longform"], "calibration_per_dataset": 2,
             "evaluation_per_dataset": {"chat": 3, "longform": 1}}
    assert split_counts(study, "calibration") == {"chat": 2, "longform": 2}
    assert split_counts(study, "evaluation") == {"chat": 3, "longform": 1}
    rows = [
        {"prompt_id": f"{d}/{i}", "dataset": d, "split": "calibration", "prompt": "Hi"}
        for d in ("chat", "longform") for i in range(2)
    ]
    validate_manifest(rows, "tune", study)
    with pytest.raises(ValueError, match="exactly these datasets"):
        validate_manifest(rows[:2], "tune", study)
    # Default studies keep requiring both scored benchmarks, by name.
    with pytest.raises(ValueError, match="gsm8k and humaneval"):
        split_counts({"calibration_per_dataset": {"chat": 2}}, "calibration")
    for bad in ([], ["chat", "chat"], "chat", [""]):
        with pytest.raises(ValueError, match="nonempty list of distinct names"):
            split_counts({"datasets": bad, "calibration_per_dataset": 1}, "calibration")
    assert format_prompt(rows[0]) == "Hi" and grade(rows[0], "anything") is None


def test_shared_counts_remain_supported_for_small_development_runs():
    study = load_study("configs/study.dev.toml")
    assert split_counts(study, "calibration") == {"gsm8k": 4, "humaneval": 4}
    assert split_counts(study, "evaluation") == {"gsm8k": 8, "humaneval": 8}


def test_manifest_preparation_rejects_insufficient_examples(tmp_path):
    gsm, human = tmp_path / "gsm.jsonl", tmp_path / "human.jsonl"
    write_jsonl(gsm, [{"question": "One?", "answer": "#### 1"}])
    write_jsonl(human, [])
    with pytest.raises(ValueError, match="gsm8k needs at least 144 prompts"):
        prepare(str(gsm), str(human), str(tmp_path / "manifests"), load_study())


@pytest.mark.parametrize("path", ["configs/study.toml", "configs/study.sglang.toml"])
def test_generation_budget_includes_prompt_and_honors_smaller_output_caps(path):
    study = load_study(path)
    assert study["max_seq_len"] == 1024
    assert generation_budget(study, 1000) == 24
    assert generation_budget(study, 1000, 10) == 10
    assert generation_budget({**study, "max_new_tokens": 8}, 1000, 20) == 8
    for length in (1024, 1025):
        with pytest.raises(ValueError, match="leaves no output space"):
            generation_budget(study, length)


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
