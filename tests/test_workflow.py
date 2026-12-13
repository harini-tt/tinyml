"""Regression checks for calibration, evaluation and grading."""

from dataclasses import replace

import pytest

from benchmarks.metrics import lock_schedules, paired_comparison, summarize
from steve.config import Experiment, Schedule, Trial, build_plan, load_study
from benchmarks.datasets import export_humaneval, import_humaneval
from steve.utils import read_jsonl, write_jsonl
from steve.models import ToyRuntime, ToyVerifier, toy_runtime
from benchmarks.evaluate import _profile, first_divergence, run


def prompts(split):
    return [
        {
            "prompt_id": f"gsm/{split}",
            "dataset": "gsm8k",
            "split": split,
            "prompt": "What is one?",
            "answer": "#### 1",
        },
        {
            "prompt_id": f"human/{split}",
            "dataset": "humaneval",
            "split": split,
            "prompt": "def f():\n",
            "entry_point": "f",
            "test": "assert True",
        },
    ]


@pytest.mark.parametrize("different_counts", [False, True])
def test_pilot_lock_evaluate_and_import_grades(tmp_path, different_counts):
    study = load_study()
    study.update(
        max_new_tokens=4,
        timed_repetitions=2,
        warmup_repetitions=1,
        calibration_per_dataset=1,
        evaluation_per_dataset={"gsm8k": 2, "humaneval": 1} if different_counts else 1,
    )
    study["models"] = {"qwen3_8b": study["models"]["qwen3_8b"]}
    study["matrix"]["head_precisions"] = ["bf16"]
    study["analysis"]["bootstrap_samples"] = 20
    pilot = build_plan(study, "tune", modes=["bf16_ar", "direct"])
    assert run(pilot, prompts("calibration"), study, "toy", tmp_path / "pilot")["error"] == 0
    locks = lock_schedules(read_jsonl(tmp_path / "pilot/records.jsonl"))
    plan = build_plan(study, "evaluation", locks, modes=["bf16_ar", "direct"])
    evaluation_prompts = prompts("evaluation")
    if different_counts:
        evaluation_prompts.append(dict(evaluation_prompts[0], prompt_id="gsm/evaluation-2"))
    assert run(plan, evaluation_prompts, study, "toy", tmp_path / "evaluation")["error"] == 0
    records = read_jsonl(tmp_path / "evaluation/records.jsonl")
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, evaluation_prompts)
    all_scored = []
    for index, trial in enumerate(plan):
        selected = [r for r in records if r["experiment_id"] == trial.experiment.id]
        source = tmp_path / f"config-{index}.jsonl"
        write_jsonl(source, selected)
        export_path = tmp_path / f"export-{index}"
        export_humaneval(source, manifest, export_path)
        samples = read_jsonl(export_path / "samples.jsonl")
        assert len(samples) == 1  # Timing repetitions are not separate code samples.
        grades = tmp_path / f"fixture-grades-{index}.jsonl"
        # Fixture labels exercise the file contract; no generated code is executed.
        write_jsonl(grades, [dict(s, passed=True) for s in samples])
        scored = tmp_path / f"scored-{index}.jsonl"
        import_humaneval(source, grades, scored)
        all_scored.extend(read_jsonl(scored))
    summary = summarize(all_scored, study)
    assert len(summary) == 10
    assert all(
        r["prompts"] == (2 if different_counts and r["dataset"] == "gsm8k" else 1)
        for r in summary
    )
    assert all(r["speedup"] is None and not r["pareto_optimal"] for r in summary)
    if different_counts:
        incomplete = [r for r in all_scored if r["prompt_id"] != "gsm/evaluation-2"]
        with pytest.raises(ValueError, match="Evaluation prompt count for gsm8k"):
            summarize(incomplete, study)


def test_preparation_failure_stays_in_denominator(tmp_path, monkeypatch):
    class BrokenVerifier(ToyVerifier):
        def score(self, prefix, candidates):
            raise RuntimeError("fixture model failure")

    def factory(experiment, study):
        return ToyRuntime(target=BrokenVerifier(), metadata={"speedup_eligible": False})

    monkeypatch.setattr(
        "benchmarks.evaluate.load_models", lambda experiment, study, backend: factory(experiment, study)
    )
    study = load_study()
    study.update(timed_repetitions=3, warmup_repetitions=1)
    trial = Trial(Experiment("toy", "bf16_ar"), Schedule(), "smoke")
    counts = run([trial], prompts("smoke"), study, "toy", tmp_path / "failed")
    rows = read_jsonl(tmp_path / "failed/records.jsonl")
    assert counts == {"ok": 0, "error": 6, "unsupported": 0}
    assert all(r["correct"] is False and r["latency_s"] is None for r in rows)
    reference = [dict(r, latency_s=1.0, correct=True) for r in rows]
    comparison = paired_comparison(reference, rows, samples=10)
    assert comparison["accuracy_loss"] == 1
    assert comparison["speedup"] is None


@pytest.mark.parametrize("bad", [
    {"repetition": 0}, {"repetition": 2}, {"expected_repetitions": 3},
    {"latency_s": 0}, {"latency_s": float("inf")}, {"latency_s": float("nan")},
])
def test_invalid_timing_cannot_win_calibration_or_enter_comparison(bad):
    trial = Trial(Experiment("toy", "direct", "bf16"), Schedule(block_size=2), "tune")
    row = dict(phase="tune", split="calibration", study_sha256="a", manifest_sha256="b",
               trial=trial.to_dict(), prompt_id="p", status="ok", correct=True,
               expected_repetitions=2, repetition=0, latency_s=1)
    valid = [row, dict(row, repetition=1)]
    broken = [row, {**valid[1], **bad}]
    assert lock_schedules(valid) == {trial.experiment.key: row["trial"]["schedule"]}
    assert lock_schedules(broken) == {}
    with pytest.raises(ValueError, match="repetitions|latency"):
        paired_comparison(valid, broken, samples=1)


def test_repeated_tuning_trials_cannot_cover_each_others_missing_prompts():
    trial = Trial(Experiment("toy", "direct", "bf16"), Schedule(block_size=2), "tune")
    rows = [dict(phase="tune", split="calibration", study_sha256="a", manifest_sha256="b",
                 trial=replace(trial, index=index).to_dict(), prompt_id=pid, status="ok",
                 expected_repetitions=1, repetition=0, latency_s=1)
            for index in range(2) for pid in ("p", "q")]
    assert lock_schedules(rows) == {trial.experiment.key: rows[0]["trial"]["schedule"]}
    assert lock_schedules(rows[1:]) == {}


def test_exact_mode_mismatch_is_a_diagnostic_not_an_error(tmp_path, monkeypatch):
    # On real hardware a block verify pass and a separately launched BF16 decode can break
    # near-ties differently; delta = 0 rows keep status ok and stay lockable.
    study = load_study()
    study.update(
        max_new_tokens=4, timed_repetitions=2, warmup_repetitions=0, calibration_per_dataset=1
    )
    experiment = Experiment("toy", "direct", "bf16")
    runtime = toy_runtime(experiment, study)
    original_generate = runtime.generate

    def generate(condition, prefix, schedule, budget):
        result = original_generate(condition, prefix, schedule, budget)
        if condition.mode == "direct":  # Flip the third token, as a near-tie would.
            tokens = list(result.token_ids)
            tokens[2] = tokens[2] + 1
            result = replace(result, token_ids=tuple(tokens))
        return result

    runtime.generate = generate
    monkeypatch.setattr("benchmarks.evaluate.load_models", lambda *args: runtime)
    trial = Trial(experiment, Schedule(block_size=2), "tune")
    calibration = prompts("calibration")
    counts = run([trial], calibration, study, "toy", tmp_path / "mismatch")
    rows = read_jsonl(tmp_path / "mismatch/records.jsonl")
    assert counts["error"] == 0 and all(r["status"] == "ok" for r in rows)
    assert all(r["exact_match"] is False and r["divergence_index"] == 2 for r in rows)
    assert lock_schedules(rows) == {experiment.key: {"block_size": 2, "buffer_cap": 32,
                                                     "round_budget": None}}


def test_bf16_reference_can_be_skipped_when_a_second_target_does_not_fit(tmp_path, monkeypatch):
    study = load_study()
    study.update(
        max_new_tokens=4, timed_repetitions=1, warmup_repetitions=0,
        calibration_per_dataset=1, bf16_reference=False,
    )
    experiment = Experiment("toy", "direct", "bf16")
    runtime = toy_runtime(experiment, study)
    original_generate = runtime.generate
    modes = []

    def generate(condition, prefix, schedule, budget):
        modes.append(condition.mode)
        return original_generate(condition, prefix, schedule, budget)

    runtime.generate = generate
    monkeypatch.setattr("benchmarks.evaluate.load_models", lambda *args: runtime)
    trial = Trial(experiment, Schedule(block_size=2), "tune")
    counts = run([trial], prompts("calibration"), study, "toy", tmp_path / "noref")
    rows = read_jsonl(tmp_path / "noref/records.jsonl")
    assert counts["error"] == 0 and "bf16_ar" not in modes
    assert all(r["exact_match"] is None and "divergence_index" not in r for r in rows)


def test_first_divergence():
    assert first_divergence((1, 2, 3), (1, 2, 3)) is None
    assert first_divergence((1, 5, 3), (1, 2, 3)) == 1
    assert first_divergence((1, 2), (1, 2, 3)) == 2


@pytest.mark.parametrize("prompt_tokens", [6, 8])
def test_sequence_limit_applies_to_references_warmups_and_timed_runs(
    tmp_path, monkeypatch, prompt_tokens
):
    study = load_study()
    study.update(max_seq_len=8, max_new_tokens=20, timed_repetitions=2, warmup_repetitions=1)
    experiment = Experiment("toy", "direct", "bf16")
    runtime = toy_runtime(experiment, study)
    runtime.encode = lambda *args: (1,) * prompt_tokens
    original_generate = runtime.generate
    calls = []

    def generate(condition, prefix, schedule, budget):
        calls.append((condition.mode, budget))
        return original_generate(condition, prefix, schedule, budget)

    runtime.generate = generate
    monkeypatch.setattr("benchmarks.evaluate.load_models", lambda *args: runtime)
    counts = run(
        [Trial(experiment, Schedule(), "smoke")], prompts("smoke"),
        study, "toy", tmp_path / "limited",
    )
    rows = read_jsonl(tmp_path / "limited/records.jsonl")
    assert len(rows) == 4
    assert all(row["prompt_tokens"] == prompt_tokens and row["max_seq_len"] == 8 for row in rows)
    if prompt_tokens == 6:
        assert counts["error"] == 0
        assert calls == [("bf16_ar", 2), ("direct", 2), ("direct", 2), ("direct", 2)] * 2
        assert all(row["generation_budget"] == 2 and row["exact_match"] for row in rows)
        assert all(len(row["token_ids"]) == 2 and row["cap_hit"] for row in rows)
    else:
        assert calls == []
        assert counts["error"] == 4
        assert all(row["correct"] is False and "no output space" in row["error"] for row in rows)


def test_profile_restores_state_after_untimed_token_preparation():
    class StatefulVerifier(ToyVerifier):
        def score(self, prefix, candidates):
            assert prefix == self.restored_prefix
            self.restored_prefix = prefix + candidates
            return super().score(prefix, candidates)

    runtime = ToyRuntime(target=StatefulVerifier())
    trial = Trial(Experiment("toy", "bf16_ar"), Schedule(), "profile", verification_width=8)
    assert _profile(runtime, trial, (1, 2))["verification_width"] == 8


def test_runtime_generation_errors_are_recorded(tmp_path, monkeypatch):
    study = load_study()
    study.update(timed_repetitions=1, warmup_repetitions=0, max_new_tokens=3)
    experiment = Experiment("toy", "direct", "bf16")
    runtime = toy_runtime(experiment, study)
    runtime.head.propose = lambda *args: ()  # Invalid draft fails during the timed run.
    monkeypatch.setattr("benchmarks.evaluate.load_models", lambda *args: runtime)
    counts = run(
        [Trial(experiment, Schedule(), "smoke")],
        prompts("smoke"),
        study,
        "toy",
        tmp_path / "errors",
    )
    assert counts["error"] == 2
    rows = read_jsonl(tmp_path / "errors/records.jsonl")
    assert all(r["latency_s"] > 0 and r["correct"] is False for r in rows)
