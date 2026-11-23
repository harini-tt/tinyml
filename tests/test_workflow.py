"""Regression checks for the experiment scaffold."""

from analysis import lock_schedules, paired_comparison, summarize
from config import Experiment, Schedule, Trial, build_plan, load_study
from data import export_humaneval, import_humaneval, read_jsonl, write_jsonl
from models import ToyRuntime, ToyVerifier, toy_runtime
from run import _profile, run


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


def test_pilot_lock_evaluate_and_import_grades(tmp_path):
    study = load_study()
    study.update(
        max_new_tokens=4,
        timed_repetitions=2,
        warmup_repetitions=1,
        calibration_per_dataset=1,
        evaluation_per_dataset=1,
    )
    study["models"] = {"qwen3_8b": study["models"]["qwen3_8b"]}
    study["matrix"]["head_precisions"] = ["bf16"]
    study["analysis"]["bootstrap_samples"] = 20
    pilot = build_plan(study, "tune", modes=["bf16_ar", "direct"])
    assert run(pilot, prompts("calibration"), study, "toy", tmp_path / "pilot")["error"] == 0
    locks = lock_schedules(read_jsonl(tmp_path / "pilot/records.jsonl"))
    plan = build_plan(study, "evaluation", locks, modes=["bf16_ar", "direct"])
    assert run(plan, prompts("evaluation"), study, "toy", tmp_path / "evaluation")["error"] == 0
    records = read_jsonl(tmp_path / "evaluation/records.jsonl")
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, prompts("evaluation"))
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
    assert all(r["speedup"] is None and not r["pareto_optimal"] for r in summary)


def test_preparation_failure_stays_in_denominator(tmp_path, monkeypatch):
    class BrokenVerifier(ToyVerifier):
        def score(self, prefix, candidates):
            raise RuntimeError("fixture model failure")

    def factory(experiment, study):
        return ToyRuntime(target=BrokenVerifier(), metadata={"speedup_eligible": False})

    monkeypatch.setattr(
        "run.load_models", lambda experiment, study, backend: factory(experiment, study)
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
    monkeypatch.setattr("run.load_models", lambda *args: runtime)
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
