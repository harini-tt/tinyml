"""Regression checks for the Engaging correctness gate and matched timing analysis."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from config import Experiment, Schedule, Trial, load_study
from data import read_jsonl, write_jsonl
from models import toy_runtime
from run import run
from sglang_engine import launch
from tools import analyze, engaging_bench as bench
from tools.engaging_stats import comparison


def example(pid="p", token=1):
    return dict(prompt_id=pid, dataset="gsm8k", status="ok", token_ids=[0, token],
                backend={"synthetic": False}, generation_budget=2, completion_tokens=2,
                latency_s=0.5, request_ids=[pid], cap_hit=True, correct=True, prompt_tokens=10)


def trace(rid="p"):
    return dict(request=rid, start=10, drafted=1, accepted=0, committed=1, delta=0.,
                gaps=[0.], argmax_matches=[False], stop_mismatches=[False],
                emitted=[1], round_tokens=[1])


def test_trace_gate_catches_ties_caps_and_request_join(tmp_path, monkeypatch):
    rows, cycle = [example()], trace()
    assert bench.check_trace(rows, [trace("warmup"), cycle], 48)["rejections"] == 1
    for field, value, message in [("start", 9, "length discontinuity"), ("emitted", [4], "visible"),
                                  ("accepted", 1, "token-level")]:
        with pytest.raises(ValueError, match=message):
            bench.check_trace(rows, [dict(cycle, **{field: value})], 48)
    monkeypatch.setattr(analyze, "RESULTS", tmp_path)
    write_jsonl(tmp_path / "traces/case.jsonl", [trace("cold"), trace("warmup"), cycle])
    write_jsonl(tmp_path / "case/records.jsonl", rows)
    assert analyze.requests("case") == [("gsm8k", [cycle])]
    (tmp_path / "case/records.jsonl").unlink()
    write_jsonl(tmp_path / "case/records.jsonl", [dict(example(), request_ids=[])])
    with pytest.raises(ValueError, match="request ID"):
        analyze.requests("case")
    legacy = dict(example())
    legacy.pop("request_ids")
    (tmp_path / "case/records.jsonl").unlink()
    write_jsonl(tmp_path / "case/records.jsonl", [legacy, dict(legacy, prompt_id="other")])
    with pytest.raises(ValueError, match="Ambiguous legacy"):
        analyze.requests("case")


def test_short_smoke_requests_and_one_shared_warmup(tmp_path, monkeypatch):
    study = load_study()
    study.update(per_prompt_budget=True, max_new_tokens=10, warmup_prompt="one warmup",
                 warmup_max_new_tokens=3, timed_repetitions=1, warmup_repetitions=1)
    e = Experiment("qwen3_8b", "bf16_ar")
    runtime = toy_runtime(e, study)
    runtime.encode = lambda text, thinking: (1,)
    original = runtime.generate
    budgets = []
    def generate(*args):
        budgets.append(args[-1])
        return original(*args)
    runtime.generate = generate
    monkeypatch.setattr("run.load_models", lambda *args: runtime)
    rows = [dict(prompt_id=f"p{i}", prompt=f"prompt {i}", answer="#### 1", split="calibration", dataset="gsm8k",
                 max_new_tokens=i) for i in (1, 2)]
    assert run([Trial(e, Schedule(), "smoke")], rows, study, "toy", tmp_path / "smoke")["ok"] == 2
    assert budgets == [3, 1, 2]


def test_paired_time_and_length_can_move_in_opposite_directions():
    before = [example(str(i)) for i in range(4)]
    after = [dict(row, latency_s=1., completion_tokens=8, token_ids=[1] * 8) for row in before]
    result = comparison(before, after)["all"]
    assert result["completion_time_speedup"]["estimate"] == .5
    assert result["token_rate_speedup"]["estimate"] == 2
    assert result["output_length_ratio"]["estimate"] == 4
    assert result["quality_lower_95"] < -.01 and not result["clears_one_point_budget"]
    with pytest.raises(ValueError, match="complete"):
        comparison(before, after[:-1])


def test_config_uses_same_rule_and_traces_only_diagnostic_smoke(tmp_path):
    get = lambda name, stage: bench.configuration(name, stage, tmp_path / "ckpt", "test-gpu", tmp_path)[0]
    exact = get("hier-exact", "smoke")["sglang"]["extra_env"]
    fast = get("hier-exact", "smoke-fast")["sglang"]["extra_env"]
    assert exact["TINYML_HIER_BUFFER"] == "48" and "TINYML_HIER_TRACE" in exact
    assert fast == {k: v for k, v in exact.items() if k not in {"TINYML_HIER_TRACE","TINYML_HIER_MARGIN"}}
    for name, mode in [("dflash-relaxed", "relaxed"), ("hier-relaxed", "hier")]:
        study = get(name, "confirmation")
        env = study["sglang"]["extra_env"]
        assert env["TINYML_HIER_DELTA"] == "1.0" and env["TINYML_HIER_MODE"] == mode
        assert "TINYML_HIER_TRACE" not in env and study["timed_repetitions"] == 1


def test_oracle_refuses_large_same_history_disagreements():
    rows = [dict(example(), token_ids=[0, 1])]
    score = SimpleNamespace(top=[(3, -0.1), (1, -1.1)], candidate_logprob=-1.1)
    engine = SimpleNamespace(score=lambda *args: SimpleNamespace(rows=[score, score, None]))
    oracle = SimpleNamespace(engine=lambda *args: engine, eos_token_ids={9}, encode=lambda *args: (1, 2))
    prompts = {"p": dict(dataset="gsm8k", prompt="x")}
    with pytest.raises(ValueError, match="tolerance"):
        bench.oracle_check({"hier-exact": rows}, oracle, prompts)
    summary = bench.oracle_check({"hier-relaxed": rows}, oracle, prompts)
    assert summary["hier-relaxed"]["scored_tokens"] == 2


def test_completion_gate_and_slurm_gpu_assignment(tmp_path, monkeypatch):
    row = example()
    bench.check_records([row], ["p"])
    for changes in [dict(request_ids=[]), dict(generation_budget=1), dict(latency_s=float("nan"))]:
        with pytest.raises(ValueError):
            bench.check_records([dict(row, **changes)], ["p"])
    spec = launch.ServerSpec("target", "test", options={"gpu": "0"})
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert launch.environment(spec)["CUDA_VISIBLE_DEVICES"] == "3"


def test_evaluation_cannot_start_without_matching_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "MAN", tmp_path)
    panel_file = tmp_path / "evaluation.jsonl"
    panel_file.write_text('{"prompt_id": "x"}')
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    (tmp_path / "tools/engaging").mkdir(parents=True)
    (tmp_path / "tools/engaging/panel-lock.json").write_text(json.dumps({"panels":{"evaluation":bench.digest(panel_file)}}))
    monkeypatch.setattr(bench, "identity", lambda _: {"job":"new"})
    for marker in (None, {"identity":{"job":"old"}}):
        if marker:
            (tmp_path / "gpu-smoke-passed.json").write_text(json.dumps(marker))
        with pytest.raises(RuntimeError, match="must pass smoke"):
            bench.execute("evaluation", tmp_path, tmp_path, 0)
    assert not (tmp_path / "evaluation-0").exists()


def test_branch_probe_preserves_prefix_and_counts_both_lanes(tmp_path, monkeypatch):
    from tools import engaging_branches as branches
    rows = [dict(example(), token_ids=[0, 1, 3], completion_tokens=3)]
    write_jsonl(tmp_path / "smoke/hier-exact/records.jsonl", rows)
    first = dict(trace(), emitted=[1], second=True, rejected_token=4)
    second = dict(trace(), start=11, emitted=[3], second=True, rejected_token=5)
    write_jsonl(tmp_path / "smoke/hier-exact-trace.jsonl", [first, second])
    monkeypatch.setattr(branches, "panel", lambda _: [dict(prompt_id="p", dataset="gsm8k", prompt="x")])
    tok = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [9, 8])
    assert branches.branch_points(tmp_path, tok) == [
        dict(prompt_id="p", prefix=[9, 8, 0], seeds=[4, 1]),
        dict(prompt_id="p", prefix=[9, 8, 0, 1], seeds=[5, 3]),
    ]
    events = []
    def generate(input_ids, sampling_params):
        events.append(input_ids)
        return [dict(output_ids=[1]*sampling_params["max_new_tokens"], meta_info={}) for _ in input_ids]
    engine = SimpleNamespace(flush_cache=lambda: events.append("flush"), generate=generate)
    _, ids, _ = branches.measure(engine, [9,8,0], [[4],[1]], 2)
    assert events == ["flush", [9,8,0], [[9,8,0,4], [9,8,0,1]]]
    assert ids == [[1,1], [1,1]]


def test_grader_distinguishes_wrong_answer_from_container_failure(monkeypatch):
    from tools import engaging_grade as grade
    call = lambda: grade.evaluate(["apptainer"], "", "/", {})
    for status, expected in [(20,True), (21,False)]:
        monkeypatch.setattr(grade.subprocess,"run",lambda *a, **kw:SimpleNamespace(returncode=status))
        assert call() is expected
    monkeypatch.setattr(grade.subprocess,"run",lambda *a, **kw:SimpleNamespace(returncode=255))
    with pytest.raises(RuntimeError,match="outside the test harness"):
        call()


def test_trace_diagnostic_counts_flags_after_rejected_tokens_and_skips_terminal_transition():
    from tools.engaging_trace import analyze
    cycles = [{"request":"r", "drafted":2, "accepted":accepted, "margins":[.1,.15], "second":True}
              for accepted in (2,0,0,2,2,0)]
    result = analyze([{"request_ids":["r"], "completion_tokens":11}], cycles, resamples=15)
    flags = result["trigger_bins"][0]
    assert flags["flagged_all_positions"] == 12
    assert flags["flagged_on_verified_path"] == 9
    assert flags["flagged_runner_up_corrections"] == 3
    assert result["transitions"]["counts"] == [1,2,1,2]
