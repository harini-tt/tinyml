"""CPU unit tests for Experiment #2 data, untouched manifest builder, and exp2_runner."""

from dataclasses import asdict
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from steve.config import load_study
from benchmarks import datasets as data
from sglang_engine import exp2_runner, prepare
from tools import build_untouched


def test_data_supports_svamp_and_bigcodebench(tmp_path):
    svamp_row = {
        "prompt_id": "svamp/chal-1",
        "dataset": "svamp",
        "split": "evaluation",
        "prompt": "Alice has 7 apples and buys 5 more. How many apples does she have?",
        "answer": "#### 12",
    }
    formatted = data.format_prompt(svamp_row)
    assert "#### " in formatted
    assert data.grade(svamp_row, "7 + 5 = 12\n#### 12") is True
    assert data.grade(svamp_row, "#### 12.0") is True
    assert data.grade(svamp_row, "#### 13") is False
    assert data.grade(svamp_row, "The answer is 12") is False

    bcb_row = {
        "prompt_id": "BigCodeBench/0",
        "dataset": "bigcodebench",
        "split": "evaluation",
        "prompt": "def task_func(x):\n    '''Double x.'''\n",
        "entry_point": "task_func",
        "test": "def check(candidate):\n    assert candidate(2) == 4\n",
    }
    assert "Return only the missing continuation" in data.format_prompt(bcb_row)
    assert data.grade(bcb_row, "    return x * 2\n") is None

    manifest = tmp_path / "manifest.jsonl"
    records = tmp_path / "records.jsonl"
    data.write_jsonl(manifest, [svamp_row, bcb_row])
    data.write_jsonl(
        records,
        [
            {
                "experiment_id": "exp/a",
                "prompt_id": "svamp/chal-1",
                "dataset": "svamp",
                "completion": "#### 12",
                "status": "ok",
                "correct": True,
            },
            {
                "experiment_id": "exp/a",
                "prompt_id": "BigCodeBench/0",
                "dataset": "bigcodebench",
                "completion": "    return x * 2\n",
                "status": "ok",
                "correct": None,
            },
        ],
    )
    export_dir = tmp_path / "export"
    data.export_humaneval(str(records), str(manifest), str(export_dir))
    samples = data.read_jsonl(export_dir / "samples.jsonl")
    problems = data.read_jsonl(export_dir / "problems.jsonl")
    assert [s["task_id"] for s in samples] == ["BigCodeBench/0"]
    assert [p["task_id"] for p in problems] == ["BigCodeBench/0"]

    grades = tmp_path / "grades.jsonl"
    data.write_jsonl(
        grades,
        [{**samples[0], "passed": True, "detail": ""}],
    )
    graded_records = tmp_path / "graded.jsonl"
    data.import_humaneval(str(records), str(grades), str(graded_records))
    loaded = data.read_jsonl(graded_records)
    assert [r["correct"] for r in loaded] == [True, True]


def test_study_exp2_loads_and_plans_drafters(tmp_path):
    study_path = Path(__file__).resolve().parents[1] / "experiments/studies/study.exp2.l40s.toml"
    study = load_study(study_path)
    spec = study["models"]["qwen3_8b"]
    assert spec["revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
    assert spec["head_revision"] == "9b41424b7109f9c5413454f481b09a82b85333f4"
    assert study["matrix"]["head_precisions"] == ["bf16", "int8", "int4"]
    assert study["sglang"]["nvfp4_activations"] == "bf16"
    assert study["sglang"]["mem_fraction_static"] == 0.9
    assert study["sglang"]["max_total_tokens"] == 8192

    for prec, scheme in (("int8", "W8A16"), ("int4", "W4A16")):
        plan = prepare.drafter_plan(spec, "qwen3_8b", prec, tmp_path)
        assert plan.scheme == scheme
        assert plan.revision == "9b41424b7109f9c5413454f481b09a82b85333f4"
        assert plan.output == str(tmp_path / f"qwen3_8b-drafter-{prec}")


def test_build_untouched_filters_wraps_and_checks_overlap(tmp_path):
    assert build_untouched.format_svamp_answer(12.0) == "#### 12"
    assert build_untouched.format_svamp_answer(3.50) == "#### 3.5"
    svamp = build_untouched.build_svamp_row({
        "ID": "chal-9",
        "Body": "Tom has 4 books.",
        "Question": "If he gets 3 more, how many does he have?",
        "Answer": 7.0,
    })
    assert svamp["prompt_id"] == "svamp/chal-9" and svamp["answer"] == "#### 7"

    good_bcb = {
        "task_id": "BigCodeBench/10",
        "complete_prompt": "import math\n\ndef task_func(n):\n    '''Return n factorial.'''\n",
        "canonical_solution": "    return math.factorial(n)\n",
        "entry_point": "task_func",
        "libs": "['math']",
        "test": (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_basic(self):\n"
            "        self.assertEqual(task_func(4), 24)\n"
        ),
    }
    assert build_untouched.is_stdlib_bigcodebench(good_bcb) is True
    assert build_untouched.is_stdlib_bigcodebench({**good_bcb, "libs": "['numpy']"}) is False
    assert build_untouched.is_stdlib_bigcodebench({**good_bcb, "libs": "['socket']"}) is False
    assert build_untouched.is_stdlib_bigcodebench(
        {**good_bcb, "test": good_bcb["test"] + "\nif __name__ == '__main__': unittest.main()\n"}
    ) is False

    # Verify wrapped unittest executes cleanly under modal_b200.humaneval_program.
    from scripts.modal_b200 import humaneval_program

    row, sol = build_untouched.build_bigcodebench_row(good_bcb)
    pass_prog = tmp_path / "pass.py"
    pass_prog.write_text(humaneval_program(row, sol))
    assert subprocess.run([sys.executable, "-I", str(pass_prog)], check=False).returncode == 0

    fail_prog = tmp_path / "fail.py"
    fail_prog.write_text(humaneval_program(row, "    return 0\n"))
    assert subprocess.run([sys.executable, "-I", str(fail_prog)], check=False).returncode != 0

    # Spec-Bench unseen rank selection: 32 chat (ranks 5..8 per 8 categories) + 32 translation (40..71).
    fake_sb = []
    qid = 1
    for cat in build_untouched.MT_CATEGORIES:
        for rank in range(10):
            fake_sb.append({"question_id": qid, "category": cat, "turns": [f"{cat} q {rank}"]})
            qid += 1
    for rank in range(80):
        fake_sb.append({"question_id": qid, "category": "translation", "turns": [f"tr q {rank}"]})
        qid += 1
    chat, trans = build_untouched.select_spec_bench(fake_sb)
    assert len(chat) == 32 and len(trans) == 32
    assert all(r["prompt"].endswith((" 5", " 6", " 7", " 8")) for r in chat)
    assert trans[0]["prompt"] == "tr q 40" and trans[-1]["prompt"] == "tr q 71"

    # Zero-overlap verifier catches ID, normalized text, and warmup collisions.
    chosen = [svamp, {"prompt_id": "chat/1", "prompt": "Hello world?"}]
    report = build_untouched.verify_zero_overlap(
        chosen,
        {"prior": [{"prompt_id": "gsm8k/1", "prompt": "Unrelated question"}]},
    )
    assert report == {"prior": {"rows": 1, "id_overlap": 0, "text_overlap": 0}}
    with pytest.raises(ValueError, match="ID overlap"):
        build_untouched.verify_zero_overlap(chosen, {"prior": [{"prompt_id": "svamp/chal-9", "prompt": "x"}]})
    with pytest.raises(ValueError, match="Text overlap"):
        build_untouched.verify_zero_overlap(chosen, {"prior": [{"prompt_id": "other/1", "prompt": "HELLO, WORLD!"}]})
    with pytest.raises(ValueError, match="Warmup"):
        build_untouched.verify_zero_overlap(chosen, {}, warmup_prompt="hello world")


def test_exp2_runner_arm_configs_argv_env_and_log_proofs():
    study_path = Path(__file__).resolve().parents[1] / "experiments/studies/study.exp2.l40s.toml"
    base_study = load_study(study_path)

    t1 = exp2_runner.table1_arms()
    assert list(t1) == [
        "bf16", "direct_stock_d0", "direct_d0", "direct_ties", "direct_d05", "direct_d1",
        "quantspec_g8", "replica_dflash", "hier_d0", "hier_ties", "hier_d05", "hier_d1",
    ]

    # Check direct_stock_d0: stock unquantized DFlash + BF16 vocab, plugin OFF.
    s_ds, tr_ds = exp2_runner.build_arm_study(base_study, t1["direct_stock_d0"])
    argv_ds, env_ds, role_ds = exp2_runner.build_server_argv_and_env(
        s_ds, tr_ds, 1, check_checkpoints=False
    )
    assert role_ds == "target_drafted"
    assert argv_ds[argv_ds.index("--speculative-draft-model-path") + 1] == "z-lab/Qwen3-8B-DFlash-b16"
    assert argv_ds[argv_ds.index("--speculative-draft-model-quantization") + 1] == "unquant"
    assert env_ds["TINYML_HIER_MODE"] == "off"

    # Check quantspec_g8: STANDALONE gamma=8 on q276-rebuilt (standard BF16 lm_head, NOT lmhead-w8).
    s_qs, tr_qs = exp2_runner.build_arm_study(base_study, t1["quantspec_g8"])
    argv_qs, env_qs, role_qs = exp2_runner.build_server_argv_and_env(
        s_qs, tr_qs, 1, check_checkpoints=False
    )
    assert role_qs == "target"
    assert env_qs["TINYML_HIER_MODE"] == "off"
    assert argv_qs[argv_qs.index("--speculative-algorithm") + 1] == "STANDALONE"
    qs_draft = argv_qs[argv_qs.index("--speculative-draft-model-path") + 1]
    assert qs_draft == "checkpoints/sglang/qwen3_8b-replica-nvfp4-a16-q276-rebuilt"
    assert "lmhead-w8" not in qs_draft
    assert argv_qs[argv_qs.index("--speculative-num-steps") + 1] == "8"
    assert argv_qs[argv_qs.index("--speculative-eagle-topk") + 1] == "1"
    assert argv_qs[argv_qs.index("--speculative-num-draft-tokens") + 1] == "9"

    # Check direct_d1 and hier_d1 at delta = 1.0.
    s_dd1, tr_dd1 = exp2_runner.build_arm_study(base_study, t1["direct_d1"])
    _, env_dd1, _ = exp2_runner.build_server_argv_and_env(s_dd1, tr_dd1, 1, check_checkpoints=False)
    assert env_dd1["TINYML_HIER_MODE"] == "draft-w8"
    assert env_dd1["TINYML_HIER_DELTA"] == "1"
    s_hd1, tr_hd1 = exp2_runner.build_arm_study(base_study, t1["hier_d1"])
    _, env_hd1, _ = exp2_runner.build_server_argv_and_env(s_hd1, tr_hd1, 1, check_checkpoints=False)
    assert env_hd1["TINYML_HIER_BUFFER"] == "64"
    assert env_hd1["TINYML_HIER_DELTA"] == "1"
    assert "TINYML_HIER_MARGIN" not in env_hd1
    assert env_hd1["TINYML_HIER_SHARED_PREFILL"] == "1"

    # Check direct_ties: draft-w8, int8 head, overlap ON, ctx 1088, delta 0.0001.
    s_dt, tr_dt = exp2_runner.build_arm_study(base_study, t1["direct_ties"])
    argv_dt, env_dt, role_dt = exp2_runner.build_server_argv_and_env(
        s_dt, tr_dt, 1, check_checkpoints=False
    )
    assert role_dt == "target_drafted"
    assert "--disable-overlap-schedule" not in argv_dt
    assert argv_dt[argv_dt.index("--context-length") + 1] == "1088"
    assert argv_dt[argv_dt.index("--speculative-draft-model-path") + 1].endswith("qwen3_8b-drafter-int8")
    assert env_dt["TINYML_HIER_MODE"] == "draft-w8"
    assert env_dt["TINYML_HIER_DELTA"] == "0.0001"
    assert "TINYML_HIER_MARGIN" not in env_dt

    # Check hier_d0: early-risk ON, shared prefill ON, K=48, overlap OFF, ctx 1280.
    s_h0, tr_h0 = exp2_runner.build_arm_study(base_study, t1["hier_d0"], smoke=True)
    argv_h0, env_h0, role_h0 = exp2_runner.build_server_argv_and_env(
        s_h0, tr_h0, 1, check_checkpoints=False
    )
    assert role_h0 == "inner"
    assert "--disable-overlap-schedule" in argv_h0
    assert argv_h0[-2:] == ["--context-length", "1280"]
    assert argv_h0[argv_h0.index("--model-path") + 1].endswith("q276-lmhead-w8")
    assert argv_h0[argv_h0.index("--speculative-draft-model-path") + 1].endswith("qwen3_8b-drafter-int4")
    assert env_h0["TINYML_HIER_MARGIN"] == "0.5"
    assert env_h0["TINYML_HIER_RISK_CAP"] == "0.5"
    assert env_h0["TINYML_HIER_RISK_MIN_TOKENS"] == "8"
    assert env_h0["TINYML_HIER_SHARED_PREFILL"] == "1"
    assert env_h0["TINYML_HIER_CHECK_PREFILL_KV"] == "1"
    assert env_h0["TINYML_HIER_BUFFER"] == "48"

    # Check hier_d05: K=64, delta=0.5, NO early-risk!
    s_h05, tr_h05 = exp2_runner.build_arm_study(base_study, t1["hier_d05"], smoke=False)
    _, env_h05, _ = exp2_runner.build_server_argv_and_env(s_h05, tr_h05, 1, check_checkpoints=False)
    assert env_h05["TINYML_HIER_BUFFER"] == "64"
    assert env_h05["TINYML_HIER_DELTA"] == "0.5"
    assert "TINYML_HIER_MARGIN" not in env_h05
    assert "TINYML_HIER_RISK_CAP" not in env_h05
    assert env_h05["TINYML_HIER_CHECK_PREFILL_KV"] == "0"

    # Check replica_dflash: overlap ON, ctx 1088, TINYML_HIER_MODE=off.
    s_rep, tr_rep = exp2_runner.build_arm_study(base_study, t1["replica_dflash"])
    argv_rep, env_rep, _ = exp2_runner.build_server_argv_and_env(s_rep, tr_rep, 1, check_checkpoints=False)
    assert "--disable-overlap-schedule" not in argv_rep
    assert argv_rep[argv_rep.index("--context-length") + 1] == "1088"
    assert env_rep["TINYML_HIER_MODE"] == "off"

    # Check batch arms across B=1,2,4 and B=1,2,4,8 + lossy deltas.
    b_arms = exp2_runner.batch_arms((1, 2, 4))
    assert len(b_arms) == 13 and "hier_full_d0_b1" in b_arms
    s_b4, tr_b4 = exp2_runner.build_arm_study(base_study, b_arms["r3_hier_w8_int4_d0_b4"])
    argv_b4, env_b4, _ = exp2_runner.build_server_argv_and_env(s_b4, tr_b4, 4, check_checkpoints=False)
    assert argv_b4[argv_b4.index("--max-running-requests") + 1] == "4"
    assert argv_b4[argv_b4.index("--max-total-tokens") + 1] == "12288"
    assert env_b4["TINYML_BATCHED_HIER_ROUNDS"] == "3"
    assert env_b4["TINYML_HIER_SHARED_PREFILL"] == "0"
    assert "TINYML_HIER_MARGIN" not in env_b4

    b8_arms = exp2_runner.batch_arms((1, 2, 4, 8), (0.0, 0.5, 1.0))
    assert "r3_hier_w8_int4_d0_b8" in b8_arms
    assert "r4_hier_w8_int4_d05_b8" in b8_arms
    assert "r4_hier_w8_int4_d1_b8" in b8_arms
    assert "hier_full_d05_b1" in b8_arms and "hier_full_d1_b1" in b8_arms
    s_b8, tr_b8 = exp2_runner.build_arm_study(base_study, b8_arms["r4_hier_w8_int4_d1_b8"])
    argv_b8, env_b8, _ = exp2_runner.build_server_argv_and_env(s_b8, tr_b8, 8, check_checkpoints=False)
    assert argv_b8[argv_b8.index("--max-running-requests") + 1] == "8"
    assert argv_b8[argv_b8.index("--max-total-tokens") + 1] == "16384"
    assert env_b8["TINYML_BATCHED_HIER_ROUNDS"] == "4"
    assert env_b8["TINYML_HIER_BUFFER"] == "64"
    assert env_b8["TINYML_HIER_DELTA"] == "1"

    guard_selected = [a.name for a in exp2_runner.select_guard_arms(b8_arms)]
    assert guard_selected == [
        "bf16_b8",
        "direct_w8_int8_d0_b8",
        "r3_hier_w8_int4_d0_b8",
        "replica_dflash_w8_int4_b8",
        "hier_full_d0_b1",
        "direct_w8_int8_d05_b8",
        "r4_hier_w8_int4_d05_b8",
        "hier_full_d05_b1",
        "direct_w8_int8_d1_b8",
        "r4_hier_w8_int4_d1_b8",
        "hier_full_d1_b1",
    ]

    # Clean child env strips leaked variables.
    cleaned = exp2_runner.clean_child_env(
        {"PATH": "/bin", "TINYML_HIER_MARGIN": "0.5", "TINYML_BATCHED_HIER_ROUNDS": "3"},
        {"TINYML_HIER_MODE": "off"},
    )
    assert cleaned == {"PATH": "/bin", "TINYML_HIER_MODE": "off"}

    # Log proof assertions.
    exp2_runner.verify_arm_log(
        t1["direct_ties"],
        "tinyml_sglang: DraftProjectionWorker constructed over DFlashWorkerV2 (mode=relaxed)\n"
        "tinyml draft W8 ready; BF16 target unchanged\n"
        "tinyml draft W8 graph sampler installed\n",
    )
    exp2_runner.verify_arm_log(
        t1["hier_d0"],
        "tinyml_sglang: HierDFlashWorker constructed over DFlashWorkerV2 (mode=hier)\n"
        "tinyml shared BF16 prefill active: 36 KV layers, 5 hidden layers, verified copies=True\n",
        smoke=True,
    )
    with pytest.raises(ValueError, match="shared prefill"):
        exp2_runner.verify_arm_log(
            t1["hier_d0"],
            "tinyml_sglang: HierDFlashWorker constructed over DFlashWorkerV2 (mode=hier)\n"
            "tinyml shared BF16 prefill active: 36 KV layers, 5 hidden layers, verified copies=False\n",
            smoke=True,
        )


@pytest.mark.parametrize("names", ["", " , ", "bf16,bf16", "bf16,"])
def test_invalid_arm_subset_cannot_launch_full_suite(names, tmp_path):
    with pytest.raises(SystemExit) as error:
        exp2_runner.main(["table1", "--output", str(tmp_path / "out"), "--arms", names])
    assert error.value.code == 2
    assert not (tmp_path / "out").exists()


def test_cached_arm_checks_every_record_and_group_before_reuse(tmp_path, monkeypatch):
    arm = exp2_runner.batch_arms((2,))["bf16_b2"]
    base = load_study("study.exp2.l40s.toml")
    study, _ = exp2_runner.build_arm_study(base, arm)
    digest = hashlib.sha256(json.dumps(study, sort_keys=True).encode()).hexdigest()
    prompts = [dict(prompt_id=p, dataset="gsm8k") for p in ("a", "b")]
    rows = [dict(p, manifest_sha256="m", study_sha256=digest, arm=arm.name, batch_size=2,
                 latency_s=1, completion_tokens=3, status="ok",
                 backend={"backend": "sglang", "synthetic": False}) for p in prompts]
    group = dict(prompt_ids=["a", "b"], elapsed_s=1, dataset="gsm8k")
    (tmp_path / "run.log").touch()
    (tmp_path / "meta.json").write_text(json.dumps({"arm": asdict(arm)}))
    monkeypatch.setattr(exp2_runner, "_invoke_logged", lambda *a: pytest.fail("unexpected worker"))

    def reuse(last, timing=group):
        (tmp_path / "groups.json").write_text(json.dumps([timing]))
        (tmp_path / "records.jsonl").write_text("\n".join(map(json.dumps, [rows[0], last])))
        return exp2_runner._run_arm_subprocess(arm, base, prompts, tmp_path, manifest_sha="m")

    assert reuse(rows[1]) == (rows, [group])
    for change in (dict(study_sha256="other"), dict(manifest_sha256="other"),
                   dict(arm="other"), dict(prompt_id="a"), dict(latency_s=float("inf"))):
        with pytest.raises(ValueError):
            reuse({**rows[1], **change})
    with pytest.raises(ValueError, match="batch groups"):
        reuse(rows[1], dict(group, elapsed_s=2))


def test_batch_guards_precede_timing_and_trace_replay(tmp_path, monkeypatch):
    manifest = tmp_path / "panel.jsonl"
    data.write_jsonl(manifest, [dict(dataset=ds, prompt_id=f"{ds}/{i}")
                                for ds in exp2_runner.STANDARD_BATCH_COUNTS for i in range(64)])
    calls, concurrency = [], []

    def worker(arm, study, prompts, dest, *, manifest_sha, smoke=False, trace_path=None):
        calls.append(("guard" if smoke else "trace" if trace_path else "timed", arm.name))
        if trace_path:
            assert trace_path.name == "cycles.jsonl"
            data.write_jsonl(trace_path, [])
        rows = [dict(p, completion_tokens=1, token_ids=[1], latency_s=1, cap_hit=False) for p in prompts]
        return rows, None

    def trace(rows, events, *, width, batched, expected_concurrency):
        concurrency.append((batched, expected_concurrency))
        return {"all": {"checks": 1}}

    monkeypatch.setattr(exp2_runner, "_run_arm_subprocess", worker)
    monkeypatch.setattr(exp2_runner, "summarize_hier_trace", trace)
    names = ["r3_hier_w8_int4_d0_b1", "r3_hier_w8_int4_d0_b8", "hier_full_d0_b1"]
    result = exp2_runner.run_batch(Path("study.exp2.l40s.toml"), manifest, tmp_path / "run",
                                  batch_sizes=(1, 8), selected_arms=names)
    assert result["guard_arms"] == names[1:]
    assert calls == ([("guard", n) for n in names[1:]] + [("timed", n) for n in names]
                     + [("trace", n) for n in names])
    assert concurrency == [(True, 8), (False, None), (True, 1), (True, 8), (False, None)]
    assert all(result["trace_vs_timed"][n]["exact_match"] == 256 for n in names)


def test_exp2_runner_homogeneous_batches_and_acceptance_math():
    manifest = []
    for ds, count in (("svamp", 128), ("bigcodebench", 128), ("chat", 32), ("translation", 32)):
        for i in range(count):
            manifest.append({"prompt_id": f"{ds}/{i}", "dataset": ds, "split": "evaluation", "prompt": f"p {i}"})

    panel = exp2_runner.select_batch_panel(manifest)
    assert len(panel) == 192
    for b in (1, 2, 4):
        groups = exp2_runner.group_homogeneous_batches(panel, b)
        assert len(groups) == 192 // b
        assert all(len(g) == b and len({r["dataset"] for r in g}) == 1 for g in groups)

    # Direct/replica acceptance math.
    rows = [
        {
            "dataset": "svamp",
            "completion_tokens": 11,
            "latency_s": 0.5,
            "ttft_s": 0.05,
            "spec_verify_ct": 2,
            "spec_num_proposed_drafts": 30,
            "spec_num_correct_drafts": 8,
            "cap_hit": False,
            "correct": True,
        },
        {
            "dataset": "svamp",
            "completion_tokens": 21,
            "latency_s": 1.0,
            "ttft_s": 0.15,
            "spec_verify_ct": 4,
            "spec_num_proposed_drafts": 60,
            "spec_num_correct_drafts": 16,
            "cap_hit": False,
            "correct": False,
        },
    ]
    summary = exp2_runner.summarize_speculative_records(rows)
    assert summary["all"]["tau"] == pytest.approx(1.0 + 24 / 6)  # 5.0
    assert summary["all"]["tau_from_decode_tokens"] == pytest.approx(30 / 6)  # 5.0
    assert summary["all"]["accuracy"] == pytest.approx(0.5)

    # Single-request hierarchy trace math.
    h_records = [
        {"prompt_id": "svamp/0", "dataset": "svamp", "prompt_tokens": 10, "completion_tokens": 6,
         "token_ids": [100, 1, 2, 3, 4, 5], "request_ids": ["r1"]},
    ]
    h_trace = [
        {
            "request": "r1", "start": 10, "rounds": 2, "round_tokens": [3, 3],
            "drafted": 6, "accepted": 3, "committed": 4, "second": False, "delta": 0.0,
            "gaps": [0.0, 0.0, 0.0, 0.8, 0.0, 0.0], "margins": [],
            "emitted": [1, 2, 3, 4],
            "argmax_matches": [True, True, True, False, True, True],
            "stop_mismatches": [False] * 6,
        },
        {
            "request": "r1", "start": 14, "rounds": 1, "round_tokens": [1],
            "drafted": 1, "accepted": 1, "committed": 1, "second": False, "delta": 0.0,
            "gaps": [0.0], "margins": [],
            "emitted": [5],
            "argmax_matches": [True],
            "stop_mismatches": [False],
        },
    ]
    ht = exp2_runner.summarize_hier_trace(h_records, h_trace, width=48, batched=False)
    assert ht["all"]["tau_inner"] == pytest.approx(7 / 3)
    assert ht["all"]["tau_outer"] == pytest.approx(5 / 2)
    assert ht["all"]["keep_rate_pct"] == pytest.approx(100 * 4 / 7)
    assert ht["all"]["discarded_per_cycle"] == pytest.approx(2 / 2)

    # Batched hierarchy trace math including harmonic-mean active lanes!
    # Step 1: 2 lanes active (r1 emits [1, 2], r2 emits [10, 11]);
    # Step 2: 1 lane active (r1 emits [3]).
    # True mean active lanes = (2 + 1) / 2 = 1.5!
    b_records = [
        {"prompt_id": "svamp/0", "dataset": "svamp", "prompt_tokens": 10, "completion_tokens": 4,
         "token_ids": [99, 1, 2, 3], "request_ids": ["r1"]},
        {"prompt_id": "svamp/1", "dataset": "svamp", "prompt_tokens": 12, "completion_tokens": 3,
         "token_ids": [98, 10, 11], "request_ids": ["r2"]},
    ]
    b_trace = [
        {"request": "r1", "start": 10, "batch_size": 2, "rounds": 2, "remaining": 20,
         "candidates": [1, 7, 8], "best": [1, 2, 9], "accepted": 1, "emitted": [1, 2]},
        {"request": "r2", "start": 12, "batch_size": 2, "rounds": 2, "remaining": 20,
         "candidates": [10, 11], "best": [10, 11], "accepted": 2, "emitted": [10, 11]},
        {"request": "r1", "start": 12, "batch_size": 1, "rounds": 1, "remaining": 18,
         "candidates": [3], "best": [3], "accepted": 1, "emitted": [3]},
    ]
    bt = exp2_runner.summarize_hier_trace(
        b_records, b_trace, width=48, batched=True, expected_concurrency=2
    )
    assert bt["all"]["verify_steps"] == pytest.approx(2.0)
    assert bt["all"]["mean_active_lanes"] == pytest.approx(1.5)
    assert bt["all"]["tau_inner"] == pytest.approx(6 / 5)
    assert bt["all"]["tau_outer"] == pytest.approx(5 / 3)
    assert bt["all"]["keep_rate_pct"] == pytest.approx(100 * 4 / 6)

    # Trace vs timed comparison.
    cmp = exp2_runner.compare_trace_to_timed(
        [{"prompt_id": "a", "token_ids": [1, 2]}, {"prompt_id": "b", "token_ids": [3, 4]}],
        [{"prompt_id": "a", "token_ids": [1, 2]}, {"prompt_id": "b", "token_ids": [3, 9]}],
    )
    assert cmp == {"total": 2, "exact_match": 1, "mismatched_count": 1, "mismatched_prompt_ids": ["b"]}


def test_modal_b200_allows_exp2_modules_and_rejects_unknown():
    from scripts import modal_b200

    with pytest.raises(ValueError):
        modal_b200.execute("-m os.path")
    source = (Path(__file__).resolve().parents[1] / "scripts/modal_b200.py").read_text()
    assert '"sglang_engine.exp2_runner"' in source
    assert '"tools.engaging.head_variant"' in source
    assert '"benchmarks.evaluate"' in source

    class Uploads:
        def __init__(self):
            self.directories = {}

        def add_local_dir(self, path, remote, *, ignore):
            assert path.is_dir()
            assert remote == str(modal_b200.REMOTE / path.relative_to(modal_b200.LOCAL))
            self.directories[path.relative_to(modal_b200.LOCAL).as_posix()] = ignore
            return self

        def add_local_file(self, path, remote):
            assert path.is_file() and path.match("study*.toml")
            return self

    dirs = modal_b200.with_source(Uploads()).directories
    assert set(dirs) == {
        "steve", "benchmarks", "sglang_engine", "sglang_plugin", "tools",
        "configs", "experiments/studies",
    }
    for folder in ("configs", "experiments/studies"):
        assert not dirs[folder](Path("study.exp2.l40s.toml"))
        assert dirs[folder](Path("records.jsonl"))


def test_b8_homogeneous_blocking_relaxed_batched_trace_and_quantspec_divergence():
    import copy
    from sglang_engine.divergence import divergences
    from tools import build_standard

    # 1. Standard 464-prompt manifest -> 256-prompt batch panel in 32 homogeneous 8-prompt blocks.
    std_manifest = []
    for ds, count in (("gsm8k", 128), ("humaneval", 128), ("mbpp", 128), ("chat", 80)):
        for i in range(count):
            std_manifest.append({
                "prompt_id": f"{ds}/{i}",
                "dataset": ds,
                "split": "evaluation",
                "prompt": f"{ds} prompt {i}",
            })
    std_panel = exp2_runner.select_batch_panel(std_manifest, block_unit=8)
    assert len(std_panel) == 256
    for b in (1, 2, 4, 8):
        groups = exp2_runner.group_homogeneous_batches(std_panel, b)
        assert len(groups) == 256 // b
        assert all(len(g) == b and len({r["dataset"] for r in g}) == 1 for g in groups)

    std_guard = exp2_runner.select_smoke_prompts(std_manifest, "batch", block_unit=8)
    assert len(std_guard) == 16
    assert len(exp2_runner.group_homogeneous_batches(std_guard, 8)) == 2
    assert len(exp2_runner.select_smoke_prompts(std_manifest, "table1")) == 6

    # 2. Untouched 320-prompt manifest -> 192-prompt batch panel in 24 homogeneous 8-prompt blocks.
    ood_manifest = []
    for ds, count in (("svamp", 128), ("bigcodebench", 128), ("chat", 32), ("translation", 32)):
        for i in range(count):
            ood_manifest.append({
                "prompt_id": f"{ds}/{i}",
                "dataset": ds,
                "split": "evaluation",
                "prompt": f"{ds} prompt {i}",
            })
    ood_panel = exp2_runner.select_batch_panel(ood_manifest, block_unit=8)
    assert len(ood_panel) == 192
    assert len(exp2_runner.group_homogeneous_batches(ood_panel, 8)) == 24

    # 3. Relaxed batched trace validator at delta > 0 checks cycle["matches"].
    rel_records = [
        {"prompt_id": "gsm8k/0", "dataset": "gsm8k", "prompt_tokens": 10, "completion_tokens": 4,
         "token_ids": [99, 1, 7, 9], "request_ids": ["r1"]},
    ]
    rel_trace = [
        {
            "request": "r1", "start": 10, "batch_size": 1, "rounds": 1, "delta": 0.5,
            "remaining": 20, "candidates": [1, 7, 8], "best": [1, 2, 9],
            "matches": [True, True, False], "accepted": 2, "emitted": [1, 7, 9],
        },
    ]
    rt_summary = exp2_runner.summarize_hier_trace(
        rel_records, rel_trace, width=64, batched=True, expected_concurrency=1
    )
    assert rt_summary["all"]["accepted"] == 2
    assert rt_summary["all"]["committed"] == 3

    bad_trace = copy.deepcopy(rel_trace)
    del bad_trace[0]["matches"]
    with pytest.raises(ValueError, match="matches"):
        exp2_runner.summarize_hier_trace(rel_records, bad_trace, width=64, batched=True)

    # 4. quantspec_g8 mode rewrite ensures divergence.py scores it instead of skipping bf16_ar!
    bf16_row = {
        "status": "ok",
        "prompt_id": "gsm8k/0",
        "experiment_id": "qwen3_8b/bf16_ar/none/none/delta=0",
        "trial": {"experiment": {"mode": "bf16_ar"}},
        "token_ids": [1, 2, 3],
    }
    qs_raw = {
        "status": "ok",
        "prompt_id": "gsm8k/0",
        "experiment_id": "qwen3_8b/bf16_ar/none/none/delta=0",
        "trial": {"experiment": {"mode": "bf16_ar"}},
        "token_ids": [1, 9, 3],
    }
    assert divergences([bf16_row, {**qs_raw, "experiment_id": "quantspec_g8"}]) == []
    qs_rewritten = {
        **qs_raw,
        "experiment_id": "quantspec_g8",
        "trial": {"experiment": {"mode": "quantspec_g8"}},
    }
    divs = divergences([bf16_row, qs_rewritten])
    assert len(divs) == 1 and divs[0]["experiment_id"] == "quantspec_g8" and divs[0]["index"] == 1

    # 5. build_standard MT-Bench 80-prompt round-robin + quantcal_eval128 subsetting.
    fake_sb = []
    qid = 1
    for cat in build_untouched.MT_CATEGORIES:
        for rank in range(10):
            fake_sb.append({"question_id": qid, "category": cat, "turns": [f"{cat} prompt {rank}"]})
            qid += 1
    chat80 = build_standard.select_mtbench_80(fake_sb)
    assert len(chat80) == 80
    # First 64 prompts (used in B=1..8 batch panel) have exact 8 prompts per category.
    assert all(
        sum(1 for r in chat80[:64] if r["category"] == cat) == 8
        for cat in build_untouched.MT_CATEGORIES
    )
    fake_q276 = [
        *[
            {"prompt_id": f"gsm8k/{i:03d}", "dataset": "gsm8k", "prompt": f"math {i}", "answer": "#### 1"}
            for i in range(256)
        ],
        *[
            {"prompt_id": f"HumanEval/{i}", "dataset": "humaneval", "prompt": f"def f{i}():\n", "entry_point": f"f{i}", "test": ""}
            for i in range(20)
        ],
    ]
    q128 = build_standard.build_quantcal_eval128(fake_q276)
    assert len(q128) == 128
    assert sum(r["dataset"] == "gsm8k" for r in q128) == 108
    assert sum(r["dataset"] == "humaneval" for r in q128) == 20
    assert all(r["in_q276"] is True for r in q128)

