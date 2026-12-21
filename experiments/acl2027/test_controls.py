"""End-to-end fixtures for future data and the independent rejection/diagnostics gate."""

import json
from types import SimpleNamespace as S
import pytest
import torch
from tinyml_sglang.acl_diagnostics import Extension
from .validate import check_diagnostics
from .suite import parse, plan
from .run_arm import arguments, configure, sampling
from .panels import read, balanced_order

EOS = {5}


def batch(rid, cap):
    params = S(
        max_new_tokens=cap,
        temperature=1.0,
        top_k=-1,
        top_p=1.0,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    )
    return S(reqs=[S(rid=rid, sampling_params=params)], seq_lens=torch.zeros(1))


def keys():
    return dict(
        candidates=torch.tensor([[4, 2, 1, 3]]),
        next_token_logits=torch.arange(24).reshape(4, 6).float() / 4,
        sampling_info=S(is_all_greedy=False),
        bs=1,
    )


def record(tokens, n):
    return dict(rid="foo", token_ids=tokens, checks=n, prompt_id="p", prompt_tokens=5)


def test_block_teacher(tmp_path, monkeypatch):
    path = tmp_path / "teacher"
    tokens = [4, 2, 0, 3, 5]
    path.write_text(json.dumps(dict(rid="foo", token_ids=tokens)) + "\n")
    output = tmp_path / "out"
    monkeypatch.setenv("STEVE_TEACHER", str(path))
    monkeypatch.setenv("STEVE_DIAGNOSTICS", str(output))
    monkeypatch.setenv("STEVE_KL", "1")
    ext = Extension("hier", 0.0, 4)
    ext.start(batch("foo", 5), EOS)
    x = keys()
    ext.prompt(x["next_token_logits"][:1], -x["next_token_logits"][:1])
    res = S(
        next_token_ids=torch.zeros(1, dtype=torch.long),
        next_draft_input=S(bonus_tokens=torch.zeros(1, dtype=torch.long)),
    )
    ext.prefill(res)
    assert res.next_token_ids.item() == res.next_draft_input.bonus_tokens.item() == 4
    for i in (0, 2):
        kw = keys()
        ext.block(kw)
        assert kw["target_predict"][0, :2].tolist() == tokens[i + 1 : i + 3]
        ext.append(i, 2, 4, "cpu")
    n, out = ext.check(-x["next_token_logits"], torch.tensor(tokens[1:]), 1.0)
    assert n == 4 and out.tolist() == tokens[1:]
    traces = read(output)
    assert len(traces) == 2
    assert traces[0]["prefill"] and traces[0]["sums"]["r"][0] > 0
    assert traces[0]["sums"]["s1.0"][0] == 0
    check_diagnostics(record(tokens, 1), traces, dict(arm="hier_d1", teacher=True, kl=True), EOS)


def test_block_sampling(tmp_path, monkeypatch):
    output = tmp_path / "out"
    monkeypatch.setenv("STEVE_T1", "1")
    monkeypatch.setenv("STEVE_CHECK", "1")
    monkeypatch.setenv("STEVE_DIAGNOSTICS", str(output))
    ext = Extension("hier", 0.0, 4)
    ext.start(batch("foo", 4), EOS)
    kw = keys()
    # Deterministic token 2 from the replica on the first row, 3 on the second.
    kw["next_token_logits"].fill_(-1e3)
    for i, j in enumerate([2, 3, 4, 2]):
        kw["next_token_logits"][i, j] = 0.0
    ext.block(kw)
    assert kw["target_predict"].tolist() == [[2, 3, 4, 2]]
    ext.append(0, 2, 4, "cpu")
    t = kw["next_token_logits"][:2].clone()
    t[1, 3] = -1000
    t[1, 4] = 0
    n, out = ext.check(t, torch.tensor([2, 3]), 0.0)
    assert n == 1 and out.tolist() == [2, 4]
    check_diagnostics(
        record([4, 2, 4], 1), read(output), dict(arm="hier_d0", teacher=False, screen=False), EOS
    )
    with pytest.raises(AssertionError):
        check_diagnostics(
            record([4, 2, 3], 1),
            read(output),
            dict(arm="hier_d0", teacher=False, screen=False),
            EOS,
        )


def test_diagnostics_screen(tmp_path, monkeypatch):
    output = tmp_path / "out"
    monkeypatch.setenv("STEVE_SCREEN", "1")
    monkeypatch.setenv("STEVE_DIAGNOSTICS", str(output))
    ext = Extension("hier", 0.0, 4)
    ext.start(batch("foo", 5), EOS)
    z = keys()["next_token_logits"]
    ext.block(keys())
    ext.append(0, 4, 4, "cpu")
    ext.report_screen(z, torch.tensor([2, 1, 3, 4]), 0)
    tr = read(output)
    assert tr[0]["raw"] == [2, 1, 3, -1]
    check_diagnostics(record([4, 5], 1), tr, dict(arm="hier_d1", teacher=False, screen=True), EOS)
    tr[0]["accepted"] = 1
    with pytest.raises(AssertionError):
        check_diagnostics(
            record([4, 5], 1), tr, dict(arm="hier_d1", teacher=False, screen=True), EOS
        )


def test_sample_inputs():
    greedy = sampling(dict(input_ids=[3], cap=11), EOS, 0)
    sample = sampling(dict(input_ids=[3], cap=11), EOS, 1)
    assert sample["temperature"] == 1 and greedy["temperature"] == 0
    assert sample["top_k"] == -1 and sample["top_p"] == 1 and not sample["min_p"]
    assert greedy["stop_token_ids"] == sample["stop_token_ids"] == [5]


def test_configuration(tmp_path, monkeypatch):
    for key in ("TINYML_HIER_MODE", "STEVE_T1", "STEVE_KL", "STEVE_NATIVE", "STEVE_ENV_ROOT"):
        monkeypatch.delenv(key, raising=False)
    for stage, n in [
        ("smoke-sampling", 8),
        ("smoke-long", 4),
        ("smoke-audit", 4),
        ("sample", 8),
        ("long", 4),
        ("pilot-standard", 4),
        ("pilot-long", 4),
        ("kl", 3),
        ("screen", 2),
        ("greedy-replay", 4),
    ]:
        opts = parse([stage, "--root", str(tmp_path), "--teacher", "some_bf16.jsonl"])
        jobs = plan(opts)
        assert len(jobs) == len({name for name, _ in jobs}) == n
        for _, cmd in jobs:
            arg = arguments(cmd)
            argv, env, role, cfg = configure(arg, False)
            assert argv.count("--random-seed") == 1 and "--disable-radix-cache" in argv
            assert argv[argv.index("--max-running-requests") + 1] == "1"
            if arg.temp and arg.arm != "bf16":
                assert env["STEVE_T1"] == "1"
            if not arg.temp:
                assert "STEVE_T1" not in env
            if arg.arm.startswith("hier"):
                assert (
                    env["TINYML_HIER_BUFFER"] == "64" and env["TINYML_HIER_SHARED_PREFILL"] == "1"
                )
                assert "int4" in argv[argv.index("--speculative-draft-model-path") + 1]
            if arg.arm.startswith("direct"):
                assert "int8" in argv[argv.index("--speculative-draft-model-path") + 1]
                assert env["TINYML_HIER_MODE"] == "draft-w8"
            if arg.panel == "math500" or arg.long:
                assert cfg.context_length >= 10240


def test_strata():
    values = [dict(level=i, k=j) for i, n in enumerate((43, 90, 105, 128, 134)) for j in range(n)]
    order = balanced_order(values, "level", 20261221)
    assert order == balanced_order(values, "level", 20261221)
    assert len({(v["level"], v["k"]) for v in order}) == 500
    for n in (50, 100, 200, 300, 400):
        for lev, num in enumerate((43, 90, 105, 128, 134)):
            assert abs(sum(v["level"] == lev for v in order[:n]) - n * num / 500) <= 2


def test_width_isolated(tmp_path):
    for stage, seed in (("smoke-width", 17), ("pilot-width", 17), ("width", 43), ("width", 109)):
        jobs = plan(parse([stage, "--root", str(tmp_path), "--seed", str(seed)]))
        assert len(jobs) == 1
        arm, cmd = jobs[0]
        a = arguments(cmd)
        assert arm == a.arm == "hier_d0" and a.temp == 1 and a.short_buffer
        assert a.panel == ("smoke" if stage == "smoke-width" else "standard")
        assert a.limit == (8 if stage == "pilot-width" else None)
        argv, env, _, _ = configure(a, False)
        assert env["TINYML_HIER_BUFFER"] == "32"
        a.short_buffer = False
        baseline, control_env, _, _ = configure(a, False)
        assert env == {**control_env, "TINYML_HIER_BUFFER": "32"}
        assert control_env["TINYML_HIER_BUFFER"] == "64"
        assert argv == baseline
    with pytest.raises(AssertionError):
        plan(parse(["width", "--root", str(tmp_path), "--seed", "17"]))
