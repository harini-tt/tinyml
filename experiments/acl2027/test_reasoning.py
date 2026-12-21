"""Qwen thinking sampling is independent of the temperature-one KL study."""

import os
from types import SimpleNamespace
import torch
import pytest
from tinyml_sglang import sampling as sp
from tinyml_sglang.acl_diagnostics import Extension
from .run_arm import arguments, configure, sampling
from .suite import parse, plan
from .test_controls import batch

DEV = os.environ.get("ACL_TEST_DEVICE", "cpu")


def test_isolated_controls(tmp_path):
    for stage in ("smoke-reason", "pilot-reason", "reason"):
        jobs = plan(parse([stage, "--root", str(tmp_path)]))
        assert sorted(a for a, _ in jobs) == ["bf16", "direct_d1", "hier_d1", "replica_dflash"]
        for arm, command in jobs:
            args = arguments(command)
            assert args.temp == 0.6 and args.stock == (arm == "replica_dflash")
            assert (args.panel == "smoke" and args.long) or args.panel == "math500"
            if stage == "reason":
                assert args.limit == 128 and args.seed == 17
            _, env, _, cfg = configure(args, False)
            assert cfg.context_length >= 10240
            assert ("STEVE_QWEN_SAMPLE" in env) == (arm != "bf16")
            params = sampling(dict(input_ids=[1], cap=47), {4}, args.temp)
            assert (params["temperature"], params["top_k"], params["top_p"]) == (0.6, 20, 0.95)


def test_qwen_profile_rejects_mixed_settings(monkeypatch):
    monkeypatch.setenv("STEVE_T1", "1")
    monkeypatch.setenv("STEVE_QWEN_SAMPLE", "1")
    ext = Extension("hier", 0, 16)
    with pytest.raises(ValueError):
        ext.start(batch("unit", 10), {4})
    b = batch("qwen", 10)
    p = b.reqs[0].sampling_params
    p.top_p, p.top_k, p.temperature = 0.95, 20, 0.6
    ext.start(b, {4})


def _oracle(z):
    v, idx = (z / 0.6).softmax(-1).topk(20)
    support = v.cumsum(-1) - v < 0.95
    mass = v * support
    return torch.zeros_like(z).scatter_(1, idx, mass / mass.sum(-1, keepdim=True))


def test_probability_audit():
    g = torch.Generator(device=DEV).manual_seed(81)
    z = torch.randn((64, 256), device=DEV, generator=g)
    z[:32] *= 5.0
    p = _oracle(z)
    sp.audit_qwen_probs(z, p)
    with pytest.raises(AssertionError):
        sp.audit_qwen_probs(z, p.roll(1, dims=1))
    with pytest.raises(AssertionError):
        sp.audit_qwen_probs(z, torch.softmax(z / 0.6, dim=-1))


def test_disjoint_truncated_support():
    # A replica-only candidate is rejected regardless of slack.
    p = torch.tensor([[0.0, 0.2, 0.8, 0.0], [0.7, 0.2, 0.0, 0.1]], device=DEV)
    r = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.5, 0.0]], device=DEV)
    candidate = torch.tensor([0, 2], device=DEV)
    s = sp.relaxed_law(p, r, 1.0, [3])
    assert torch.equal(s[0], p[0])
    assert torch.equal(s[:, 3], p[:, 3])
    assert torch.equal(s == 0, p == 0)
    assert (s.sum(1) - 1).abs().max() < 1e-6
    n, result = sp.outer_check(
        torch.zeros_like(p), r, candidate, 1.0, [3], audit=True, distribution=p
    )
    assert n == 0 and int(result[0]) in (1, 2)
    draws, q = sp.block_draw(torch.zeros_like(p), candidate[:1], distribution=p)
    assert torch.equal(q, p) and (p.gather(-1, draws[:, None]) > 0).all()


@pytest.mark.skipif(DEV != "cuda", reason="requires the actual SGLang CUDA kernel")
def test_pinned_gpu_transform():
    from sglang.srt.runtime_context import create_context, use_context
    from sglang.srt.server_args import ServerArgs
    from .panels import TARGET

    params = SimpleNamespace(
        temperatures=torch.tensor([[0.6]], device=DEV),
        top_ks=torch.tensor([20], dtype=torch.int32, device=DEV),
        top_ps=torch.tensor([0.95], device=DEV),
        need_top_k_sampling=True,
        need_top_p_sampling=True,
        need_min_p_sampling=False,
        sampling_seed=None,
    )
    gen = torch.Generator(device=DEV).manual_seed(517)
    z = torch.randn((16, 151936), device=DEV, generator=gen)
    z[:8] *= 6
    # Pinned SGLang reads the worker's deterministic and parallel settings when
    # picking a top-p kernel. A standalone pytest process has no active worker.
    server = ServerArgs(
        model_path="Qwen/Qwen3-8B",
        revision=TARGET,
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_running_requests=1,
    )
    context = create_context(server, role="scheduler")
    with use_context(context):
        actual = sp.qwen_probs(z, params, audit=True)
    ref = _oracle(z)
    assert torch.allclose(actual, ref, atol=2e-5)
