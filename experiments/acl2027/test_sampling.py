"""Small CPU/GPU-independent oracle, repeated statistical checks and toy rollbacks."""

import itertools, math, os
import pytest
import torch
from tinyml_sglang import sampling as sp

DEV = os.environ.get("ACL_TEST_DEVICE", "cpu")
torch.set_num_threads(2)


def reference(p, r, delta, eos):
    up = [
        0 if i in eos else max(0, min(b, math.exp(delta) * a) - a)
        for i, (a, b) in enumerate(zip(p, r, strict=True))
    ]
    down = [
        0 if i in eos else max(0, a - max(b, math.exp(-delta) * a))
        for i, (a, b) in enumerate(zip(p, r, strict=True))
    ]
    u, v = sum(up), sum(down)
    if u * v == 0:
        return p
    return [
        a + min(u, v) * (x / u - y / v) for a, x, y in zip(p, up, down, strict=True)
    ]


def kl(p, r):
    return (p * (p.log() - r.log())).sum(-1)


@pytest.mark.parametrize("delta", [0, 1e-7, 0.25, 0.5, 1, 2, 8])
@pytest.mark.parametrize("eos", [(), (0,), (1, 5)])
def test_law_and_dominance(delta, eos):
    gen = torch.Generator(device=DEV).manual_seed(34)
    x = torch.randn((2, 201, 8), dtype=torch.float64, device=DEV, generator=gen)
    p, r = (x * 4).softmax(-1)
    r[0] = p[0]
    s = sp.relaxed_law(p, r, delta, eos)
    expected = torch.tensor(
        [reference(a, b, delta, eos) for a, b in zip(p.tolist(), r.tolist())],
        device=DEV,
        dtype=p.dtype,
    )
    assert torch.allclose(s, expected, rtol=1e-9, atol=1e-12)
    assert s.min() > 0
    assert (s.sum(-1) - 1).abs().max() < 1e-12
    assert (s >= math.exp(-delta) * p - 1e-12).all()
    assert (s <= math.exp(delta) * p + 1e-12).all()
    assert (s >= torch.minimum(p, r) - 1e-12).all() and (
        s <= torch.maximum(p, r) + 1e-12
    ).all()
    assert (kl(s, p) <= kl(r, p) + 1e-12).all() and (kl(p, s) <= kl(p, r) + 1e-12).all()
    for div in [kl(s, p), kl(p, s)]:
        assert (div <= delta * math.tanh(delta / 2) + 1e-12).all()
    assert torch.equal(s[:, eos], p[:, eos])
    # Maximal retention is one minus TV(r,s).
    gain = (r - p).clamp_min(0).minimum(math.expm1(delta) * p)
    d = (p - r).clamp_min(0).minimum(-math.expm1(-delta) * p)
    gain[:, eos] = 0
    d[:, eos] = 0
    assert torch.allclose(
        (r - s).abs().sum(-1) / 2,
        (r - p).abs().sum(-1) / 2 - gain.sum(-1).minimum(d.sum(-1)),
        atol=1e-11,
    )


@pytest.mark.parametrize("delta", [0, 0.5, 1, 2])
def test_point_proposal(delta):
    p = torch.tensor(
        [
            [0.03, 0.27, 0.64, 0.06],
            [0.76, 0.21, 0.02, 0.01],
            [0.1, 0.2, 0.3, 0.4],
            [0.7, 0.2, 0.06, 0.04],
        ],
        device=DEV,
        dtype=torch.float64,
    )
    for stops in ((), (3,), (0, 2, 3)):
        ids = torch.tensor([2, 1, 0], device=DEV)
        q = torch.nn.functional.one_hot(ids, 4).to(p)
        s = sp.direct_law(p, ids, delta, stops)
        assert torch.allclose(s[:-1], sp.relaxed_law(p[:-1], q, delta, stops))
        assert torch.equal(s[-1], p[-1])


@pytest.mark.parametrize("delta", [0, 0.5, 1, 2])
def test_empirical_coupling(delta):
    g = torch.Generator(device=DEV).manual_seed(2026)
    n = 150000
    p = torch.tensor([[0.45, 0.18, 0.07, 0.30]], device=DEV)
    r = torch.tensor([[0.09, 0.72, 0.10, 0.09]], device=DEV)
    s = sp.relaxed_law(p, r, delta, (3,))
    ids = sp.categorical(r.expand(n, -1), g)
    y, k = sp.couple_rows(s.expand(n, -1), r.expand(n, -1), ids, g)
    assert (y[~k] != ids[~k]).all()
    assert (y.bincount(minlength=4) / n - s).abs().max() < 0.006
    assert abs(k.float().mean() - torch.minimum(s, r).sum()) < 0.006
    assert abs((y == 3).float().mean() - p[0, 3]) < 0.006


def test_first_rejection_and_deterministic_bonus():
    z = torch.full((4, 5), -200.0, device=DEV)
    z[range(4), [0, 1, 3, 4]] = 200
    candidates = torch.tensor([0, 1, 2, 3], device=DEV)
    m = torch.nn.functional.one_hot(candidates, 5).float()
    draw, r = sp.block_draw(z, candidates[:3])
    assert draw.tolist() == [0, 1, 3, 4]
    for delta in (0, 0.5, 1):
        n, corrected = sp.outer_check(z, m, candidates, delta, (4,), audit=True)
        assert n == 2 and corrected[: n + 1].tolist() == [0, 1, 3]
        n, corrected = sp.outer_check(z, r, draw, delta, (4,), audit=True)
        assert n == 4 and corrected.tolist() == draw.tolist()
        n, corrected = sp.outer_check(
            z[:1], m[2:3], candidates[2:3], delta, (4,), audit=True
        )
        assert n == 0 and corrected.tolist() == [0]


def test_forward_sequence_kl_chain_rule():
    g = torch.Generator(device=DEV).manual_seed(651)
    dtype = torch.float64
    p, r = torch.randn((2, 15, 2), generator=g, device=DEV, dtype=dtype).softmax(-1)
    s = sp.relaxed_law(p, r, 0.5)

    def joint(probs):
        parts = []
        for seq in itertools.product([0, 1], repeat=4):
            ptr = 0
            prob = 1
            for x in seq:
                prob = prob * probs[ptr, x]
                ptr = 2 * ptr + x + 1
            parts.append(prob)
        return torch.stack(parts)

    P, S, R = map(joint, (p, s, r))
    assert kl(P, S) <= kl(P, R) + 1e-12
    w = torch.ones(15, dtype=dtype, device=DEV)
    for j in range(7):
        w[2 * j + 1 : 2 * j + 3] = w[j] * p[j]
    assert abs(kl(P, S) - (w * kl(p, s)).sum()) < 1e-12


def test_invalid_slack():
    for value in (float("inf"), float("nan"), -1):
        with pytest.raises(ValueError):
            sp._cap(value)


def test_teacher_prefill_replaces_both_inference_buffers():
    from types import SimpleNamespace
    from tinyml_sglang.acl_diagnostics import Extension

    ext = Extension.__new__(Extension)
    ext.replay = True
    ext.forced = torch.tensor([47, 9], dtype=torch.long, device=DEV)
    with torch.inference_mode():
        result = SimpleNamespace(
            next_token_ids=torch.zeros((1, 1), dtype=torch.int32, device=DEV),
            next_draft_input=SimpleNamespace(
                bonus_tokens=torch.zeros((1,), dtype=torch.long, device=DEV)
            ),
        )
    assert ext.prefill(result) is result
    assert (
        result.next_token_ids.item()
        == result.next_draft_input.bonus_tokens.item()
        == 47
    )
    ext.replay = False
    ext.forced[0] = 55
    assert ext.prefill(result).next_token_ids.item() == 47
