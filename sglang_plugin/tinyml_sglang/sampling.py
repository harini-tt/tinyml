"""STEVE sampling for a single request.

DFlash proposes greedily. The inner model *samples* and only retains proposals
that match that draw. Its emitted token therefore has exactly the replica law r.
The last (outer) check couples this law to a stop-preserving relaxation of p.

No GPU initialization at import. Functions also support small CPU oracle tests.
"""

from __future__ import annotations
import math


def _cap(delta):
    if not math.isfinite(delta) or not 0 <= delta <= 20:
        raise ValueError("sampling slack must be finite and in [0, 20]")
    return math.expm1(delta)


def _ratio(numer, denom):
    import torch

    # Defined as zero for a zero denominator, even for subnormal probabilities.
    return numer / torch.where(denom > 0, denom, torch.ones_like(denom))


def relaxed_law(p, r, delta, stops=()):
    """Rows contain probabilities. Keep every coordinate between p and r.

    Transfer at most min(U,V) non-stop mass from tokens with p>r to those
    with r>p, with upward capacity min(r-p,(exp(delta)-1)p) and downward
    capacity min(p-r,(1-exp(-delta))p). These caps bound both likelihood ratios.
    Express the decrease relative to the lower bound to avoid cancellation at tiny r.
    """
    import torch

    c = _cap(delta)
    if c == 0:
        return p
    if p.shape != r.shape or p.ndim != 2:
        raise ValueError("expected two aligned matrices of next-token probabilities")
    diff = r - p
    gain = torch.minimum(diff.clamp_min(0), p * c)
    lower = torch.maximum(r, p * math.exp(-delta))
    loss = (p - lower).clamp_min(0)
    if len(stops):
        gain[:, stops] = 0
        loss[:, stops] = 0
    u = gain.sum(-1, keepdim=True)
    v = loss.sum(-1, keepdim=True)
    m = torch.minimum(u, v)
    # Compute p - m/v * loss as an interpolation when m is near v.
    # A truncated replica can have entirely disjoint support. When m=0
    # re-use p exactly, avoiding an extra rounding of lower + (p - lower).
    minus = torch.where((loss > 0) & (m > 0), lower + loss * _ratio(v - m, v), p)
    return minus + gain * _ratio(m, u)


def categorical(prob, generator=None):
    """Exponential race implements categorical sampling without sorting/replacement."""
    import torch

    noise = torch.empty_like(prob).exponential_(generator=generator)
    return (prob / noise.clamp_min_(torch.finfo(noise.dtype).tiny)).argmax(-1)


def direct_law(p, candidates, delta, stops=()):
    """Specialization for a point-mass draft. Last row is the unaltered bonus.

    The total non-stop mass excluding the proposal is computed by a masked
    reduction, not 1 - p(proposal), to keep tiny residuals well conditioned.
    """
    import torch

    c = _cap(delta)
    if c == 0:
        return p
    if p.ndim != 2 or len(candidates) != len(p) - 1:
        raise ValueError("the last scoring row must be a bonus")
    idx = candidates.long().reshape(-1, 1)
    pd = p[:-1].gather(-1, idx)
    other = p[:-1].clone()
    other.scatter_(1, idx, 0)
    if len(stops):
        other[:, stops] = 0
    v = other.sum(-1, keepdim=True)
    m = torch.minimum(c * pd, -math.expm1(-delta) * v)
    for stop in stops:
        m = m.masked_fill(idx == stop, 0.0)
    res = p.clone()
    res[:-1].copy_(other * _ratio(v - m, v).clamp_min(math.exp(-delta)))
    if len(stops):
        res[:-1, stops] = p[:-1, stops]
    res[:-1].scatter_(1, idx, pd + m)
    return res


def qwen_probs(logits, info, *, audit=False):
    """Use the pinned native DFlash transform for the Qwen thinking control.

    The full-vocabulary KL study never uses truncation. The separate reasoning
    sensitivity study transforms both the target and replica before coupling.
    """
    import torch
    from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs

    if not info.need_top_k_sampling or not info.need_top_p_sampling or info.need_min_p_sampling:
        raise ValueError("expected Qwen top-k and top-p filtering")
    if logits.ndim != 2 or logits.shape[1] < 20:
        raise ValueError("expected a matrix of next-token logits")
    z = logits.contiguous()
    out = build_speculative_verify_target_probs(
        next_token_logits=z,
        sampling_info=info,
        draft_token_num=len(z),
        bs=1,
        max_top_k=20,
        uniform_top_k_value=20,
        use_sparse_topk=True,
    )[0].float()
    if audit:
        assert torch.allclose(
            info.temperatures.float(), torch.full_like(info.temperatures.float(), 0.6)
        )
        assert (info.top_ks == 20).all()
        assert torch.allclose(info.top_ps.float(), torch.full_like(info.top_ps.float(), 0.95))
        audit_qwen_probs(z, out)
    return out


def audit_qwen_probs(logits, out):
    """Independently verify support, renormalization, and top-p boundary.

    The pinned kernel intersects top-k and top-p on the temperature-adjusted
    vocabulary. A tie at the nucleus cutoff can retain several equal tokens.
    """
    import torch

    assert logits.shape == out.shape
    assert torch.isfinite(out).all() and (out >= 0).all()
    assert (out.sum(-1) - 1).abs().max() < 1e-5
    count = (out > 0).sum(-1)
    assert count.min() >= 1 and count.max() <= 20
    raw = torch.softmax(logits.float() / 0.6, -1)
    kept = torch.where(out > 0, raw, torch.zeros_like(raw))
    mass = kept.sum(-1)
    assert (out - kept / mass[:, None]).abs().max() < 1e-4
    last = torch.where(out > 0, raw, torch.ones_like(raw)).amin(-1)
    missed = torch.where(out == 0, raw, torch.zeros_like(raw)).amax(-1)
    assert (missed <= last + 1e-6).all()
    assert ((mass >= 0.95 - 5e-5) | (count == 20)).all()
    assert (torch.where(raw > last[:, None], raw, 0.0).sum(-1) <= 0.95 + 5e-5).all()


def block_draw(logits, draft, delta=0.0, stops=(), generator=None, *, distribution=None, account=None, guard=None):
    """Draw one corrected token per candidate context and one bonus.

    Returning the draws as target_predict lets the stock DFlash worker commit
    the matching prefix plus the first independent correction (or the bonus).
    Given a deterministic draft, this is maximal coupling with a point mass.
    """
    import torch

    if logits.ndim != 2 or len(draft) + 1 != len(logits):
        raise ValueError("expected one block with a seeded position")
    p = logits.softmax(-1, dtype=torch.float32) if distribution is None else distribution
    law = direct_law(p, draft, delta, stops) if delta else p
    if guard is not None:
        assert account is None and delta == guard.delta
        law = guard.plan(p,law,draft)
    if account is not None:
        law = account.plan(p, law)
    return categorical(law, generator), p


def couple_rows(s, r, candidates, generator=None):
    """Independent maximal coupling on all rows. Used for conformance tests."""
    import torch

    idx = candidates.long().view(-1, 1)
    r_i = r.gather(1, idx).flatten()
    s_i = s.gather(1, idx).flatten()
    keep = torch.rand(s_i.shape, dtype=s.dtype, device=s.device, generator=generator) * r_i < s_i
    correction = categorical((s - r).clamp_min(0), generator)
    return torch.where(keep, candidates, correction), keep


def outer_check(
    logits, r, candidates, delta, stops=(), generator=None, audit=False, *, distribution=None, account=None, guard=None
):
    """Return accepted count and BF16-corrected fallback vector.

    Synchronize exactly once to read the first rejection. Only that row needs
    a residual draw. A fully accepted buffer emits no extra token.
    """
    import torch

    p = logits.softmax(-1, dtype=torch.float32) if distribution is None else distribution
    s = relaxed_law(p, r, delta, stops)
    if guard is not None:
        assert account is None and delta == guard.delta
        s = guard.plan(p,s,candidates)
    if account is not None:
        s = account.plan(p, s)
    idx = candidates.long().view(-1, 1)
    r_i = r.gather(1, idx).flatten()
    s_i = s.gather(1, idx).flatten()
    u = torch.rand(s_i.shape, dtype=s.dtype, device=s.device, generator=generator)
    keep = (u * r_i < s_i) | (s_i >= r_i)
    n = int(keep.int().cumprod(0).sum().item())
    out = candidates.clone()
    if n < len(candidates):
        residual = (s[n] - r[n]).clamp_min(0)
        out[n] = categorical(residual, generator)
        if audit:
            assert residual.sum() > 0 and out[n] != candidates[n]
    if audit:
        assert (r_i > 0).all()
        assert (s.sum(1) - 1).abs().max() < 3e-5
        assert (s >= 0).all() and torch.isfinite(s).all()
        assert (s <= torch.maximum(p, r) + 1e-6).all() and (s >= torch.minimum(p, r) - 1e-6).all()
        if len(stops):
            assert torch.equal(s[:, stops], p[:, stops])
        if not delta:
            assert torch.equal(s, p)
    if account is not None:
        account.commit(min(n + 1, len(candidates)))
    if guard is not None:
        guard.commit(min(n+1,len(candidates)), out)
    return n, out
