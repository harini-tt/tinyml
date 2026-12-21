"""Temperature-one STEVE, single request, untruncated vocabulary.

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
    minus = torch.where(loss > 0, lower + loss * _ratio(v - m, v), p)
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


def block_draw(logits, draft, delta=0.0, stops=(), generator=None):
    """Draw one corrected token per candidate context and one bonus.

    Returning the draws as target_predict lets the stock DFlash worker commit
    the matching prefix plus the first independent correction (or the bonus).
    Given a deterministic draft, this is maximal coupling with a point mass.
    """
    import torch

    if logits.ndim != 2 or len(draft) + 1 != len(logits):
        raise ValueError("expected one block with a seeded position")
    p = logits.softmax(-1, dtype=torch.float32)
    law = direct_law(p, draft, delta, stops) if delta else p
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


def outer_check(logits, r, candidates, delta, stops=(), generator=None, audit=False):
    """Return accepted count and BF16-corrected fallback vector.

    Synchronize exactly once to read the first rejection. Only that row needs
    a residual draw. A fully accepted buffer emits no extra token.
    """
    import torch

    p = logits.softmax(-1, dtype=torch.float32)
    s = relaxed_law(p, r, delta, stops)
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
    return n, out
