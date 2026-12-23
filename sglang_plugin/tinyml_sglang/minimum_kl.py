"""Offline, double-precision diagnostic for the choice of equal-retention law."""
import math


def law(p, r, delta, stops=()):
    """Minimize KL at maximal local retention by clipping one common ratio per side.

    Only the side with spare capacity needs a search. The other side moves
    its full capacity. This operator is never called by the timed server.
    """
    import torch

    assert p.shape == r.shape and p.ndim == 2 and p.dtype == r.dtype == torch.float64
    assert 0.0 <= delta <= 20
    up = torch.minimum((r - p).clamp_min(0), math.expm1(delta) * p)
    down = torch.minimum((p - r).clamp_min(0), -math.expm1(-delta) * p)
    if len(stops):
        up[:, stops] = 0
        down[:, stops] = 0
    u = up.sum(-1, keepdim=True)
    v = down.sum(-1, keepdim=True)
    move = torch.minimum(u, v)
    extra_up = u > v
    spare = torch.where(extra_up, up, down)
    hi = torch.where(extra_up, math.expm1(delta) * torch.ones_like(u),
                     -math.expm1(-delta) * torch.ones_like(v))
    lo = torch.zeros_like(hi)
    # For delta=1 the unsaturated ratio is located within 4e-13.
    for _ in range(42):
        mid = (lo + hi) * .5
        small = torch.minimum(mid * p, spare).sum(-1, keepdim=True) < move
        lo, hi = torch.where(small, mid, lo), torch.where(small, hi, mid)
    chosen = torch.minimum(.5 * (lo + hi) * p, spare)
    more = torch.where(extra_up, chosen, up)
    less = torch.where(extra_up, down, chosen)
    return torch.where(move == 0, p, torch.where(u == v, p + up - down, p + more - less))


def audit(p, r, base, stops):
    """Compare per-position divergence on identical target-distributed prefixes."""
    import torch

    alt = law(p, r, 1., stops)
    assert (p > 0).all() and (alt > 0).all()
    assert torch.equal(alt[:, stops], p[:, stops])
    ratios = alt / p
    assert (ratios >= math.exp(-1) - 2e-12).all() and (ratios <= math.e + 2e-12).all()
    assert ((alt.sum(-1) - 1).abs() < 2e-12).all()
    assert (alt >= torch.minimum(p, r) - 1e-13).all() and (alt <= torch.maximum(p, r) + 1e-13).all()
    retention_error = .5 * ((alt - r).abs().sum(-1) - (base - r).abs().sum(-1)).abs()
    assert (retention_error <= 2e-12).all()
    old, new = [], []
    for dst, s in ((old, base), (new, alt)):
        lr = s.log() - p.log()
        dst.extend(((-lr * p).sum(-1), (lr * s).sum(-1)))
    for x, y in zip(old, new):
        assert (y >= -2e-12).all() and (y <= x + 2e-12).all()
    return dict(costs=torch.stack([*old, *new], -1).tolist(),
                max_retention_error=retention_error.max().item())
