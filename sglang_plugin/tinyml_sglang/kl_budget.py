"""Causal KL accounting, one request at a time. No generated answer is a teacher here."""

import math
import torch

# Reserve a small rounding margin per changed row for FP32 verification.
# The analytic result is for exact arithmetic. The GPU audit compares FP32
# against the normalized, double precision conditional KL independently.
PAD = 2e-6


def cost(p, s):
    """Per-position generalized KL. For unit-sum rows this is KL(p || s)."""
    # log1p is accurate even for the many coordinates that barely move.
    # The controller is used at local slack <= 1, where the ratio is bounded.
    tiny = torch.finfo(p.dtype).tiny
    d = s - p
    v = d - p * torch.log1p((d / p.clamp_min(tiny)).clamp_min(-0.999999))
    return v.sum(-1).double().clamp_min(0)


def allocation(k, remaining):
    """Exclusive scan. Later positions cannot influence earlier mixture weights."""
    charges = k + PAD * (k > 0).to(k.dtype)
    prefix = charges.cumsum(0)
    before = torch.cat([prefix.new_zeros(1), prefix[:-1]])
    available = (remaining - before).clamp_min(0)
    keep = torch.where(charges > 0, available / charges.clamp_min(1e-100), 1.).clamp_max(1)
    return keep, (remaining - prefix).clamp_min(0)


def mix(p, s, alpha):
    # Preserve target stops and unchanged coordinates bit for bit. Endpoints
    # are exact, including a request that has run out of budget.
    w = alpha[:, None].to(p.dtype)
    return torch.where(p == s, p, p * (1.0 - w) + s * w)


class Account:
    """Plan a vector of rows, then debit through the *first* rejection only."""

    def __init__(self, budget, device, audit=False):
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("invalid forward KL budget")
        self.balance = torch.tensor(float(budget), device=device, dtype=torch.float64)
        self.audit = audit
        self.initial = float(budget)
        self.planned = None
        self.actual = 0.0
        self.partial = 0
        self.rows = 0

    def plan(self, p, s):
        assert self.planned is None and len(p) and s.shape == p.shape
        k = cost(p, s)
        a, self.planned = allocation(k, self.balance)
        q = mix(p, s, a)
        if self.audit:
            # Scalar recurrence against a separate definition of divergence.
            assert torch.isfinite(q).all() and (q >= 0).all()
            assert (q.sum(-1) - 1.).abs().max() < 3e-5
            assert torch.equal(q[p == s], p[p == s])
            av, bal, debits = a.tolist(), float(self.balance), k.tolist()
            for i, x in enumerate(debits):
                charge = x + (PAD if x > 0 else 0.)
                factor = min(1., bal / charge) if charge else 1.
                assert abs(factor - av[i]) < 1e-7
                bal = max(0., bal - charge)
            pp, qq = (x.double().clamp_min(1e-100) for x in (p, q))
            pp, qq = pp / pp.sum(-1, True), qq / qq.sum(-1, True)
            self.audit_kl = (pp * (pp.log() - qq.log())).sum(-1)
            assert (self.audit_kl <= a * (k + PAD) + 2e-7).all()
            self.audit_alpha = a
        return q

    def commit(self, n):
        assert self.planned is not None
        # Direct DFlash publishes a device-side length. Avoid synchronizing
        # the host merely to select the balance of the reached prefix.
        if isinstance(n, int):
            assert 1 <= n <= len(self.planned)
            self.balance = self.planned[n - 1]
        else:
            self.balance = self.planned.gather(0, n.reshape(1).long() - 1)[0]
        if self.audit:
            n = int(n)
            self.actual += self.audit_kl[:n].sum().item()
            a = self.audit_alpha[:n]
            self.partial += int(((a > 0) & (a < 1)).sum())
            self.rows += n
            assert self.actual <= self.initial - float(self.balance) + self.rows * 2e-7
            assert self.partial <= 1
        self.planned = None
