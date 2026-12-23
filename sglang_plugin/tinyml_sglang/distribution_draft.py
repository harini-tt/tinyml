"""Full-distribution direct DFlash control at T=1, batch one.

Conditioned on the current context, the draft head emits in parallel one
probability vector for each of the B-1 masked positions. We draw each token
independently. At a reached position the BF16 logits include exactly the
previously accepted draws. The proposal law there is the corresponding
precomputed marginal, not a point mass on its sampled token.
"""
from __future__ import annotations

import math
import torch

from .sampling import categorical, relaxed_law


class DraftRows:
    """Keep one persistent device buffer across capture and graph replays."""

    def __init__(self, like, k):
        self.prob = torch.empty((k - 1, like.shape[0]), dtype=torch.float32, device=like.device)
        self.ids = torch.empty(k - 1, dtype=torch.long, device=like.device)

    def draw(self, logits, generator=None):
        if logits.shape != self.prob.shape:
            raise ValueError(f"expected {self.prob.shape} draft logits, got {logits.shape}")
        self.prob.copy_(torch.softmax(logits, dim=-1, dtype=torch.float32))
        self.ids.copy_(categorical(self.prob, generator))
        return self.ids


def draw_replica_head(ext, head, states, width):
    """Single-request full proposals from the loaded, unsharded replica head."""
    if states.ndim != 2 or len(states) != width - 1:
        raise ValueError("expected a single block without the seed token")
    logits = head.quant_method.apply(head, states, None)
    n = int(getattr(head, "org_vocab_size", 0) or logits.shape[-1])
    shard = getattr(head, "shard_indices", None)
    if n <= 0 or n > logits.shape[-1] or (shard is not None and (
            shard.org_vocab_start_index or shard.num_added_elements or shard.num_org_elements != n)):
        raise ValueError("full replica draft needs one unsharded vocabulary")
    logits = logits[:, :n]
    if getattr(ext, "draft_rows", None) is None:
        ext.draft_rows = DraftRows(logits.T, width)
    return ext.draft_rows.draw(logits)


def sampled_block(logits, draft, q, delta, stops=(), *, account=None, generator=None, audit=False,
                  return_distribution=False):
    """Hand the native block commit kernel a prefix, one correction or a bonus.

    A single residual row is sampled. The first failing index is selected on
    device. The worker ignores all predictions after the first correction.
    """
    if logits.shape != (len(draft)+1, q.shape[1]) or q.shape[0] != len(draft):
        raise ValueError("require one BF16 bonus row, one draft distribution per proposal")
    p = logits.softmax(-1, dtype=torch.float32)
    s = torch.cat((relaxed_law(p[:-1],q,delta,stops), p[-1:])) if delta else p
    if account is not None:
        s = account.plan(p,s)
    idx = draft.long()[:,None]
    qp = q.gather(1,idx).flatten()
    sp = s[:-1].gather(1,idx).flatten()
    u = torch.rand(qp.shape, device=q.device, dtype=q.dtype, generator=generator)
    keep = (sp >= qp) | (u * qp < sp)
    first = keep.int().cumprod(0).sum().reshape(1)
    target = s.index_select(0,first)
    proposed = q.index_select(0,first.clamp_max(len(draft)-1))
    residual = torch.where((first == len(draft))[:,None],target,(target-proposed).clamp_min(0))
    correction = categorical(residual,generator)
    result = torch.cat((draft.long(),correction))
    result.scatter_(0,first,correction)
    if audit:
        assert (qp>0).all() and (residual.sum(-1)>0).all()
        assert torch.isfinite(q).all() and (q.sum(-1)-1).abs().max()<3e-5
        assert torch.isfinite(s).all() and (s.sum(-1)-1).abs().max()<3e-5
        assert torch.equal(s[:,stops],p[:,stops]) and torch.equal(s[-1],p[-1])
        assert (s >= p*math.exp(-delta)-2e-7).all()
        assert (s <= p*math.exp(delta)+2e-7).all()
        assert torch.equal(result[:int(first)], draft[:int(first)])
        if int(first)<len(draft):
            assert result[int(first)] != draft[int(first)]
    # In a hierarchy the verifier here is the replica. Only the reached rows
    # of its exact distribution are cached for the final BF16 coupling.
    if return_distribution:
        assert delta == 0 and account is None
        return result, p
    return result
