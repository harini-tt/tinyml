"""Non-thinking sampling controls, kept separate from T=1 and the thinking preset."""
from __future__ import annotations

PROFILES = {
    # Temperature, top-p, and top-k (None means no top-k filter).
    "qwen3_8b": (.7, .80, 20),
    "llama31_8b": (.6, .90, None),
}


def audit_filter(logits, out, model):
    """Check retained mass, boundary ties, support and renormalization against raw logits."""
    import torch
    temperature, cutoff, k = PROFILES[model]
    assert out.shape == logits.shape and torch.isfinite(out).all() and (out >= 0).all()
    assert (out.sum(-1) - 1).abs().max() < 3e-5
    raw = torch.softmax(logits.float() / temperature, dim=-1)
    support = out > 0
    size = support.sum(-1)
    assert size.min() > 0
    if k is not None:
        assert size.max() <= k
    selected = torch.where(support, raw, 0.)
    mass = selected.sum(-1)
    assert torch.allclose(out, selected / mass[:, None], atol=2e-5, rtol=8.e-5)
    boundary = torch.where(support, raw, 1.).amin(-1)
    dropped = torch.where(support, 0., raw).amax(-1)
    assert (dropped <= boundary + 1.e-6).all()
    assert ((mass >= cutoff - 5.e-5) | (size == (k or 0))).all()
    # Compiled top-p kernels may retain tied scores at the boundary.
    assert (torch.where(raw > boundary[:, None], raw, 0.).sum(-1) <= cutoff + 5.e-5).all()


def preset_probs(logits, info, model, *, audit=False):
    from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
    import torch

    temperature, cutoff, k = PROFILES[model]
    if info.need_top_k_sampling != (k is not None) or not info.need_top_p_sampling or info.need_min_p_sampling:
        raise ValueError("unexpected sampling filters")
    if logits.ndim != 2 or logits.shape[-1] < (k or 1):
        raise ValueError("expected one row of logits per position")
    z = logits.contiguous()
    out = build_speculative_verify_target_probs(
        next_token_logits=z, sampling_info=info, draft_token_num=len(z), bs=1,
        max_top_k=k, uniform_top_k_value=k, use_sparse_topk=k is not None,
    )[0].float()
    if audit:
        assert torch.allclose(info.temperatures.float(), torch.full_like(info.temperatures.float(), temperature))
        if k is not None:
            assert (info.top_ks == k).all()
        assert torch.allclose(info.top_ps.float(), torch.full_like(info.top_ps.float(), cutoff))
        audit_filter(z, out, model)
    return out
