"""Fixed-round exact or relaxed hierarchical decoding over multiple independent request rows."""

import logging
from .worker import relaxed_matches, request_stops

logger = logging.getLogger(__name__)


def verified_rows(candidates, scores, lengths, budgets, stops, matches=None):
    """Commit a prefix per row, including the first correction, EOS, or cap."""
    import torch

    bs, width = candidates.shape
    if (
        scores.shape != candidates.shape
        or lengths.shape != (bs,)
        or budgets.shape != (bs,)
        or len(stops) != bs
        or (matches is not None and matches.shape != candidates.shape)
    ):
        raise ValueError("Incompatible batched verifier inputs")
    pos = torch.arange(width, device=candidates.device).expand(bs, -1)
    limit = torch.minimum(lengths, budgets)
    end = torch.zeros_like(candidates, dtype=torch.bool)
    for lane, ids in enumerate(stops):
        for token in ids:
            end[lane] |= candidates[lane] == token
    # A matching EOS is included. A mismatch emits exactly the verifier's correction.
    first_stop = torch.where(end, pos + 1, width).amin(dim=1)
    count = torch.minimum(limit, first_stop)
    agreed = (candidates == scores) if matches is None else matches
    mismatch = (pos < count[:, None]) & ~agreed
    accepted = torch.minimum(count, torch.where(mismatch, pos, width).amin(dim=1))
    committed = torch.minimum(count, accepted + 1)
    tokens = torch.where(pos < accepted[:, None], candidates, scores)
    tokens = torch.where(pos < committed[:, None], tokens, 0)
    return tokens, committed, accepted, count


def fixed_round_step(owner, batch, next_round, rounds, on_publish=None):
    """Generate each lane's tentative prefix, then return only its verified output."""
    import torch

    verifier = owner._hier_verifier
    width, block = verifier.config["width"], int(owner.block_size)
    delta = float(verifier.config.get("delta") or 0.0)
    if (
        not (0.0 <= delta < float("inf"))
        or verifier.config["margin"] is not None
        or not 1 <= rounds * block <= width
    ):
        raise ValueError(
            "Fixed batched rounds forbid margin early-exit and require enough reserved rows"
        )
    bs = len(batch.reqs)
    if not 1 <= bs <= 8:
        raise ValueError("Unsupported batch size for the fixed-round prototype")
    start = batch.seq_lens.clone()
    initial_cpu = (
        batch.seq_lens_cpu.clone() if batch.seq_lens_cpu is not None else start.cpu()
    )
    first = batch.spec_info
    bonus = first.bonus_tokens.clone()
    carried = {
        name: getattr(first, name)
        for name in (
            "nxt_kv_lens_cpu",
            "nxt_kv_lens_sum",
            "max_top_k",
            "uniform_top_k_value",
        )
        if hasattr(first, name)
    }
    caps = [r.sampling_params.max_new_tokens - len(r.output_ids) for r in batch.reqs]
    if any(n < 1 for n in caps):
        raise ValueError("Finished request in hierarchical decode batch")
    budgets = torch.tensor(caps, device=start.device)
    candidates = torch.zeros((bs, width), dtype=torch.long, device=start.device)
    lengths = [0] * bs
    for step in range(rounds):
        result = next_round(batch)
        new_counts = result.accept_lens.tolist()
        tokens = result.next_token_ids.view(bs, block)
        for i, n in enumerate(new_counts):
            if not 1 <= n <= block or lengths[i] + n > width:
                raise RuntimeError("Native draft length exceeded reserved slots")
            candidates[i, lengths[i] : lengths[i] + n].copy_(tokens[i, :n])
            lengths[i] += n
        if step + 1 == rounds or all(
            n >= cap for n, cap in zip(lengths, caps, strict=True)
        ):
            break
        following = result.next_draft_input
        for name, value in carried.items():
            setattr(following, name, value)
        batch.spec_info = following
        batch.seq_lens = result.new_seq_lens
        batch.seq_lens_cpu = initial_cpu + initial_cpu.new_tensor(lengths)
        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        batch.input_ids = None
        batch.forward_mode = verifier.module.ForwardMode.DECODE

    ids = torch.empty_like(candidates)
    ids[:, 0] = bonus.reshape(-1)
    ids[:, 1:] = candidates[:, :-1]
    stops = [request_stops(r) for r in batch.reqs]
    logits = verifier.verify(batch, start, initial_cpu, ids)
    if delta > 0:
        top_values, best = logits.max(dim=-1)
        chosen = logits.gather(-1, candidates.unsqueeze(-1)).squeeze(-1)
        stop_rows = [sorted(s) for s in stops]
        max_stops = max(map(len, stop_rows), default=0)
        stops_tensor = (
            torch.tensor(
                [row + [-1] * (max_stops - len(row)) for row in stop_rows],
                dtype=torch.long,
                device=candidates.device,
            )[:, None, :]
            if max_stops
            else None
        )
        matches = relaxed_matches(top_values, best, chosen, candidates, delta, stops_tensor)
    else:
        best = logits.argmax(dim=-1)
        matches = best == candidates
    padded, committed, accepted, count = verified_rows(
        candidates,
        best,
        start.new_tensor(lengths),
        budgets,
        stops,
        matches,
    )
    new_lens = start + committed.to(start.dtype)
    final = padded.gather(1, (committed - 1)[:, None]).reshape(-1).to(bonus.dtype)
    result.next_token_ids = padded.to(result.next_token_ids.dtype).reshape(-1)
    result.accept_lens = committed.to(result.accept_lens.dtype)
    result.speculative_num_draft_tokens = width
    if hasattr(result, "speculative_output_stride"):
        result.speculative_output_stride = width
    result.new_seq_lens = new_lens
    result.next_draft_input = owner._make_next_draft_input_decode(
        bonus_tokens=final, new_seq_lens=new_lens
    )
    result.block_accept_lens = result.cap_lens = None
    if on_publish is not None:
        on_publish(new_lens)
    if bs not in owner._seen_hier_batches:
        logger.warning(
            "tinyml fixed-round BF16 verification active: lanes=%d rounds=%d delta=%g",
            bs,
            rounds,
            delta,
        )
        owner._seen_hier_batches.add(bs)
    if verifier.config["trace"]:
        for i, (a, n, k) in enumerate(
            zip(accepted.tolist(), count.tolist(), committed.tolist(), strict=True)
        ):
            verifier.trace(
                dict(
                    request=batch.reqs[i].rid,
                    start=int(initial_cpu[i]),
                    batch_size=bs,
                    rounds=step + 1,
                    delta=float(delta),
                    candidates=candidates[i, :n].tolist(),
                    best=best[i, :n].tolist(),
                    matches=matches[i, :n].tolist(),
                    remaining=caps[i],
                    accepted=a,
                    emitted=padded[i, :k].tolist(),
                )
            )
    return result
