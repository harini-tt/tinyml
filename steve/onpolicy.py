"""On-policy calibration, measurement and distillation of quantized replicas.

A replica is on-policy for the BF16 verifier when its greedy continuation of a committed
prefix survives BF16 verification, so every rollout here follows the BF16 target.
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from steve.config import HEAD_PRECISIONS
from steve.utils import Tokens

Trajectory = tuple[Tokens, Tokens]  # Prompt tokens and the target's greedy continuation.


def _rows(verifier, prefix: Tokens, candidates: Tokens = ()) -> torch.Tensor:
    if hasattr(verifier, "rows"):  # Device tensor; no Python logit copies.
        return verifier.rows(prefix, candidates)
    return torch.tensor(verifier.score(prefix, candidates))


def rollout(verifier, prefix: Tokens, max_new_tokens: int) -> Tokens:
    """Greedy continuation of a prefix, ending with EOS if one is chosen."""
    output: Tokens = ()
    verifier.restore(prefix)
    while len(output) < max_new_tokens:
        output += (int(_rows(verifier, prefix + output)[-1].argmax()),)
        if output[-1] in verifier.eos_token_ids:
            break
    return output


def accepted(candidates: Tokens, rows: torch.Tensor, eos: frozenset[int], delta=0.0) -> int:
    """Tensor form of steve.verification.verify(...).accepted for rows[i] scoring candidates[i]."""
    if not candidates:
        return 0
    rows = rows[: len(candidates)]
    chosen = torch.tensor(candidates, device=rows.device)
    preferred = rows.argmax(-1)
    matches = chosen == preferred
    if delta > 0:
        special = torch.tensor(sorted(eos), device=rows.device)
        top, mine = rows.gather(1, preferred[:, None])[:, 0], rows.gather(1, chosen[:, None])[:, 0]
        near = (top.cpu().double() - mine.cpu().double() <= delta).to(rows.device)  # As Python.
        exact = torch.isin(chosen, special) | torch.isin(preferred, special)
        matches = torch.where(exact, matches, near)
    count = int(matches.long().cumprod(0).sum())
    stops = [i + 1 for i, token in enumerate(candidates[:count]) if token in eos]
    return stops[0] if stops else count


def measure(target, replica, trajectories: list[Trajectory], caps, deltas, starts=4) -> dict:
    """Teacher-forced agreement/gap/KL on target trajectories and free-run prefix survival.

    Survival is the operational metric: from a committed target prefix the replica runs
    greedily for up to K tokens and the target verifies that buffer in one causal pass.
    """
    eos = target.eos_token_ids
    positions = windows = 0
    agree = gap_sum = kl = 0.0
    within = dict.fromkeys(deltas, 0)
    cells = {(k, d): [0, 0, 0] for k in caps for d in deltas}  # accepted, proposed, full
    for prefix, continuation in trajectories:
        scores = _rows(target, prefix, continuation)[:-1]
        mine = _rows(replica, prefix, continuation)[:-1].to(scores.device)
        gaps = scores.max(-1).values - scores.gather(1, mine.argmax(-1)[:, None])[:, 0]
        positions += len(continuation)
        agree += float((mine.argmax(-1) == scores.argmax(-1)).sum())
        gap_sum += float(gaps.sum())
        kl += float(
            F.kl_div(mine.log_softmax(-1), scores.log_softmax(-1), log_target=True, reduction="sum")
        )
        for d in deltas:
            within[d] += int((gaps.cpu().double() <= d).sum())
        stride = max(1, len(continuation) // starts)
        for offset in list(range(0, len(continuation), stride))[:starts]:
            committed = prefix + continuation[:offset]
            buffer = rollout(replica, committed, max(caps))
            verdict = _rows(target, committed, buffer)
            windows += 1
            for (k, d), cell in cells.items():
                proposed = buffer[:k]
                kept = accepted(proposed, verdict, eos, d)
                cell[0] += kept
                cell[1] += len(proposed)
                cell[2] += kept == len(proposed)
    return {
        "positions": positions,
        "windows": windows,
        "top1_agreement": agree / positions,
        "mean_gap": gap_sum / positions,
        "kl": kl / positions,
        "gap_within": {f"{d:g}": n / positions for d, n in within.items()},
        "survival": {
            str(k): {
                f"{d:g}": {
                    "accepted": cells[k, d][0] / windows,
                    "survival": cells[k, d][0] / cells[k, d][1],
                    "full": cells[k, d][2] / windows,
                }
                for d in deltas
            }
            for k in caps
        },
    }


def as_ids(trajectories: list[Trajectory], device) -> list[torch.Tensor]:
    """Target rollouts as [1, T] input_ids: the calibration set for quant.quantize_model."""
    return [torch.tensor([p + c], device=device, dtype=torch.long) for p, c in trajectories]


def distill(
    target_model, replica, trajectories: list[Trajectory], steps=200, lr=1e-5, optimizer="Adam"
) -> dict:
    """Minimize KL(target || replica) on target rollouts, then bake the quantized weights.

    `replica` comes from make_replica(..., trainable=True): float32 latent weights behind
    a straight-through quantizer. It is returned frozen, in the target's dtype.
    """
    from steve import quant

    parameter = next(target_model.parameters())
    trainable = [
        p for m in replica.modules() if isinstance(m, quant.QuantLinear) for p in m.parameters()
    ]
    replica.requires_grad_(False)
    for p in trainable:
        p.requires_grad_(True)
    update = getattr(torch.optim, optimizer)(trainable, lr=lr)  # SGD keeps no moment buffers.
    losses = []
    for step in range(steps):
        prefix, continuation = trajectories[step % len(trajectories)]
        ids = torch.tensor([prefix + continuation], device=parameter.device, dtype=torch.long)
        rows = slice(len(prefix) - 1, -1)  # The positions BF16 verification will score.
        with torch.no_grad():
            teacher = target_model(input_ids=ids, use_cache=False).logits[0, rows].float()
        student = replica(input_ids=ids, use_cache=False).logits[0, rows].float()
        loss = F.kl_div(
            student.log_softmax(-1), teacher.log_softmax(-1), log_target=True, reduction="batchmean"
        )
        update.zero_grad(set_to_none=True)
        loss.backward()
        update.step()
        losses.append(loss.item())
    quant.freeze(replica)
    replica.to(parameter.dtype).eval().requires_grad_(False)
    epoch = min(steps, len(trajectories))
    return {
        "steps": steps,
        "lr": lr,
        "optimizer": optimizer,
        "first_kl": sum(losses[:epoch]) / epoch,
        "last_kl": sum(losses[-epoch:]) / epoch,
    }


def run_onpolicy(
    study: dict,
    model_key: str,
    prompts: list[dict],
    calibration_prompts: list[dict] | None = None,
    precisions: list[str] | None = None,
    *,
    device: str | None = None,
    calibrate: bool = False,
    distill_steps: int = 0,
    lr: float = 1e-5,
    optimizer: str = "Adam",
    rollout_tokens: int = 128,
    starts: int = 4,
    save: str | None = None,
) -> dict:
    """Measure PTQ, calibrated and distilled replicas of one target on held-out prompts."""
    from benchmarks.datasets import format_prompt
    from steve.replica import (
        CachedVerifier,
        TorchRuntime,
        eos_ids,
        load_target,
        make_replica,
        release,
        save_replica,
    )

    precisions = precisions or study["matrix"]["replica_precisions"]
    if not set(precisions) <= HEAD_PRECISIONS:
        raise ValueError(f"Unknown precision; expected some of {sorted(HEAD_PRECISIONS)}")
    if (calibrate or distill_steps) and not calibration_prompts:
        raise ValueError("Calibration and distillation need calibration prompts")
    measured = {p["prompt_id"] for p in prompts}
    if not prompts or measured & {p["prompt_id"] for p in calibration_prompts or []}:
        raise ValueError("Measure on prompts that were not used for calibration")
    model, tokenizer = load_target(model_key, study, device)
    target = CachedVerifier(model, eos_ids(model, tokenizer))
    runtime = TorchRuntime(target, tokenizer=tokenizer)

    def follow(rows):
        prefixes = [runtime.encode(format_prompt(row), study["thinking"]) for row in rows]
        return [(prefix, rollout(target, prefix, rollout_tokens)) for prefix in prefixes]

    held_out, calibration = follow(prompts), follow(calibration_prompts or [])
    caps, deltas = study["pilot"]["buffer_caps"], study["matrix"]["deltas"]
    variants = ["ptq"] + ["calibrated"] * calibrate + ["distilled"] * bool(distill_steps)
    rows = []
    for precision in precisions:
        for variant in variants if precision != "bf16" else ["identity"]:
            row = {"precision": precision, "variant": variant}
            if precision == "bf16":  # Sanity row: the target must fully accept itself.
                quantized = model
            else:
                samples = as_ids(calibration, target.device)
                quantized, row["quantization"] = make_replica(
                    model,
                    precision,
                    samples if calibrate and variant != "ptq" else None,
                    trainable=variant == "distilled",
                )
                if variant == "distilled":
                    row["distillation"] = distill(
                        model, quantized, calibration, distill_steps, lr, optimizer
                    )
            cache_precision = study.get("replica_cache", {}).get(precision, "bf16")
            replica = CachedVerifier(quantized, target.eos_token_ids, cache_precision)
            row.update(cache_precision=cache_precision)
            row.update(measure(target, replica, held_out, caps, deltas, starts))
            rows.append(row)
            if save and precision != "bf16" and variant == variants[-1]:
                path = Path(save) / f"{model_key}-{precision}.safetensors"
                row["checkpoint"] = save_replica(quantized, path, row)
            del replica, quantized
            release()
    return {
        "model": model_key,
        "target_checkpoint": study["models"][model_key]["target"],
        "device": str(target.device),
        "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
        "kernels": "emulated",
        "prompts": [p["prompt_id"] for p in prompts],
        "calibration_prompts": [p["prompt_id"] for p in calibration_prompts or []],
        "rollout_tokens": rollout_tokens,
        "rows": rows,
    }


def table(result: dict) -> str:
    caps = list(result["rows"][0]["survival"])
    lines = ["precision variant     top1    gap     kl      " + " ".join(f"K={k:<4}" for k in caps)]
    for row in result["rows"]:
        kept = " ".join(f"{row['survival'][k]['0']['accepted']:<6.2f}" for k in caps)
        lines.append(
            f"{row['precision']:<9} {row['variant']:<11} {row['top1_agreement']:<7.3f} "
            f"{row['mean_gap']:<7.3f} {row['kl']:<7.3f} {kept}"
        )
    return "\n".join(lines + ["K columns: mean replica tokens accepted per exact BF16 pass."])
