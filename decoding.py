"""Exact and relaxed verification plus the shared decoding loop."""

import math
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

from config import HEAD_MODES, REPLICA_MODES, Experiment, Schedule
from models import Logits, Runtime, Tokens


def greedy(logits: list[float]) -> int:
    if not logits or any(math.isnan(x) for x in logits) or max(logits) in {-math.inf, math.inf}:
        raise ValueError("Invalid logits")
    # First maximum matches torch.argmax's tie-breaking convention.
    return max(range(len(logits)), key=logits.__getitem__)


@dataclass(frozen=True)
class Verification:
    tokens: Tokens
    accepted: int
    rejected: bool


def verify(candidates: Tokens, scores: Logits, eos: frozenset[int], delta=0.0) -> Verification:
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("Delta must be finite and nonnegative")
    if len(scores) != len(candidates) + 1:
        raise ValueError("Expected one causal row per candidate plus a bonus row")
    accepted = []
    for i, candidate in enumerate(candidates):
        row = scores[i]
        preferred = greedy(row)
        if candidate < 0 or candidate >= len(row):
            raise ValueError("Draft token outside the verifier vocabulary")
        matches = candidate == preferred
        if delta > 0 and candidate not in eos and preferred not in eos:
            matches = row[preferred] - row[candidate] <= delta
        if not matches:
            return Verification(tuple(accepted + [preferred]), len(accepted), True)
        accepted.append(candidate)
        if candidate in eos:
            return Verification(tuple(accepted), len(accepted), False)
    return Verification(tuple(accepted + [greedy(scores[-1])]), len(accepted), False)


@dataclass
class Generation:
    token_ids: Tokens
    latency_s: float
    ttft_s: float
    cap_hit: bool
    counters: dict
    stage_seconds: dict
    request_ids: tuple[str, ...] = ()
    ttft_source: str = "host_first_commit"


def generate(
    runtime: Runtime,
    experiment: Experiment,
    prefix: Tokens,
    schedule: Schedule,
    max_new_tokens: int,
) -> Generation:
    if not prefix or max_new_tokens < 1:
        raise ValueError("A nonempty prompt and positive generation cap are required")
    if experiment.mode in HEAD_MODES and runtime.head is None:
        raise ValueError("This mode needs a learned head adapter")
    if experiment.mode in REPLICA_MODES and runtime.replica is None:
        raise ValueError("This mode needs a replica adapter")
    primary = (
        runtime.replica if experiment.mode in {"replica_ar", "head_to_replica"} else runtime.target
    )
    if primary is None:
        raise ValueError("This mode needs a target adapter")
    eos = primary.eos_token_ids
    if runtime.replica is not None and runtime.replica.eos_token_ids != eos:
        raise ValueError("Target and replica must share tokenizer/EOS settings")
    stages = defaultdict(float)
    counters = defaultdict(int)
    output: Tokens = ()
    first_token = None

    def timed(stage, function, *args):
        runtime.synchronize()
        start = perf_counter()
        value = function(*args)
        runtime.synchronize()
        stages[stage] += perf_counter() - start
        return value

    def restore(history):
        for component in (runtime.target, runtime.replica, runtime.head):
            if component is not None:
                timed("state_restoration", component.restore, history)

    def checked(verifier, history, candidates, delta, stage):
        scores = timed(stage, verifier.score, history, candidates)
        decision = verify(candidates, scores, eos, delta)
        counters[f"{stage}_calls"] += 1
        counters[f"{stage}_proposed"] += len(candidates)
        counters[f"{stage}_accepted"] += decision.accepted
        counters[f"{stage}_rejections"] += int(decision.rejected)
        return decision.tokens

    def draft(history, verifier, width):
        candidates = tuple(timed("drafting", runtime.head.propose, history, verifier, width))
        if not candidates or len(candidates) > width:
            raise ValueError("Head must return between 1 and max_tokens candidates")
        for i, token in enumerate(candidates):
            if token in eos:
                return candidates[: i + 1]
        return candidates

    runtime.synchronize()
    start = perf_counter()
    restore(prefix)
    while len(output) < max_new_tokens:
        history = prefix + output
        remaining = max_new_tokens - len(output)
        mode = experiment.mode
        if mode in {"bf16_ar", "replica_ar"}:
            stage = "bf16_verification" if mode == "bf16_ar" else "replica_verification"
            extension = checked(primary, history, (), 0.0, stage)
        elif mode in {"direct", "head_to_replica"}:
            candidates = draft(history, primary, min(schedule.block_size, remaining))
            stage = "bf16_verification" if mode == "direct" else "replica_verification"
            extension = checked(primary, history, candidates, experiment.delta, stage)
        else:
            buffer: Tokens = ()
            rounds = 0
            cap = min(schedule.buffer_cap, remaining)
            fill_start = perf_counter()
            while len(buffer) < cap:
                inner_history = history + buffer
                width = min(schedule.block_size, cap - len(buffer))
                candidates = (
                    draft(inner_history, runtime.replica, width) if mode == "hierarchical" else ()
                )
                extension = checked(
                    runtime.replica, inner_history, candidates, 0.0, "replica_verification"
                )
                buffer += extension[: cap - len(buffer)]
                rounds += 1
                timed("state_restoration", runtime.replica.restore, history + buffer)
                if runtime.head is not None:
                    timed("state_restoration", runtime.head.restore, history + buffer)
                if buffer[-1] in eos or (schedule.round_budget and rounds >= schedule.round_budget):
                    break
            # Nested wall time: do not add buffer_fill to the disjoint stage totals.
            stages["buffer_fill"] += perf_counter() - fill_start
            counters["inner_rounds"] += rounds
            counters["buffer_tokens"] += len(buffer)
            extension = checked(
                runtime.target, history, buffer, experiment.delta, "bf16_verification"
            )
        extension = extension[:remaining]
        output += extension
        runtime.synchronize()
        if first_token is None:
            first_token = perf_counter() - start
        restore(prefix + output)
        if output[-1] in eos:
            break
    runtime.synchronize()
    return Generation(
        output,
        perf_counter() - start,
        first_token,
        len(output) == max_new_tokens and output[-1] not in eos,
        dict(counters),
        dict(stages),
    )
