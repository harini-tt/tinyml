"""The hierarchical cycle over two engines, with acceptance delegated to `steve.verification.verify`.

Inner engine (quantized replica, optionally with a DFlash drafter attached): one greedy
request from the committed prefix returns a buffer of up to K replica tokens. The whole
D -> Q loop runs inside the server; nothing but token IDs crosses the boundary.

Outer engine (BF16 target): one causal pass over prefix + buffer returns, per position,
BF16's best tokens and the logprob of the buffered token. logprob gaps equal logit gaps
(same normaliser per row), which is exactly what relaxed verification needs.

`verify_sparse` turns that sparse evidence into the small dense rows `steve.verification.verify`
expects, so exact/relaxed acceptance, EOS handling and tie-breaking stay in one place.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from time import perf_counter
from typing import Protocol

from steve.config import Experiment, Schedule
from steve.decoding import Generation
from steve.verification import Verification, verify
from steve.utils import Tokens

# Width of the per-position top list requested from the server. One entry is enough to
# learn the argmax; more are needed to notice a tie at the maximum, because top-k does
# not promise the lowest-id-first order that torch.argmax and steve.verification.greedy use.
TOP_K = 3


@dataclass(frozen=True)
class ScoreRow:
    """BF16 evidence at one position: its best tokens and the candidate's logprob."""

    top: tuple[tuple[int, float], ...]  # (token_id, logprob), at least the argmax.
    candidate_logprob: float | None = None  # None on the bonus row.


@dataclass(frozen=True)
class Score:
    rows: tuple[ScoreRow, ...]  # len(candidates) + 1, the last one is the bonus row.
    cached_tokens: int | None = None  # Prefix tokens served from the radix cache.
    server_seconds: float | None = None
    # Server-side phases in seconds (client.SERVER_TIMINGS); empty unless the server
    # runs with --enable-metrics.
    timing: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Fill:
    tokens: Tokens  # Greedy continuation, as returned (the caller applies cap/EOS).
    rounds: int = 0  # Draft->verify rounds (0 when the server ran plain AR).
    proposed: int = 0
    accepted: int = 0
    cached_tokens: int | None = None
    server_seconds: float | None = None
    first_token_s: float | None = None  # Only a streaming client can know this.
    timing: dict = field(default_factory=dict)  # As Score.timing.
    request_id: str | None = None


def _add_server_timing(stages, role: str, reply) -> None:
    """Sum the server's own phase timings into `server_<role>_<phase>` stages.

    Diagnostic and nested inside the client-side stages. Only present when the server
    reports phases (--enable-metrics), so default runs keep their stage keys.
    """
    if not reply.timing:
        return
    for phase, seconds in reply.timing.items():
        stages[f"server_{role}_{phase}"] += seconds
    if reply.server_seconds is not None:
        stages[f"server_{role}_e2e"] += reply.server_seconds


class Engine(Protocol):
    """What the cycle needs from a server; see client.py for the SGLang implementations."""

    def fill(self, prefix: Tokens, max_tokens: int, eos: frozenset[int]) -> Fill: ...

    def score(self, prefix: Tokens, candidates: Tokens, top_k: int = TOP_K) -> Score: ...


class TieAmbiguity(ValueError):
    """Every returned top entry ties at the maximum: the true argmax may be unseen."""


def verify_sparse(
    candidates: Tokens,
    rows: tuple[ScoreRow, ...],
    eos: frozenset[int],
    delta: float = 0.0,
    strict_ties: bool = False,
) -> tuple[Verification, int]:
    """Run `steve.verification.verify` on a per-call compact vocabulary.

    Only three kinds of token can influence the decision at a row: BF16's best tokens,
    the candidate, and EOS. They are renumbered in ascending token-id order (so "first
    maximum" still means "lowest token id", the torch.argmax convention) and every
    other vocabulary entry is represented by nothing at all: it is below the maximum by
    construction, so it can be neither preferred nor accepted.

    Returns the decision in real token ids plus the number of rows whose whole top list
    tied at the maximum (an unseen lower-id token could then be the true argmax).
    """
    if len(rows) != len(candidates) + 1:
        raise ValueError("Expected one causal row per candidate plus a bonus row")
    known = [value for row in rows for _, value in row.top]
    known += [row.candidate_logprob for row in rows if row.candidate_logprob is not None]
    if not known or any(not row.top for row in rows):
        raise ValueError("Every row needs at least its argmax")
    vocabulary = sorted({t for row in rows for t, _ in row.top} | set(candidates) | set(eos))
    index = {token: i for i, token in enumerate(vocabulary)}
    # Finite, and further below every real value than any delta could bridge.
    absent = min(known) - 1e30
    dense, ambiguous = [], 0
    for position, row in enumerate(rows):
        values = [absent] * len(vocabulary)
        for token, value in row.top:
            values[index[token]] = value
        best = max(value for _, value in row.top)
        if len(row.top) > 1 and all(value == best for _, value in row.top):
            ambiguous += 1
            if strict_ties:
                raise TieAmbiguity(f"Row {position}: all {len(row.top)} top entries tie")
        if position < len(candidates):
            candidate = candidates[position]
            in_top = dict(row.top).get(candidate)
            value = row.candidate_logprob if in_top is None else in_top
            if value is None:
                raise ValueError(f"Row {position}: no logprob for the candidate token")
            if value > best:
                raise ValueError(f"Row {position}: candidate scores above the reported top")
            values[index[candidate]] = value
        dense.append(values)
    decision = verify(
        tuple(index[token] for token in candidates),
        dense,
        frozenset(index[token] for token in eos),
        delta,
    )
    tokens = tuple(vocabulary[i] for i in decision.tokens)
    return Verification(tokens, decision.accepted, decision.rejected), ambiguous


def truncate(tokens: Tokens, cap: int, eos: frozenset[int]) -> Tokens:
    """At most `cap` tokens, ending at the first EOS (inclusive)."""
    tokens = tuple(tokens[:cap])
    for i, token in enumerate(tokens):
        if token in eos:
            return tokens[: i + 1]
    return tokens


def adaptive_cap(accepted: int, rejections: int, low: int, high: int) -> int:
    """Buffer size close to the run of replica tokens BF16 is expected to accept.

    If BF16 agrees with a replica token with probability p, the accepted run averages
    about 1 / (1 - p) tokens. Filling far past that is work a rejection throws away;
    stopping far short of it pays the fixed cost of a BF16 pass too often. The estimate
    is the request's own tokens accepted per rejection, seeded with one rejection in
    `low` tokens, and the buffer is twice that: one rejection in a request that mostly
    agrees should not halve its buffer (measured: sizing to exactly the accepted run
    cost 5% against a fixed 64-token buffer on math and code). Until BF16 rejects
    something there is no rate to estimate, so the buffer quadruples instead: a request
    that never disagrees reaches a 64-token buffer in its second cycle.
    """
    if rejections == 0:
        return max(low, min(high, low + 3 * accepted))
    return max(low, min(high, 2 * (low + accepted) // (1 + rejections)))


@dataclass
class Trace:
    """Optional per-cycle record for debugging and for the on-GPU acceptance study."""

    cycles: list = field(default_factory=list)


def generate(
    target: Engine | None,
    inner: Engine | None,
    experiment: Experiment,
    prefix: Tokens,
    schedule: Schedule,
    max_new_tokens: int,
    eos: frozenset[int],
    *,
    top_k: int = TOP_K,
    strict_ties: bool = False,
    trace: Trace | None = None,
    max_seq_len: int | None = None,
    adaptive_min: int | None = None,
    hierarchy_worker: bool = False,
) -> Generation:
    """Device-resident counterpart of `decoding.generate` for the SGLang engines.

    `inner` is whatever produces the continuation that gets committed or buffered:
      bf16_ar            target itself (plain AR; pass inner=target)
      replica_ar         replica server without a drafter
      head_to_replica    replica + DFlash server (replica tokens are committed as-is)
      direct             BF16 + DFlash server (exact in-server verification only)
      replica_to_target  replica server; BF16 verifies the buffer
      hierarchical       replica + DFlash server; BF16 verifies the buffer
    Stage timers are wall time around each request. The inner request is opaque, so
    drafting and replica verification cannot be separated from outside the server: the
    whole inner request is booked under `replica_verification` (and mirrored in the
    nested `buffer_fill`); `drafting` stays 0 and `state_restoration` is 0 because
    rollback is a radix-cache prefix hit inside the next request.
    """
    if not prefix or max_new_tokens < 1:
        raise ValueError("A nonempty prompt and positive generation cap are required")
    if max_seq_len is not None:
        if len(prefix) >= max_seq_len:
            raise ValueError("Prompt leaves no output space within max_seq_len")
        max_new_tokens = min(max_new_tokens, max_seq_len - len(prefix))
    if schedule.round_budget is not None:
        raise NotImplementedError(
            "SGLang has no per-request limit on speculative rounds, so round-budget "
            "schedules cannot be reproduced exactly; use fixed buffer caps."
        )
    mode = experiment.mode
    outer = mode in {"hierarchical", "replica_to_target"}
    if inner is None or (outer and target is None):
        raise ValueError(f"Mode {mode} is missing an engine")
    if experiment.delta and not outer:
        raise NotImplementedError(
            "Relaxed acceptance is implemented in the outer BF16 pass only; SGLang's "
            "in-server DFlash verification is exact greedy."
        )
    inner_stage = "bf16_verification" if mode in {"bf16_ar", "direct"} else "replica_verification"
    if hierarchy_worker:
        inner_stage = "hierarchy_request"
    stages, counters = defaultdict(float), defaultdict(int)
    output: Tokens = ()
    first_token = None
    request_ids = []
    ttft_source = "host_first_commit" if outer else "nonstreaming_response"
    start = perf_counter()
    while len(output) < max_new_tokens:
        history = prefix + output
        remaining = max_new_tokens - len(output)
        cap = remaining
        if outer:
            cap = schedule.buffer_cap
            if adaptive_min is not None:
                cap = adaptive_cap(
                    counters["bf16_verification_accepted"],
                    counters["bf16_verification_rejections"],
                    min(adaptive_min, cap),
                    cap,
                )
            cap = min(cap, remaining)
        if outer and max_seq_len is not None:
            # score() generates one bonus/correction token after its input. Reserve
            # that slot; at the final position score the prefix with no candidates.
            cap = min(cap, max_seq_len - len(history) - 1)
        fill_began = perf_counter()
        filled = inner.fill(history, cap, eos) if cap else Fill(())
        elapsed = perf_counter() - fill_began
        if filled.request_id is not None:
            request_ids.append(filled.request_id)
        buffer = truncate(filled.tokens, cap, eos)
        if cap and not buffer:
            raise RuntimeError("Inner engine returned no tokens")
        stages[inner_stage] += elapsed
        # With a drafter the server reports its own rounds; without one each token is
        # one verifier call with nothing proposed, as in the reference loop.
        if hierarchy_worker:
            # One scheduler step publishes an entire BF16-checked buffer. SGLang
            # charges a fixed DFlash block per step and reports committed length
            # beyond one token. Neither count measures the inner replica's acceptance.
            counters["hierarchy_outer_checks"] += filled.rounds
            counters["scheduler_nominal_draft_slots"] += filled.proposed
            counters["scheduler_nonbonus_tokens"] += filled.accepted
        else:
            counters[f"{inner_stage}_calls"] += filled.rounds or len(buffer)
            counters[f"{inner_stage}_proposed"] += filled.proposed
            counters[f"{inner_stage}_accepted"] += filled.accepted
        counters["inner_requests"] += int(cap > 0)
        _add_server_timing(stages, "inner", filled)
        if filled.cached_tokens is not None:
            # Prompt positions the server had to (re)compute: 1 when rollback is free,
            # more when recurrent state resumes from an earlier checkpoint (Qwen3.5).
            counters["inner_recomputed_positions"] += len(history) - filled.cached_tokens
        if not outer:
            extension = buffer
        else:
            stages["buffer_fill"] += elapsed  # Nested, like the reference loop.
            if not hierarchy_worker:
                counters["inner_rounds"] += filled.rounds or len(buffer)
            counters["buffer_tokens"] += len(buffer)
            began = perf_counter()
            scored = target.score(history, buffer, top_k)
            stages["bf16_verification"] += perf_counter() - began
            _add_server_timing(stages, "bf16", scored)
            decision, ambiguous = verify_sparse(
                buffer, scored.rows, eos, experiment.delta, strict_ties
            )
            counters["bf16_verification_calls"] += 1
            counters["bf16_verification_proposed"] += len(buffer)
            counters["bf16_verification_accepted"] += decision.accepted
            counters["bf16_verification_rejections"] += int(decision.rejected)
            counters["bf16_tie_ambiguous_rows"] += ambiguous
            if scored.cached_tokens is not None:
                # len(buffer) + 1 when the committed prefix is fully reused.
                counters["bf16_forward_positions"] += (
                    len(history) + len(buffer) - scored.cached_tokens
                )
            extension = decision.tokens
            if trace is not None:
                trace.cycles.append(
                    {
                        "buffer": buffer,
                        "accepted": decision.accepted,
                        "rejected": decision.rejected,
                        "committed": extension[:remaining],
                    }
                )
        if first_token is None:
            # A single non-streaming request hides when its first token arrived; a
            # client that can observe it reports first_token_s. Otherwise TTFT is the
            # end of the first request/cycle (the first moment a token is committed).
            first_token = perf_counter() - start
            if not outer and filled.first_token_s is not None:
                first_token = fill_began - start + filled.first_token_s
                ttft_source = "server_first_token_latency"
        output += extension[:remaining]
        if output[-1] in eos:
            break
    return Generation(
        output,
        perf_counter() - start,
        first_token,
        len(output) == max_new_tokens and output[-1] not in eos,
        dict(counters),
        dict(stages),
        tuple(request_ids),
        ttft_source,
    )
