"""Causal verifier contract and exact or relaxed token acceptance."""

import math
from dataclasses import dataclass
from typing import Any, Protocol

from steve.utils import Logits, Tokens


class Verifier(Protocol):
    eos_token_ids: frozenset[int]

    def score(self, prefix: Tokens, candidates: Tokens) -> Logits:
        """Return len(candidates)+1 causal rows, including the full-match bonus row.

        Row i predicts the next token at prefix + candidates[:i]. A production
        backend must obtain these in one causal verification pass.
        """
        ...

    def features(self, prefix: Tokens) -> Any:
        """Return fresh model-specific features for the learned draft adapter."""
        ...

    def restore(self, prefix: Tokens) -> None:
        """Restore ALL state to this prefix, including KV, recurrent and convolutional state.

        This can roll back to a divergent branch and include a correction/bonus
        token not previously consumed. A KV-only crop is insufficient for Qwen3.5.
        """
        ...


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
