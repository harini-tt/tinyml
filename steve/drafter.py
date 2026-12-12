"""Draft adapter contract and deterministic synthetic drafter."""

from typing import Protocol

from steve.utils import Tokens
from steve.verification import Verifier, greedy


class DraftHead(Protocol):
    def propose(self, prefix: Tokens, verifier: Verifier, max_tokens: int) -> Tokens:
        """Use the supplied verifier's features, never stale features from another branch."""
        ...

    def restore(self, prefix: Tokens) -> None: ...


class ToyHead:
    def __init__(self, error_period=4):
        self.error_period = error_period
        self.restored_prefix = ()

    def propose(self, prefix, verifier, max_tokens):
        proposed = ()
        for i in range(max_tokens):
            token = greedy(verifier.features(prefix + proposed))
            if token and (len(prefix) + i) % self.error_period == 0:
                token = 1 + token % 6
            proposed += (token,)
            if token in verifier.eos_token_ids:
                break
        return proposed

    def restore(self, prefix):
        self.restored_prefix = prefix
