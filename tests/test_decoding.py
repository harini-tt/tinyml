"""Regression checks for the experiment scaffold."""

import pytest

from steve.config import Experiment, Schedule
from steve.decoding import generate
from steve.verification import verify
from steve.drafter import ToyHead
from steve.models import ToyRuntime, ToyVerifier, toy_runtime


class StatefulVerifier(ToyVerifier):
    def score(self, prefix, candidates):
        assert prefix == self.restored_prefix, "Cache was not restored to the actual branch"
        scores = super().score(prefix, candidates)
        self.restored_prefix = prefix + candidates
        return scores


@pytest.mark.parametrize("mode", ["direct", "hierarchical", "replica_to_target"])
@pytest.mark.parametrize(
    "schedule", [Schedule(1, 1), Schedule(4, 8), Schedule(8, 16, 1), Schedule(16, 64, 4)]
)
@pytest.mark.parametrize("cap", [1, 17, 64])
def test_exact_decoding_matches_bf16_and_restores_all_state(mode, schedule, cap):
    target = StatefulVerifier()
    replica = StatefulVerifier(2) if mode != "direct" else None
    head = ToyHead(2) if mode != "replica_to_target" else None
    runtime = ToyRuntime(target=target, replica=replica, head=head)
    experiment = Experiment("toy", mode, "int1" if head else None, "int1" if replica else None)
    prefix = (1, 3)
    expected = generate(
        ToyRuntime(target=ToyVerifier()), Experiment("toy", "bf16_ar"), prefix, schedule, cap
    )
    actual = generate(runtime, experiment, prefix, schedule, cap)
    assert actual.token_ids == expected.token_ids
    assert actual.cap_hit == expected.cap_hit
    for component in (target, replica, head):
        if component is not None:
            assert component.restored_prefix == prefix + actual.token_ids


def test_inner_engine_reproduces_replica():
    experiment = Experiment("toy", "head_to_replica", "int1", "int2")
    runtime = toy_runtime(experiment, {})
    actual = generate(runtime, experiment, (1, 2), Schedule(), 64)
    expected = generate(
        runtime, Experiment("toy", "replica_ar", replica_precision="int2"), (1, 2), Schedule(), 64
    )
    assert actual.token_ids == expected.token_ids


def test_round_budget_flushes_early():
    experiment = Experiment("toy", "hierarchical", "int1", "int1")
    result = generate(toy_runtime(experiment, {}), experiment, (1, 2), Schedule(4, 64, 1), 20)
    assert result.counters["inner_rounds"] == result.counters["bf16_verification_calls"]


def test_relaxed_uses_actual_accepted_history():
    experiment = Experiment("toy", "hierarchical", "int1", "int1", delta=0.25)
    runtime = toy_runtime(experiment, {})
    result = generate(runtime, experiment, (1, 2), Schedule(4, 16), 64)
    history = (1, 2)
    for token in result.token_ids:
        scores = runtime.target.next_logits(history)
        preferred = max(range(len(scores)), key=scores.__getitem__)
        if token == 0 or preferred == 0:
            assert token == preferred
        else:
            assert max(scores) - scores[token] <= 0.25 + 1e-9
        history += (token,)


def test_exact_ties_use_bf16_argmax_and_reject_suffix():
    result = verify((2, 1), [[-1, 1, 1], [0, 2, 0], [0, 2, 0]], frozenset({0}))
    assert result.tokens == (1,)
    assert result.accepted == 0
    assert result.rejected


def test_relaxed_gap_and_full_match_bonus():
    scores = [[-5, 1, 0.8], [-5, 0, 1]]
    assert verify((2,), scores, frozenset({0}), 0.25).tokens == (2, 2)
    assert verify((2,), scores, frozenset({0}), 0.1).tokens == (1,)


@pytest.mark.parametrize(
    "candidate,scores,expected",
    [
        (0, [[0.9, 1], [2, 0]], (1,)),  # Draft EOS cannot override non-EOS target.
        (1, [[1, 0.9], [0, 2]], (0,)),  # Target EOS cannot be postponed.
        (0, [[1, 0], [0, 2]], (0,)),  # Accepted EOS gets no bonus.
    ],
)
def test_relaxed_eos_is_still_exact(candidate, scores, expected):
    assert verify((candidate,), scores, frozenset({0}), 10).tokens == expected


def test_bad_causal_alignment_is_rejected():
    with pytest.raises(ValueError, match="bonus row"):
        verify((1,), [[0, 1]], frozenset({0}))
