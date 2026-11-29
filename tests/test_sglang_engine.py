"""CPU-only checks for the SGLang engine: no GPU, no network, no sglang import."""

import json
import math
import struct

import pytest

from config import Experiment, Schedule
from decoding import generate as reference_generate
from models import ToyRuntime, ToyVerifier
from sglang_engine import buffer, client, cycle, host, launch, prepare, profile, runtime, support

EOS = ToyVerifier.eos_token_ids


def log_softmax(logits):
    peak = max(logits)
    normaliser = peak + math.log(sum(math.exp(x - peak) for x in logits))
    return [x - normaliser for x in logits]


class FakeServer:
    """A scripted SGLang stand-in built on the toy logits.

    score() answers like the BF16 server: top-k (token, logprob) per position plus the
    candidate's logprob, never full rows. fill() answers like the inner server: the
    greedy continuation of its own (possibly perturbed) model, optionally overshooting
    the request the way a speculative step can.
    """

    def __init__(self, perturbation=0, block=0, overshoot=0, keep_eos=True):
        self.model = ToyVerifier(perturbation)
        self.block, self.overshoot, self.keep_eos = block, overshoot, keep_eos
        self.fills, self.scores = [], []

    def fill(self, prefix, max_tokens, eos):
        self.fills.append((prefix, max_tokens))
        tokens = ()
        while len(tokens) < max_tokens + self.overshoot:
            logits = self.model.next_logits(prefix + tokens)
            token = max(range(len(logits)), key=logits.__getitem__)
            if token in eos and not self.keep_eos:
                break
            tokens += (token,)
            if token in eos:
                break
        rounds = math.ceil(len(tokens) / self.block) if self.block else 0
        return cycle.Fill(tokens, rounds, rounds * max(self.block - 1, 0), len(tokens) - rounds)

    def score(self, prefix, candidates, top_k=cycle.TOP_K):
        self.scores.append((prefix, candidates))
        rows = []
        for i in range(len(candidates) + 1):
            logprobs = log_softmax(self.model.next_logits(prefix + candidates[:i]))
            # Deliberately NOT lowest-id-first among ties, like torch.topk.
            order = sorted(range(len(logprobs)), key=lambda t: (-logprobs[t], -t))[:top_k]
            top = tuple((t, logprobs[t]) for t in order)
            rows.append(
                cycle.ScoreRow(top, logprobs[candidates[i]] if i < len(candidates) else None)
            )
        return cycle.Score(tuple(rows))


def bf16_reference(prefix, cap):
    runtime = ToyRuntime(target=ToyVerifier())
    return reference_generate(runtime, Experiment("toy", "bf16_ar"), prefix, Schedule(), cap)


@pytest.mark.parametrize("mode", ["hierarchical", "replica_to_target"])
@pytest.mark.parametrize("buffer_cap", [1, 3, 8, 32, 64])
@pytest.mark.parametrize("cap", [1, 17, 64])
@pytest.mark.parametrize("perturbation", [1, 2, 7])
def test_exact_cycle_reproduces_bf16_greedy(mode, buffer_cap, cap, perturbation):
    head = "bf16" if mode == "hierarchical" else None
    experiment = Experiment("toy", mode, head, "nvfp4")
    prefix = (1, 3)
    inner = FakeServer(perturbation, block=4 if head else 0)
    result = cycle.generate(
        FakeServer(), inner, experiment, prefix, Schedule(4, buffer_cap), cap, EOS
    )
    expected = bf16_reference(prefix, cap)
    assert result.token_ids == expected.token_ids
    assert result.cap_hit == expected.cap_hit
    assert result.counters["bf16_verification_calls"] == result.counters["inner_requests"]
    assert result.counters["buffer_tokens"] == result.counters["bf16_verification_proposed"]
    assert all(max_tokens <= buffer_cap for _, max_tokens in inner.fills)
    assert 0 < result.ttft_s <= result.latency_s


def test_gemm_bench_reports_time_and_weight_read_rate():
    from sglang_engine import gemm_bench

    # 20 GB of weights read in 5 ms is 4,000 GB/s.
    assert gemm_bench.rate(0.005, 20 * 10**9) == {"ms": 5.0, "gb_per_s": 4000.0}
    # NVFP4 kernels need dimensions divisible by 32, and the block scales by 16.
    for shapes in gemm_bench.SHAPES.values():
        assert all(out % 32 == 0 and inp % 32 == 0 for _, out, inp in shapes)


def test_folding_a_tall_weight_gives_the_same_product():
    torch = pytest.importorskip("torch")
    from sglang_engine import gemm_bench

    # A plain float matrix stands in for the packed one: two "weights per byte" and one
    # scale per 16 inputs are only layouts here, so K/2 columns and K/16 scale columns.
    rows, n, k, parts = 3, 4, 96, 3
    weight = torch.randn(n, k)
    x = torch.randn(rows, k)
    expected = x @ weight.T
    pairs = weight.view(n, k // 2, 2)  # [N, K/2] "bytes", each holding two neighbours
    scales = torch.arange(n * (k // 16), dtype=torch.float32).view(n, k // 16)
    folded_pairs, folded_scales = gemm_bench.fold_tall(pairs[..., 0], scales, parts)
    assert folded_pairs.shape == (n * parts, k // 2 // parts)
    assert folded_scales.shape == (n * parts, k // 16 // parts)
    # Row block c of the folded weight is column block c of the original.
    assert torch.equal(folded_pairs[n : 2 * n], pairs[:, k // 2 // parts : 2 * k // 2 // parts, 0])
    assert torch.equal(folded_scales[:n], scales[:, : k // 16 // parts])
    # The same fold on the real values, multiplied block against block, then unfolded.
    folded_weight = weight.view(n, parts, k // parts).permute(1, 0, 2).reshape(parts * n, k // parts)
    out = gemm_bench.fold_rows(x, parts) @ folded_weight.T
    assert torch.allclose(gemm_bench.unfold(torch, out, rows, parts), expected, atol=1e-4)


def test_divergence_report_separates_near_ties_from_clear_disagreements():
    from sglang_engine import divergence

    def row(mode, prompt, tokens, status="ok"):
        return {"status": status, "prompt_id": prompt, "token_ids": tokens,
                "experiment_id": f"toy/{mode}", "trial": {"experiment": {"mode": mode}}}

    rows = [
        row("bf16_ar", "a", [1, 2, 3]), row("bf16_ar", "b", [1, 2, 3]),
        row("bf16_ar", "c", [1, 2, 3]), row("bf16_ar", "d", [1, 2, 3]),
        row("hierarchical", "a", [1, 2, 3]),        # identical
        row("hierarchical", "a", [9, 9, 9]),        # a later repetition is ignored
        row("hierarchical", "b", [1, 7, 3]),        # differs at index 1
        row("hierarchical", "c", [1, 2]),           # one is a prefix of the other
        row("hierarchical", "d", [5, 2, 3]),        # differs at index 0
        row("hierarchical", "e", [1], status="error"),
    ]
    entries = divergence.divergences(rows)
    assert [(e["prompt_id"], e["index"]) for e in entries] == [("a", None), ("b", 1), ("c", 2), ("d", 0)]
    assert entries[1]["history"] == (1,) and entries[1]["token"] == 7 and entries[1]["bf16"] == 2
    assert "token" not in entries[2]
    entries[1]["gap"], entries[3]["gap"] = 0.01, 2.5  # What the BF16 server would report.
    assert divergence.summarize(entries) == {
        "toy/hierarchical": {"prompts": 4, "identical": 1, "near_tie": 1, "clear": 1,
                             "length_only": 1, "gaps": [0.01, 2.5]}
    }


def test_adaptive_buffer_tracks_the_accepted_run():
    # Starts at the minimum and quadruples while BF16 accepts everything.
    assert cycle.adaptive_cap(0, 0, 16, 64) == 16
    assert cycle.adaptive_cap(16, 0, 16, 64) == 64
    assert cycle.adaptive_cap(16, 0, 16, 128) == 64
    assert cycle.adaptive_cap(80, 0, 16, 128) == 128
    assert cycle.adaptive_cap(4000, 0, 16, 64) == 64  # Never past the schedule's cap.
    # After the first rejection: twice the tokens accepted per rejection.
    assert cycle.adaptive_cap(40, 1, 16, 64) == 56
    assert cycle.adaptive_cap(60, 1, 16, 64) == 64  # One late rejection changes nothing.
    # About 13 tokens per rejection: a small buffer.
    assert cycle.adaptive_cap(130, 10, 16, 64) == 26
    assert cycle.adaptive_cap(50, 10, 16, 64) == 16  # Never below the minimum.
    # About 40 tokens per rejection: capped by the schedule.
    assert cycle.adaptive_cap(400, 10, 16, 64) == 64
    assert cycle.adaptive_cap(400, 10, 16, 128) == 75


@pytest.mark.parametrize("perturbation", [1, 2, 7])
@pytest.mark.parametrize("cap", [1, 17, 64])
def test_adaptive_buffer_is_still_exact_and_stays_within_bounds(perturbation, cap):
    experiment = Experiment("toy", "hierarchical", "bf16", "nvfp4")
    prefix = (1, 3)
    inner = FakeServer(perturbation, block=4)
    result = cycle.generate(
        FakeServer(), inner, experiment, prefix, Schedule(4, 32), cap, EOS, adaptive_min=4
    )
    assert result.token_ids == bf16_reference(prefix, cap).token_ids
    sizes = [max_tokens for _, max_tokens in inner.fills]
    assert sizes[0] == min(4, cap) and all(size <= 32 for size in sizes)
    # Without the option every buffer is the schedule's cap.
    fixed = FakeServer(perturbation, block=4)
    cycle.generate(FakeServer(), fixed, experiment, prefix, Schedule(4, 32), cap, EOS)
    assert fixed.fills[0][1] == min(32, cap)


@pytest.mark.parametrize("remaining", [1, 2, 5, 17])
@pytest.mark.parametrize("perturbation", [0, 5])
def test_outer_verification_reserves_space_for_bonus_at_context_limit(remaining, perturbation):
    prefix = (1, 3)
    limit = len(prefix) + remaining
    experiment = Experiment("toy", "hierarchical", "int4", "nvfp4")
    target, inner = FakeServer(), FakeServer(perturbation, block=4)
    result = cycle.generate(
        target, inner, experiment, prefix, Schedule(4, 8), 64, EOS, max_seq_len=limit
    )
    expected = bf16_reference(prefix, remaining)
    assert result.token_ids == expected.token_ids
    assert result.cap_hit == expected.cap_hit
    assert len(prefix) + len(result.token_ids) <= limit
    assert all(0 < count <= limit - len(history) for history, count in inner.fills)
    assert all(len(history) + len(buffer) + 1 <= limit for history, buffer in target.scores)
    if remaining == 1:
        assert inner.fills == []
        assert target.scores == [(prefix, ())]
        assert result.counters["inner_requests"] == 0


@pytest.mark.parametrize("mode", ["bf16_ar", "direct", "replica_ar", "head_to_replica"])
def test_in_server_generation_respects_context_limit(mode):
    experiment = Experiment(
        "toy", mode,
        "bf16" if mode in {"direct", "head_to_replica"} else None,
        "nvfp4" if mode in {"replica_ar", "head_to_replica"} else None,
    )
    inner = FakeServer()
    result = cycle.generate(None, inner, experiment, (1, 3), Schedule(), 64, EOS, max_seq_len=4)
    assert result.token_ids == bf16_reference((1, 3), 2).token_ids
    assert inner.fills == [((1, 3), 2)]


@pytest.mark.parametrize("delta", [0.0, 0.1, 0.25, 0.5])
@pytest.mark.parametrize("buffer_cap", [4, 16])
def test_cycle_matches_reference_loop_exact_and_relaxed(delta, buffer_cap):
    # Without a head the reference loop buffers the replica's greedy continuation one
    # token per round, which is exactly what one inner request returns.
    experiment = Experiment("toy", "replica_to_target", None, "int4", delta)
    prefix, schedule = (1, 2), Schedule(1, buffer_cap)
    toy = ToyRuntime(target=ToyVerifier(), replica=ToyVerifier(5))
    expected = reference_generate(toy, experiment, prefix, schedule, 64)
    result = cycle.generate(FakeServer(), FakeServer(5), experiment, prefix, schedule, 64, EOS)
    assert result.token_ids == expected.token_ids
    for key in ("calls", "proposed", "accepted", "rejections"):
        name = f"bf16_verification_{key}"
        assert result.counters[name] == expected.counters[name]
    assert result.counters["buffer_tokens"] == expected.counters["buffer_tokens"]


def test_relaxed_accepts_more_than_exact_but_never_relaxes_eos():
    experiment = Experiment("toy", "replica_to_target", None, "nvfp4")
    exact = cycle.generate(FakeServer(), FakeServer(2), experiment, (1, 2), Schedule(4, 8), 64, EOS)
    relaxed_experiment = Experiment("toy", "replica_to_target", None, "nvfp4", 0.25)
    relaxed = cycle.generate(
        FakeServer(), FakeServer(2), relaxed_experiment, (1, 2), Schedule(4, 8), 64, EOS
    )
    trace = cycle.Trace()
    cycle.generate(
        FakeServer(), FakeServer(2), experiment, (1, 2), Schedule(4, 8), 64, EOS, trace=trace
    )
    assert sum(len(c["committed"]) for c in trace.cycles) == len(exact.token_ids)
    assert any(c["rejected"] and c["accepted"] < len(c["buffer"]) for c in trace.cycles)
    assert relaxed.counters["bf16_verification_rejections"] == 0
    assert exact.counters["bf16_verification_rejections"] > 0
    assert relaxed.token_ids != exact.token_ids
    # Same stopping point: BF16 decides EOS in both directions at any delta.
    assert relaxed.token_ids[-1] in EOS and len(relaxed.token_ids) == len(exact.token_ids)


def test_rejection_at_position_zero_commits_only_the_correction():
    # Row 0 prefers token 4; the buffer starts with 2, so nothing is accepted.
    rows = (
        cycle.ScoreRow(((4, -0.1), (2, -2.5)), -2.5),
        cycle.ScoreRow(((5, -0.1),), -9.0),
        cycle.ScoreRow(((6, -0.1),)),
    )
    decision, ambiguous = cycle.verify_sparse((2, 3), rows, EOS)
    assert (decision.tokens, decision.accepted, decision.rejected) == ((4,), 0, True)
    assert ambiguous == 0


def test_full_acceptance_appends_the_bonus_token():
    rows = (
        cycle.ScoreRow(((2, -0.1),), -0.1),
        cycle.ScoreRow(((3, -0.2),), -0.2),
        cycle.ScoreRow(((6, -0.3),)),
    )
    decision, _ = cycle.verify_sparse((2, 3), rows, EOS)
    assert (decision.tokens, decision.accepted, decision.rejected) == ((2, 3, 6), 2, False)


def test_relaxed_gap_uses_logprob_differences_and_respects_eos():
    near = (cycle.ScoreRow(((4, -0.50), (2, -0.70)), -0.70), cycle.ScoreRow(((6, -0.1),)))
    assert cycle.verify_sparse((2,), near, EOS, 0.25)[0].tokens == (2, 6)
    assert cycle.verify_sparse((2,), near, EOS, 0.10)[0].tokens == (4,)
    # Candidate not in the top list at all: its own logprob still decides.
    far = (cycle.ScoreRow(((4, -0.50), (5, -0.60)), -0.70), cycle.ScoreRow(((6, -0.1),)))
    assert cycle.verify_sparse((2,), far, EOS, 0.25)[0].tokens == (2, 6)
    # BF16 prefers EOS: a close non-EOS candidate is still rejected.
    wants_eos = (cycle.ScoreRow(((0, -0.50), (2, -0.51)), -0.51), cycle.ScoreRow(((6, -0.1),)))
    assert cycle.verify_sparse((2,), wants_eos, EOS, 0.5)[0].tokens == (0,)
    # Candidate is EOS but BF16 prefers something else: rejected at any delta.
    drafts_eos = (cycle.ScoreRow(((4, -0.50), (0, -0.51)), -0.51), cycle.ScoreRow(((6, -0.1),)))
    assert cycle.verify_sparse((0,), drafts_eos, EOS, 0.5)[0].tokens == (4,)
    # Accepted EOS ends the block without a bonus token.
    eos_ok = (cycle.ScoreRow(((0, -0.1),), -0.1), cycle.ScoreRow(((6, -0.1),)))
    assert cycle.verify_sparse((0,), eos_ok, EOS)[0].tokens == (0,)


def test_ties_break_towards_the_lowest_token_id_like_argmax():
    # top-k order is arbitrary among ties; the lower id (3) must win, as torch.argmax.
    rows = (cycle.ScoreRow(((5, -0.7), (3, -0.7), (1, -3.0)), -0.7), cycle.ScoreRow(((6, -0.1),)))
    assert cycle.verify_sparse((5,), rows, EOS)[0].tokens == (3,)
    assert cycle.verify_sparse((3,), rows, EOS)[0].tokens == (3, 6)
    all_tied = (cycle.ScoreRow(((5, -0.7), (3, -0.7)), -0.7), cycle.ScoreRow(((6, -0.1),)))
    assert cycle.verify_sparse((3,), all_tied, EOS)[1] == 1
    with pytest.raises(cycle.TieAmbiguity):
        cycle.verify_sparse((3,), all_tied, EOS, strict_ties=True)


def test_malformed_scores_are_rejected():
    row = cycle.ScoreRow(((4, -0.5),), -0.7)
    with pytest.raises(ValueError):
        cycle.verify_sparse((2,), (row,), EOS)  # Missing bonus row.
    with pytest.raises(ValueError):
        cycle.verify_sparse((2,), (cycle.ScoreRow(((4, -0.5),)), row), EOS)  # No candidate value.
    with pytest.raises(ValueError):
        cycle.verify_sparse((2,), (cycle.ScoreRow(((4, -0.5),), -0.1), row), EOS)  # Above top.


def test_cap_and_overshoot_handling():
    # A speculative step may return more than requested; the cycle must still cap the
    # buffer, the output and stop at the first EOS.
    experiment = Experiment("toy", "hierarchical", "bf16", "nvfp4")
    inner, target = FakeServer(7, block=4, overshoot=3), FakeServer()
    result = cycle.generate(target, inner, experiment, (1, 3), Schedule(4, 8), 13, EOS)
    assert len(result.token_ids) == 13 and result.cap_hit
    # BF16 never sees more than the cap, and no request asks for more than is left.
    assert all(len(candidates) <= 8 for _, candidates in target.scores)
    assert all(asked <= min(8, 13 - (len(prefix) - 2)) for prefix, asked in inner.fills)
    assert result.counters["buffer_tokens"] == sum(len(c) for _, c in target.scores)
    assert result.token_ids == bf16_reference((1, 3), 13).token_ids

    class RunsPastEos(FakeServer):
        def fill(self, prefix, max_tokens, eos):
            filled = super().fill(prefix, max_tokens, eos)
            return cycle.Fill(filled.tokens + (3, 3) if filled.tokens[-1] in eos else filled.tokens)

    past = cycle.generate(
        FakeServer(), RunsPastEos(), Experiment("toy", "replica_to_target", None, "nvfp4"),
        (1, 3), Schedule(1, 64), 64, EOS,
    )  # fmt: skip
    assert past.token_ids == bf16_reference((1, 3), 64).token_ids and past.token_ids[-1] in EOS
    assert cycle.truncate((1, 2, 0, 4), 8, EOS) == (1, 2, 0)
    assert cycle.truncate((1, 2, 3, 4), 2, EOS) == (1, 2)
    # The last cycle asks for no more than what is left of the generation cap.
    assert inner.fills[-1][1] <= 8 and sum(1 for _ in inner.fills) >= 2


def test_single_engine_modes_and_unsupported_requests():
    replica = FakeServer(4, block=8)
    experiment = Experiment("toy", "head_to_replica", "int4", "nvfp4")
    result = cycle.generate(None, replica, experiment, (1, 2), Schedule(8), 64, EOS)
    toy = ToyRuntime(target=ToyVerifier(), replica=ToyVerifier(4))
    expected = reference_generate(
        toy, Experiment("toy", "replica_ar", replica_precision="nvfp4"), (1, 2), Schedule(), 64
    )
    assert result.token_ids == expected.token_ids
    assert len(replica.fills) == 1 and "bf16_verification_calls" not in result.counters
    assert result.stage_seconds.keys() == {"replica_verification"}
    baseline = cycle.generate(
        None, FakeServer(), Experiment("toy", "bf16_ar"), (1, 2), Schedule(), 64, EOS
    )
    assert baseline.token_ids == bf16_reference((1, 2), 64).token_ids
    assert baseline.counters["bf16_verification_calls"] == len(baseline.token_ids)
    with pytest.raises(NotImplementedError, match="round"):
        cycle.generate(
            FakeServer(),
            replica,
            Experiment("toy", "hierarchical", "bf16", "nvfp4"),
            (1, 2),
            Schedule(4, 64, 2),
            8,
            EOS,
        )
    with pytest.raises(NotImplementedError, match="Relaxed"):
        cycle.generate(
            None,
            replica,
            Experiment("toy", "direct", "bf16", delta=0.1),
            (1, 2),
            Schedule(),
            8,
            EOS,
        )
    with pytest.raises(RuntimeError):
        cycle.generate(
            None,
            FakeServer(keep_eos=False),
            Experiment("toy", "bf16_ar"),
            (1,) * 30,
            Schedule(),
            8,
            EOS,
        )


# --- Buffer sizing ----------------------------------------------------------------------


def points(curve):
    return buffer.aggregate(curve.items())


def test_aggregate_takes_the_median_per_width():
    result = buffer.aggregate([(8, 3.0), (4, 1.0), (8, 1.0), (8, 2.0)])
    assert [(p.width, p.latency_s, p.samples) for p in result] == [(4, 1.0, 1), (8, 2.0, 3)]
    assert result[1].spread_s == 2.0
    with pytest.raises(ValueError):
        buffer.aggregate([])
    with pytest.raises(ValueError):
        buffer.aggregate([(4, 0.0)])


def test_select_width_stops_at_the_step_and_ignores_later_dips():
    flat_then_step = points({1: 5.0, 2: 5.0, 4: 5.1, 8: 5.2, 16: 5.3, 32: 5.45, 64: 7.5})
    assert buffer.select_width(flat_then_step, 0.10) == 32
    assert buffer.select_width(flat_then_step, 0.05) == 8
    assert buffer.select_width(flat_then_step, 0.0) == 2  # Exact ties only.
    assert buffer.select_width(flat_then_step, 1.0) == 64
    # A dip after the step (other kernel path, noise) must not extend the choice.
    dip = points({1: 5.0, 8: 5.1, 16: 7.0, 32: 5.2})
    assert buffer.select_width(dip, 0.10) == 8
    # Width 1 slower than the plateau (e.g. not on the graph path): start at the floor.
    slow_start = points({1: 6.5, 4: 5.0, 8: 5.1, 16: 5.2, 32: 8.0})
    assert buffer.select_width(slow_start, 0.10) == 16
    # No flat part at all: latency scales with width from the first token.
    linear = points({1: 1.0, 2: 2.0, 4: 4.0, 8: 8.0})
    assert buffer.select_width(linear, 0.10) == 1
    with pytest.raises(ValueError):
        buffer.select_width(flat_then_step, -0.1)


def test_fit_recovers_floor_slope_and_knee():
    hinge = points({w: 4.0 + 0.25 * max(0, w - 16) for w in (1, 2, 4, 8, 16, 24, 32, 64)})
    fit = buffer.fit_cost(hinge)
    assert fit.knee_width == 16
    assert fit.floor_s == pytest.approx(4.0) and fit.slope_s == pytest.approx(0.25)
    assert fit.rmse_s == pytest.approx(0.0, abs=1e-9)
    flat = buffer.fit_cost(points({w: 4.0 for w in (1, 4, 16, 64)}))
    assert flat.knee_width is None and flat.breakeven_width is None
    linear = buffer.fit_cost(points({w: 1.0 + 0.5 * w for w in (1, 2, 4, 8)}))
    assert linear.knee_width == 1  # No flat region: the "knee" is the first width.
    assert linear.fixed_s == pytest.approx(1.0) and linear.per_token_s == pytest.approx(0.5)
    assert linear.breakeven_width == pytest.approx(2.0)
    with pytest.raises(ValueError):
        buffer.fit_cost(points({4: 1.0}))


def test_choose_schedule_uses_separate_knees_and_stays_on_the_grid():
    target = points({1: 4.0, 4: 4.0, 8: 4.05, 16: 4.1, 24: 4.2, 32: 4.3, 64: 6.0})
    replica = points({1: 1.5, 4: 1.55, 8: 1.6, 16: 2.4, 24: 3.2, 32: 4.0, 64: 7.2})
    choice = buffer.choose_schedule(
        target,
        replica,
        tolerance=0.10,
        block_sizes=[4, 8, 16],
        buffer_caps=[8, 16, 24, 32, 64],
        max_block_size=16,
    )
    assert choice.schedule == Schedule(block_size=8, buffer_cap=32)
    assert (choice.target_width, choice.replica_width) == (32, 8)
    assert choice.clamped == () and choice.target_fit.knee_width in (24, 32)
    json.dumps(choice.to_dict())  # Must be serialisable into a schedule lock.
    # Off-grid selections are snapped down; a replica wider than the drafter is clamped.
    wide_replica = points({1: 1.5, 16: 1.5, 32: 1.5, 64: 3.0})
    snapped = buffer.choose_schedule(
        points({1: 4.0, 20: 4.1, 40: 6.0}),
        wide_replica,
        block_sizes=[4, 8, 16],
        buffer_caps=[8, 16, 24, 32, 64],
        max_block_size=16,
    )
    assert snapped.schedule == Schedule(16, 16) and "block_size<=drafter" in snapped.clamped
    # A compute-bound target (no flat part) collapses the buffer and says so.
    bound = buffer.choose_schedule(
        points({1: 1.0, 8: 8.0}), None, block_sizes=[4, 8], buffer_caps=[8, 16]
    )
    assert bound.target_width == 1 and bound.schedule == Schedule(8, 8)
    assert "buffer_cap" in bound.clamped
    narrow = buffer.choose_schedule(
        points({1: 1.0, 4: 1.0, 8: 8.0}), points({1: 1.0, 16: 1.0}), block_sizes=[4, 8, 16]
    )
    assert narrow.schedule == Schedule(4, 4) and "block_size<=buffer_cap" in narrow.clamped
    assert buffer.choose_schedule(target).schedule == Schedule(8, 32)


def test_prefill_graph_buckets_mark_where_a_verification_spills():
    bucket = buffer.prefill_graph_bucket
    # K buffered tokens forward K + 1 positions.
    assert [bucket(k + 1) for k in (3, 7, 31, 47, 63)] == [4, 8, 32, 48, 64]
    assert [bucket(k + 1) for k in (8, 16, 24, 32, 64)] == [12, 20, 28, 48, 80]
    assert bucket(1) == 4 and bucket(2) == 4  # Below the smallest graph: padded to it.
    assert bucket(257) == 288 and bucket(20000) is None
    with pytest.raises(ValueError):
        bucket(0)


def write_safetensors(path, tensors):
    header, offset = {}, 0
    for name, (dtype, size) in tensors.items():
        header[name] = {"dtype": dtype, "shape": [size], "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps({"__metadata__": {"format": "pt"}, **header}).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * offset)


def test_roofline_from_checkpoint_headers(tmp_path):
    write_safetensors(
        tmp_path / "model-00001-of-00002.safetensors",
        {
            "model.embed_tokens.weight": ("BF16", 1000),
            "model.layers.0.mlp.down_proj.weight": ("U8", 300),
        },
    )
    write_safetensors(
        tmp_path / "model-00002-of-00002.safetensors",
        {"lm_head.weight": ("BF16", 500), "model.visual.blocks.0.weight": ("BF16", 70)},
    )
    sizes = buffer.safetensors_pass_bytes(tmp_path)
    assert sizes == {
        "pass_bytes": 800,
        "not_read_bytes": 1070,
        "bytes_by_dtype": {"U8": 300, "BF16": 500},
    }
    with pytest.raises(FileNotFoundError):
        buffer.safetensors_pass_bytes(tmp_path / "missing")
    fit = buffer.fit_cost(points({1: 4e-3, 8: 4e-3, 16: 4e-3, 32: 6e-3}))
    report = buffer.memory_bound_report(fit, pass_bytes=16e9, bandwidth_bytes_per_s=8e12)
    assert report["roofline_s"] == pytest.approx(2e-3)
    assert report["bandwidth_fraction"] == pytest.approx(0.5)
    assert report["overhead_s"] == pytest.approx(2e-3)
    # Bytes needed for bandwidth to be half of a step with 2 ms of other work.
    assert buffer.pass_bytes_for_fraction(0.5, 2e-3, 8e12) == pytest.approx(16e9)
    with pytest.raises(ValueError):
        buffer.roofline_seconds(0, 8e12)


# --- SGLang wire format -----------------------------------------------------------------


class FakeSGLang:
    """Answers native /generate request dicts the way the pinned SGLang source does.

    Greedy toy model, stop token included in output_ids, a speculative over-accept
    truncated to max_new_tokens, input logprobs laid out from logprob_start_len with a
    leading None row, top lists in arbitrary tie order, and a radix cache that reuses at
    most min(len(input) - 1, logprob_start_len) prompt tokens.
    """

    def __init__(self, spec, perturbation=0):
        self.spec, self.model = spec, ToyVerifier(perturbation)
        self.requests, self.cache, self.closed = [], set(), False

    def close(self):
        self.closed = True

    def _cached(self, ids, limit):
        return max((n for n in range(limit + 1) if tuple(ids[:n]) in self.cache), default=0)

    def __call__(self, request):
        assert not self.closed
        self.requests.append(request)
        ids, params = tuple(request["input_ids"]), request["sampling_params"]
        assert params["temperature"] == 0.0 and request["stream"] is False
        stops = set(params.get("stop_token_ids", ())) | set(EOS)
        limit = len(ids) - 1
        if request.get("return_logprob") and request.get("logprob_start_len", -1) >= 0:
            limit = min(limit, request["logprob_start_len"])
        meta = {"id": "x", "prompt_tokens": len(ids), "cached_tokens": self._cached(ids, limit)}
        output, reason = [], {"type": "length", "length": params["max_new_tokens"]}
        while len(output) < params["max_new_tokens"]:
            logits = self.model.next_logits(ids + tuple(output))
            token = max(range(len(logits)), key=logits.__getitem__)
            output.append(token)
            if token in stops:
                reason = {"type": "stop", "matched": token}
                break
        for n in range(1, len(ids) + len(output)):  # The last emitted token has no KV yet.
            self.cache.add((ids + tuple(output))[:n])
        meta.update(finish_reason=reason, completion_tokens=len(output))
        block = self.spec.block_size
        if block:
            rounds = math.ceil(max(len(output) - 1, 0) / block)
            meta.update(
                spec_verify_ct=rounds,
                spec_num_proposed_drafts=rounds * (block - 1),
                spec_num_correct_drafts=max(len(output) - 1 - rounds, 0),
            )
        if request.get("return_logprob"):
            k, start = request["top_logprobs_num"], request["logprob_start_len"]

            def row(history):
                logprobs = log_softmax(self.model.next_logits(history))
                order = sorted(range(len(logprobs)), key=lambda t: (-logprobs[t], -t))[:k]
                return logprobs, [[logprobs[t], t, None] for t in order]

            tokens, tops = [[None, ids[start], None]], [None]
            for position in range(start + 1, len(ids)):
                logprobs, top = row(ids[:position])
                tokens.append([logprobs[ids[position]], ids[position], None])
                tops.append(top)
            logprobs, top = row(ids)
            meta.update(
                input_token_logprobs=tokens,
                input_top_logprobs=tops,
                output_token_logprobs=[[logprobs[output[0]], output[0], None]],
                output_top_logprobs=[top],
            )
        return {"output_ids": output, "meta_info": meta}


def test_request_construction():
    fill = client.fill_request((5, 6, 7), 32, frozenset({9, 3}))
    assert fill == {
        "input_ids": [5, 6, 7],
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 32, "stop_token_ids": [3, 9]},
        "stream": False,
    }
    score = client.score_request((5, 6, 7), (1, 2), top_k=3)
    assert score["input_ids"] == [5, 6, 7, 1, 2]
    assert score["sampling_params"] == {"temperature": 0.0, "max_new_tokens": 1}
    # Logprobs start at the last committed token: row j >= 1 predicts candidate j - 1 and
    # the radix cache may reuse exactly the tokens before it.
    assert score["logprob_start_len"] == 2 and score["return_logprob"] is True
    assert score["top_logprobs_num"] == 3
    assert client.score_request((5,), ())["logprob_start_len"] == 0
    # The engine transport calls Engine.generate(**request), which rejects unknown keys.
    # Parameters of Engine.generate at sglang @ a3f0bff5 (srt/entrypoints/engine.py) that
    # these requests may use.
    engine_generate = {
        "input_ids", "sampling_params", "return_logprob", "logprob_start_len",
        "top_logprobs_num", "token_ids_logprob", "stream", "rid",
    }
    assert set(fill) <= engine_generate and set(score) <= engine_generate
    for bad in (lambda: client.fill_request((), 4, EOS), lambda: client.fill_request((1,), 0, EOS)):
        with pytest.raises(ValueError):
            bad()
    json.dumps([fill, score])  # Must survive the HTTP transport unchanged.


def test_response_parsing_against_the_fake_wire_format():
    server = FakeSGLang(launch.ServerSpec("target", "p"))
    engine = client.SGLangClient(server)
    prefix = (1, 3)
    expected = bf16_reference(prefix, 6).token_ids
    filled = engine.fill(prefix, 6, EOS)
    assert filled.tokens == expected and filled.rounds == 0 and filled.cached_tokens == 0
    scored = engine.score(prefix, expected[:4])
    assert len(scored.rows) == 5 and scored.cached_tokens == 1  # len(prefix) - 1 reused.
    for i, row in enumerate(scored.rows[:4]):
        assert row.candidate_logprob == max(v for _, v in row.top)  # Own greedy tokens.
        assert expected[i] in dict(row.top)
    assert dict(scored.rows[4].top)[expected[4]] == max(v for _, v in scored.rows[4].top)
    # Width zero is a plain one-token request.
    assert len(engine.score(prefix, ()).rows) == 1
    # A stop token the server did not echo is restored from finish_reason.matched.
    trimmed = {"output_ids": [4, 5], "meta_info": {"finish_reason": {"type": "stop", "matched": 0}}}
    assert client.parse_fill(trimmed, EOS).tokens == (4, 5, 0)
    kept = {"output_ids": [4, 0], "meta_info": {"finish_reason": {"type": "stop", "matched": 0}}}
    assert client.parse_fill(kept, EOS).tokens == (4, 0)
    drafted = {
        "output_ids": [4, 5, 6],
        "meta_info": {
            "finish_reason": {"type": "length", "length": 3},
            "spec_verify_ct": 2,
            "spec_num_proposed_drafts": 14,
            "spec_num_correct_drafts": 1,
            "cached_tokens": 7,
        },
    }
    parsed = client.parse_fill([drafted], EOS)
    assert (parsed.rounds, parsed.proposed, parsed.accepted, parsed.cached_tokens) == (2, 14, 1, 7)


def test_malformed_responses_raise():
    abort = {"output_ids": [], "meta_info": {"finish_reason": {"type": "abort", "message": "x"}}}
    with pytest.raises(client.ServerError, match="aborted"):
        client.parse_fill(abort, EOS)
    with pytest.raises(client.ServerError):
        client.parse_fill({"text": "no meta"}, EOS)
    server = FakeSGLang(launch.ServerSpec("target", "p"))
    good = server(client.score_request((1, 3), (2, 5)))
    wrong_token = json.loads(json.dumps(good))
    wrong_token["meta_info"]["input_token_logprobs"][1][1] = 6
    with pytest.raises(client.ServerError, match="not for candidate"):
        client.parse_score(wrong_token, (1, 3), (2, 5))
    short = json.loads(json.dumps(good))
    short["meta_info"]["input_top_logprobs"].pop()
    with pytest.raises(client.ServerError, match="input logprob rows"):
        client.parse_score(short, (1, 3), (2, 5))
    no_bonus = json.loads(json.dumps(good))
    no_bonus["meta_info"]["output_token_logprobs"] = []
    with pytest.raises(client.ServerError, match="bonus"):
        client.parse_score(no_bonus, (1, 3), (2, 5))
    with pytest.raises(ValueError):
        client.HttpTransport("ftp://example")


def test_host_loop_serves_requests_and_survives_errors():
    import multiprocessing
    import threading

    class Engine:
        def __init__(self):
            self.stopped = False

        def generate(self, **request):
            if request.get("boom"):
                raise RuntimeError("bad request")
            return {"text": "dropped", "output_ids": [1], "meta_info": {"echo": request}}

    parent, child = multiprocessing.Pipe()
    engine = Engine()
    thread = threading.Thread(
        target=host.serve, args=(child, engine, lambda: setattr(engine, "stopped", True))
    )
    thread.start()
    parent.send({"input_ids": [1, 2]})
    assert parent.recv() == (
        "ok",
        {"output_ids": [1], "meta_info": {"echo": {"input_ids": [1, 2]}}},
    )
    parent.send({"boom": True})
    status, message = parent.recv()
    assert status == "error" and "bad request" in message
    parent.send({"input_ids": [3]})
    assert parent.recv()[0] == "ok"
    parent.send(None)
    thread.join(5)
    assert not thread.is_alive() and engine.stopped


# --- Launch settings, precision support, checkpoint plans --------------------------------


def test_launch_argv_per_role():
    target = launch.ServerSpec("target", "Qwen/Qwen3-8B", "abc")
    args = launch.argv(target)
    assert args[:4] == ["--model-path", "Qwen/Qwen3-8B", "--revision", "abc"]
    for flag, value in (("--kv-cache-dtype", "bf16"), ("--max-running-requests", "1")):
        assert args[args.index(flag) + 1] == value
    assert "--skip-tokenizer-init" in args and "--speculative-algorithm" not in args
    assert "--quantization" not in args and "--mamba-track-interval" not in args
    options = launch.settings({"max_seq_len": 1024})
    limited = launch.ServerSpec("target", "Qwen/Qwen3-8B", options=options)
    limited_args = launch.argv(limited)
    # A server refuses inputs near its context length, so every server gets headroom.
    assert limited_args[limited_args.index("--context-length") + 1] == str(1024 + launch.CONTEXT_HEADROOM)
    drafted = launch.ServerSpec(
        "target_drafted", "Qwen/Qwen3-8B", drafter_path="z-lab/d", block_size=16, options=options
    )
    drafted_args = launch.argv(drafted)
    assert drafted_args[drafted_args.index("--context-length") + 1] == str(1024 + launch.CONTEXT_HEADROOM)
    inner = launch.ServerSpec(
        "inner", "ckpt/q", None, "compressed-tensors", "z-lab/d", None, None, 16, hybrid=True
    )
    args = launch.argv(inner)
    assert args[args.index("--speculative-algorithm") + 1] == "DFLASH"
    assert args[args.index("--speculative-num-draft-tokens") + 1] == "16"
    # A BF16 drafter must opt out of the target's quantization explicitly.
    assert args[args.index("--speculative-draft-model-quantization") + 1] == "unquant"
    assert args[args.index("--quantization") + 1] == "compressed-tensors"
    assert args[args.index("--mamba-radix-cache-strategy") + 1] == "extra_buffer"
    assert "SGLANG_ENABLE_OVERLAP_PLAN_STREAM" in launch.environment(inner)
    assert "SGLANG_ENABLE_OVERLAP_PLAN_STREAM" not in launch.environment(target)
    assert launch.environment(inner)["TINYML_HIER_SERVER_ROLE"] == "inner"
    assert launch.environment(drafted)["TINYML_HIER_SERVER_ROLE"] == "target_drafted"
    assert launch.command(target, 30001).endswith("--port 30001")
    quantized_head = launch.ServerSpec(
        "target_drafted", "p", None, None, "d", None, "compressed-tensors", 8
    )
    args = launch.argv(quantized_head)
    assert args[args.index("--speculative-draft-model-quantization") + 1] == "compressed-tensors"
    with pytest.raises(ValueError):
        launch.argv(launch.ServerSpec("inner", "q"))  # No drafter.
    with pytest.raises(ValueError):
        launch.argv(launch.ServerSpec("replica", "q", drafter_path="d", block_size=8))
    with pytest.raises(ValueError, match="mamba_track_interval"):
        launch.argv(
            launch.ServerSpec(
                "inner",
                "q",
                None,
                None,
                "d",
                None,
                None,
                16,
                True,
                options={"mamba_track_interval": 8},
            )
        )
    with pytest.raises(ValueError, match="Unknown"):
        launch.settings({"sglang": {"typo": 1}})
    extra = launch.ServerSpec(
        "target", "p", options={"extra_args": {"target": ["--attention-backend", "fa4"]}}
    )
    assert launch.argv(extra)[-2:] == ["--attention-backend", "fa4"]
    assert launch.is_hybrid("qwen35_9b", {"target": "Qwen/Qwen3.5-9B"})
    assert not launch.is_hybrid("qwen3_8b", {"target": "Qwen/Qwen3-8B"})


def test_precisions_without_a_kernel_are_refused():
    assert "mm_fp4" in support.kernel("nvfp4").kernel
    assert "mm_bf16_fp4" in support.kernel("nvfp4", "bf16").kernel
    assert (
        "Marlin" in support.kernel("int4").kernel and "Marlin" in support.head_kernel("int8").kernel
    )
    assert support.head_kernel("nvfp4").activations.startswith("BF16")
    for precision in ("int2", "int1"):
        with pytest.raises(NotImplementedError, match="kernel"):
            support.kernel(precision)
        with pytest.raises(NotImplementedError):
            support.head_kernel(precision)
    with pytest.raises(ValueError):
        support.kernel("nvfp4", "int8")


def test_checkpoint_plans(tmp_path):
    spec = {"target": "Qwen/Qwen3-8B", "head": "z-lab/Qwen3-8B-DFlash-b16", "revision": "abc"}
    calibration = tmp_path / "onpolicy.jsonl"
    calibration.write_text(
        json.dumps({"token_ids": [1, 2, 3]})
        + "\n\n"
        + json.dumps({"prompt_ids": [4, 5], "completion_ids": [6]})
        + "\n"
    )
    assert prepare.read_token_ids(calibration) == [[1, 2, 3], [4, 5, 6]]
    assert prepare.read_token_ids(calibration, limit=1) == [[1, 2, 3]]
    plan = prepare.replica_plan(spec, "qwen3_8b", "nvfp4", tmp_path, calibration=str(calibration))
    assert (plan.scheme, plan.algorithm) == ("NVFP4", "gptq")
    assert plan.output == str(tmp_path / "qwen3_8b-replica-nvfp4") and plan.revision == "abc"
    assert "re:.*lm_head" in plan.ignore
    weight_only = prepare.replica_plan(
        spec, "qwen3_8b", "nvfp4", tmp_path, nvfp4_activations="bf16"
    )
    assert (weight_only.scheme, weight_only.algorithm) == ("NVFP4A16", "rtn")
    assert weight_only.output.endswith("qwen3_8b-replica-nvfp4-a16")
    assert prepare.replica_plan(spec, "qwen3_8b", "int4", tmp_path).scheme == "W4A16"
    with pytest.raises(ValueError, match="calibration"):
        prepare.replica_plan(spec, "qwen3_8b", "nvfp4", tmp_path)  # W4A4 needs data.
    with pytest.raises(ValueError, match="calibration"):
        prepare.replica_plan(spec, "qwen3_8b", "int4", tmp_path, algorithm="gptq")
    with pytest.raises(NotImplementedError):
        prepare.replica_plan(spec, "qwen3_8b", "int2", tmp_path)
    drafter = prepare.drafter_plan(spec, "qwen3_8b", "int4", tmp_path)
    assert drafter.scheme == "W4A16" and drafter.source == "z-lab/Qwen3-8B-DFlash-b16"
    assert drafter.revision is None  # The target's revision does not pin the head repo.
    assert "fc" in drafter.ignore and "re:.*(q|k|v)_proj$" in drafter.ignore
    assert prepare.drafter_plan(spec, "qwen3_8b", "nvfp4", tmp_path).scheme == "NVFP4A16"
    full = prepare.drafter_plan(spec, "qwen3_8b", "int4", tmp_path, quantize_qkv=True)
    assert "re:.*(q|k|v)_proj$" not in full.ignore and full.output.endswith("-qkv")
    with pytest.raises(NotImplementedError):
        prepare.drafter_plan(spec, "qwen3_8b", "int1", tmp_path)
    with pytest.raises(ValueError):
        prepare.replica_plan(spec, "qwen3_8b", "bf16", tmp_path)  # BF16 is never re-exported.
    bad = tmp_path / "bad.jsonl"
    for content in ("", json.dumps({"text": "no ids"}), json.dumps({"token_ids": [1, -2]})):
        bad.write_text(content)
        with pytest.raises(ValueError):
            prepare.read_token_ids(bad)
    records = [
        {
            "status": "ok",
            "prompt_id": "a",
            "token_ids": [7, 8],
            "trial": {"experiment": {"mode": "bf16_ar", "model": "m"}},
        },
        {
            "status": "ok",
            "prompt_id": "a",
            "token_ids": [7, 8],
            "trial": {"experiment": {"mode": "bf16_ar", "model": "m"}},
        },
        {
            "status": "error",
            "prompt_id": "b",
            "token_ids": [],
            "trial": {"experiment": {"mode": "bf16_ar", "model": "m"}},
        },
        {
            "status": "ok",
            "prompt_id": "b",
            "token_ids": [9],
            "trial": {"experiment": {"mode": "replica_ar", "model": "m"}},
        },
    ]
    prompts = [{"prompt_id": "a", "prompt": "xy"}, {"prompt_id": "b", "prompt": "z"}]
    rows = prepare.rollouts_from_records(records, prompts, lambda p: [1, len(p["prompt"])], "m")
    assert rows == [{"prompt_id": "a", "prompt_ids": [1, 2], "completion_ids": [7, 8]}]
    calibration.write_text("\n".join(json.dumps(row) for row in rows))
    assert prepare.read_token_ids(calibration) == [[1, 2, 7, 8]]
    with pytest.raises(ValueError):
        prepare.rollouts_from_records(records, prompts, lambda p: [1], "other")
    dry = prepare.main(
        [
            "--dry-run",
            "--root",
            str(tmp_path),
            "drafter",
            "--model",
            "qwen3_8b",
            "--precision",
            "int4",
        ]
    )
    assert dry.role == "drafter" and not (tmp_path / "qwen3_8b-drafter-int4").exists()


# --- Runtime wiring ---------------------------------------------------------------------


class Tokenizer:
    eos_token_id = 0

    def __len__(self):
        return 7

    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt, enable_thinking, return_dict=True
    ):
        assert tokenize and add_generation_prompt and enable_thinking is False
        ids = [1, 1 + len(messages[0]["content"]) % 6]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)} if return_dict else ids

    def decode(self, tokens, skip_special_tokens):
        return " ".join(map(str, tokens))


def make_runtime(tmp_path, experiment, study_extra=None, perturbation=5):
    for name in ("replica-nvfp4", "replica-int4", "drafter-int4", "drafter-nvfp4"):
        (tmp_path / f"toy-{name}").mkdir(exist_ok=True)
    study = {
        "models": {"toy": {"target": "org/target", "head": "org/head", "revision": "r1"}},
        "sglang": {"checkpoint_root": str(tmp_path), **(study_extra or {})},
    }
    launched = []

    def launcher(spec):
        server = FakeSGLang(spec, perturbation if spec.quantization else 0)
        launched.append(server)
        return server

    built = runtime.SGLangRuntime(
        experiment, study, launcher=launcher, tokenizer=Tokenizer(), eos_token_ids=EOS, vocab_size=7
    )
    return built, launched


def test_mixed_replica_plan_names_disjoint_modules_and_its_own_directory(tmp_path):
    spec = {"target": "org/target"}
    plan = prepare.replica_plan(
        spec, "qwen3_8b", "nvfp4", tmp_path, calibration="c.jsonl",
        a16_modules=("down_proj", "o_proj"), tag="out",
    )
    assert plan.a16_modules == ("down_proj", "o_proj") and plan.scheme == "NVFP4"
    assert plan.output == str(tmp_path / "qwen3_8b-replica-nvfp4-mix-out")
    # The plain plans are unchanged.
    assert prepare.replica_plan(spec, "qwen3_8b", "nvfp4", tmp_path, calibration="c").a16_modules == ()
    for bad in (
        dict(a16_modules=("down_proj",)),  # no tag
        dict(a16_modules=("lm_head",), tag="x"),
        dict(a16_modules=("down_proj", "down_proj"), tag="x"),
        dict(a16_modules=prepare.REPLICA_LINEARS, tag="x"),  # that is the weight-only replica
        dict(a16_modules=("down_proj",), tag="x", nvfp4_activations="bf16"),
        dict(a16_modules=("down_proj",), tag="../x"),
        dict(a16_modules=("q_proj",), tag="x"),  # q/k/v are one fused layer in SGLang
        dict(a16_modules=("gate_proj", "down_proj"), tag="x"),  # so are gate/up
    ):
        with pytest.raises(ValueError):
            prepare.replica_plan(spec, "qwen3_8b", "nvfp4", tmp_path, calibration="c", **bad)


def test_a_tagged_replica_gets_its_own_directory():
    spec = {"target": "Qwen/Qwen3-8B"}
    plain = prepare.replica_plan(spec, "qwen3_8b", "nvfp4", "ckpt", nvfp4_activations="bf16", calibration="c.jsonl")
    tagged = prepare.replica_plan(
        spec, "qwen3_8b", "nvfp4", "ckpt", nvfp4_activations="bf16", calibration="c.jsonl", tag="q276"
    )
    assert plain.output.endswith("qwen3_8b-replica-nvfp4-a16")
    assert tagged.output.endswith("qwen3_8b-replica-nvfp4-a16-q276")
    full = prepare.replica_plan(spec, "qwen3_8b", "nvfp4", "ckpt", calibration="c.jsonl", tag="q276")
    assert full.output.endswith("qwen3_8b-replica-nvfp4-q276")
    with pytest.raises(ValueError, match="alphanumeric"):
        prepare.replica_plan(spec, "qwen3_8b", "nvfp4", "ckpt", calibration="c.jsonl", tag="../x")
    # GPTQ dampening is recorded in the plan; it is not an option for data-free rounding.
    assert plain.dampening is None
    damped = prepare.replica_plan(
        spec, "qwen3_8b", "nvfp4", "ckpt", nvfp4_activations="bf16", calibration="c.jsonl", dampening=0.05
    )
    assert damped.dampening == 0.05 and damped.to_dict()["dampening"] == 0.05
    for bad in (dict(calibration="c.jsonl", dampening=0.0), dict(algorithm="rtn", dampening=0.05)):
        with pytest.raises(ValueError, match="dampening"):
            prepare.replica_plan(spec, "qwen3_8b", "nvfp4", "ckpt", nvfp4_activations="bf16", **bad)


def test_mixed_replica_targets_also_name_sglangs_fused_layers():
    import re

    a16, a4 = prepare.mixed_targets(("gate_proj", "up_proj", "down_proj"))
    match = lambda targets, name: bool(re.match(targets[0][3:], name))  # noqa: E731
    # The quantizer's module names and the server's fused names land in the same group.
    for name in ("model.layers.0.mlp.gate_proj", "model.layers.3.mlp.down_proj", "model.layers.0.mlp.gate_up_proj"):
        assert match(a16, name) and not match(a4, name)
    for name in ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.o_proj", "model.layers.0.self_attn.qkv_proj"):
        assert match(a4, name) and not match(a16, name)
    assert not match(a16, "lm_head") and not match(a4, "lm_head")


def test_server_timing_is_parsed_and_summed_only_when_reported():
    meta = {
        "e2e_latency": 0.02, "cached_tokens": 3, "prefill_latency": 0.004,
        "before_queue": 0.001, "first_token_latency": 0.006,
        "decode_throughput": 99.0, "after_prefill": True,  # Not phases / not numeric.
    }
    filled = client.parse_fill({"output_ids": [5], "meta_info": meta}, EOS)
    assert filled.timing == {
        "prefill_latency": 0.004, "before_queue": 0.001, "first_token_latency": 0.006,
    }
    stages = {}
    stages_default = __import__("collections").defaultdict(float)
    cycle._add_server_timing(stages_default, "inner", filled)
    stages.update(stages_default)
    assert stages == {
        "server_inner_prefill_latency": 0.004, "server_inner_before_queue": 0.001,
        "server_inner_first_token_latency": 0.006, "server_inner_e2e": 0.02,
    }
    # Without --enable-metrics the server reports no phases: stage keys stay unchanged.
    plain = client.parse_fill({"output_ids": [5], "meta_info": {"e2e_latency": 0.02}}, EOS)
    untouched = __import__("collections").defaultdict(float)
    cycle._add_server_timing(untouched, "inner", plain)
    assert plain.timing == {} and not untouched


def test_failed_server_launch_is_not_repeated(tmp_path):
    # A real launch loads the weights before it can fail (e.g. at CUDA graph capture);
    # run.py turns the error into one row and moves on to the next prompt.
    built, _ = make_runtime(tmp_path, Experiment("toy", "bf16_ar"))
    attempts = []

    def failing(spec):
        attempts.append(spec.role)
        raise RuntimeError("graph capture failed")

    built._launcher = failing
    for _ in range(3):
        with pytest.raises(RuntimeError, match="graph capture failed"):
            built.generate(Experiment("toy", "bf16_ar"), (1, 2), Schedule(), 4)
    assert attempts == ["target"]


def test_runtime_encodes_real_tokenizer_ids_instead_of_dictionary_keys(tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"[UNK]": 0, "hello": 1, "world": 2, "assistant": 3}, unk_token="[UNK]"
        )
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    words = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template="{{ messages[0]['content'] }} assistant",
    )
    built, launched = make_runtime(tmp_path, Experiment("toy", "bf16_ar"))
    built._tokenizer = words
    prefix = built.encode("hello world", False)
    assert prefix == (1, 2, 3)
    assert client.fill_request(prefix, 10, EOS)["input_ids"] == [1, 2, 3]
    assert launched == []


@pytest.mark.parametrize("delta", [0.0, 0.25])
def test_runtime_runs_the_hierarchy_like_run_py_does(tmp_path, delta):
    experiment = Experiment("toy", "hierarchical", "int4", "nvfp4", delta)
    built, launched = make_runtime(tmp_path, experiment)
    assert launched == []  # Nothing starts until a request needs it.
    prefix = built.encode("hello", False)
    reference = built.generate(Experiment("toy", "bf16_ar"), prefix, Schedule(), 64)
    assert reference.token_ids == bf16_reference(prefix, 64).token_ids
    result = built.generate(experiment, prefix, Schedule(8, 16), 64)
    roles = {server.spec.role: server for server in launched}
    assert set(roles) == {"target", "inner"}  # The BF16 server doubles as the verifier.
    inner = roles["inner"].spec
    assert inner.block_size == 8 and inner.quantization == "compressed-tensors"
    assert inner.model_path == str(tmp_path / "toy-replica-nvfp4")
    assert inner.drafter_path == str(tmp_path / "toy-drafter-int4")
    assert inner.drafter_quantization == "compressed-tensors"
    assert roles["target"].spec.model_path == "org/target" and roles["target"].spec.revision == "r1"
    if delta == 0:
        assert result.token_ids == reference.token_ids
    else:
        toy = ToyRuntime(target=ToyVerifier(), replica=ToyVerifier(5))
        relaxed = Experiment("toy", "replica_to_target", None, "nvfp4", delta)
        expected = reference_generate(toy, relaxed, prefix, Schedule(1, 16), 64)
        assert result.token_ids == expected.token_ids != reference.token_ids
    counters = result.counters
    # Rollback is free in the fake radix cache: one recomputed position per request.
    assert (
        counters["bf16_forward_positions"] == counters["buffer_tokens"] + counters["inner_requests"]
    )
    assert counters["inner_rounds"] == counters["replica_verification_calls"] > 0
    assert set(result.stage_seconds) == {"replica_verification", "buffer_fill", "bf16_verification"}
    assert built.decode(result.token_ids).split()[-1] == "0"
    # Every verification request asks for logprobs from the last committed token on.
    verify_requests = [r for r in roles["target"].requests if r.get("return_logprob")]
    starts = [r["logprob_start_len"] for r in verify_requests]
    assert starts[0] == len(prefix) - 1 and starts == sorted(starts)
    assert all(r["sampling_params"]["max_new_tokens"] == 1 for r in verify_requests)
    # Each pass scores at most buffer_cap candidates after the committed prefix.
    assert all(1 <= len(r["input_ids"]) - r["logprob_start_len"] - 1 <= 16 for r in verify_requests)
    committed = len(prefix) + len(result.token_ids)
    assert all(r["logprob_start_len"] < committed for r in verify_requests)
    # Another block size starts a second drafted server; both stay up, so going back to
    # the first block size launches nothing.
    built.generate(experiment, prefix, Schedule(4, 16), 16)
    built.generate(experiment, prefix, Schedule(8, 16), 16)
    assert not roles["inner"].closed and not roles["target"].closed
    assert [s.spec.block_size for s in launched if s.spec.role == "inner"] == [8, 4]
    assert built.metadata["servers"]["inner"]["argv"][0] == "--model-path"
    built.close()
    assert all(server.closed for server in launched)
    json.dumps(built.metadata)


def test_runtime_evicts_the_least_recently_used_drafted_server(tmp_path):
    experiment = Experiment("toy", "head_to_replica", "int4", "nvfp4")
    built, launched = make_runtime(tmp_path, experiment, {"live_servers_per_role": 2})
    for block in (4, 8, 4, 16):  # 8 is the least recently used when 16 arrives.
        built.generate(experiment, (1, 3), Schedule(block), 8)
    assert [(s.spec.block_size, s.closed) for s in launched] == [(4, False), (8, True), (16, False)]
    built.close()


def test_runtime_modes_map_to_servers(tmp_path):
    experiment = Experiment("toy", "replica_to_target", None, "int4")
    built, launched = make_runtime(tmp_path, experiment)
    prefix = (1, 3)
    result = built.generate(experiment, prefix, Schedule(1, 8), 40)
    assert result.token_ids == bf16_reference(prefix, 40).token_ids
    assert {s.spec.role for s in launched} == {"replica", "target"}
    replica_only = built.generate(
        Experiment("toy", "replica_ar", replica_precision="int4"), prefix, Schedule(), 40
    )
    toy = ToyRuntime(target=ToyVerifier(), replica=ToyVerifier(5))
    expected = reference_generate(
        toy, Experiment("toy", "replica_ar", replica_precision="int4"), prefix, Schedule(), 40
    )
    assert replica_only.token_ids == expected.token_ids and len(launched) == 2
    # The generic Verifier contract (run.py's width profile, the reference loop) works too.
    from decoding import greedy

    rows = built.target.score(prefix, result.token_ids[:3])
    assert [greedy(row) for row in rows] == list(result.token_ids[:4]) and len(rows[0]) == 7
    assert built.replica.eos_token_ids == EOS and built.head is None
    looped = reference_generate(built, experiment, prefix, Schedule(1, 8), 40)
    assert looped.token_ids == result.token_ids
    with pytest.raises(ValueError, match="another"):
        built.generate(
            Experiment("toy", "replica_ar", replica_precision="nvfp4"), prefix, Schedule(), 4
        )
    built.close()
    direct = Experiment("toy", "direct", "nvfp4")
    built, launched = make_runtime(tmp_path, direct)
    result = built.generate(direct, prefix, Schedule(16), 40)
    assert result.token_ids == bf16_reference(prefix, 40).token_ids
    spec = launched[0].spec
    assert (spec.role, spec.quantization, spec.drafter_quantization) == (
        "target_drafted",
        None,
        "compressed-tensors",
    )
    with pytest.raises(NotImplementedError, match="trained block size"):
        built.generate(direct, prefix, Schedule(32), 8)


def test_runtime_refuses_unsupported_configurations(tmp_path):
    study = {
        "models": {"toy": {"target": "t", "head": "h"}},
        "sglang": {"checkpoint_root": str(tmp_path)},
    }
    for experiment in (
        Experiment("toy", "hierarchical", "bf16", "int2"),
        Experiment("toy", "hierarchical", "int1", "nvfp4"),
        Experiment("toy", "replica_ar", replica_precision="int1"),
    ):
        with pytest.raises(NotImplementedError, match="kernel"):
            runtime.sglang_runtime(experiment, study)
    # A missing export is reported with the command that creates it.
    with pytest.raises(NotImplementedError, match="sglang_engine.prepare replica"):
        runtime.sglang_runtime(Experiment("toy", "replica_ar", replica_precision="nvfp4"), study)
    (tmp_path / "toy-replica-nvfp4").mkdir()
    with pytest.raises(NotImplementedError, match="sglang_engine.prepare drafter"):
        runtime.sglang_runtime(Experiment("toy", "hierarchical", "int4", "nvfp4"), study)
    quantized_cache = {**study, "replica_cache": {"nvfp4": "nvfp4"}}
    with pytest.raises(NotImplementedError, match="KV cache"):
        runtime.sglang_runtime(
            Experiment("toy", "replica_ar", replica_precision="nvfp4"), quantized_cache
        )
    no_head = {"models": {"toy": {"target": "t"}}, "sglang": {"checkpoint_root": str(tmp_path)}}
    with pytest.raises(NotImplementedError, match="head"):
        runtime.sglang_runtime(Experiment("toy", "direct", "bf16"), no_head)
    # Published exports can be mapped in without running prepare.
    mapped = {
        **study,
        "sglang": {
            "checkpoints": {"toy/replica/int4": {"path": "org/q", "quantization": "modelopt_fp4"}},
            "transport": "http",
        },
    }
    built = runtime.sglang_runtime(
        Experiment("toy", "replica_ar", replica_precision="int4"), mapped
    )
    assert built.checkpoint(built.experiment) == "org/q"
    with pytest.raises(RuntimeError, match="sglang serve --model-path org/q"):
        built.client("replica")
    plan = runtime.describe(Experiment("toy", "hierarchical", "bf16", "nvfp4"), no_head | study, 16)
    assert set(plan["servers"]) == {"inner", "target"} and plan["untested"]
    assert "--speculative-draft-model-quantization unquant" in plan["servers"]["inner"]


# --- Profiler ---------------------------------------------------------------------------


class Clock:
    """Deterministic time: a request costs floor + slope * positions past the knee."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TimedEngine(FakeServer):
    def __init__(self, clock, floor, slope, knee):
        super().__init__()
        self.clock, self.floor, self.slope, self.knee = clock, floor, slope, knee
        self.model.next_logits = lambda prefix: [-5.0, 1.0, 0.8, -5.0, -5.0, -5.0, -5.0]  # No EOS.

    def score(self, prefix, candidates, top_k=cycle.TOP_K):
        self.clock.now += self.floor + self.slope * max(0, len(candidates) + 1 - self.knee)
        return super().score(prefix, candidates, top_k)

    def fill(self, prefix, max_tokens, eos):
        self.clock.now += self.floor * max_tokens
        return super().fill(prefix, max_tokens, eos)


def test_profiler_measures_curves_and_sizes_the_buffer():
    clock = Clock()
    widths = [0, 1, 2, 4, 8, 16, 24, 32, 64]
    target = TimedEngine(clock, floor=4e-3, slope=0.2e-3, knee=33)
    replica = TimedEngine(clock, floor=1.5e-3, slope=0.1e-3, knee=9)
    prefixes = [(1, 2), (1, 3, 4)]
    target_rows = profile.measure_widths(target, prefixes, widths, EOS, repetitions=3, clock=clock)
    replica_rows = profile.measure_widths(
        replica, prefixes, widths, EOS, repetitions=3, clock=clock
    )
    assert len(target_rows) == len(prefixes) * 3 * len(widths)
    assert {row["positions"] - row["width"] for row in target_rows} == {1}
    study = {"pilot": {"block_sizes": [4, 8, 16], "buffer_caps": [8, 16, 24, 32, 64]}}
    result = profile.report(
        target_rows,
        replica_rows,
        tolerance=0.10,
        study=study,
        bandwidth_bytes_per_s=8e12,
        target_pass_bytes=15.1e9,
        replica_pass_bytes=5.2e9,
        max_block_size=16,
    )
    assert result["schedule"] == {"block_size": 8, "buffer_cap": 32, "round_budget": None}
    assert result["selected_widths"] == {"target": 32, "replica": 8}
    bound = result["target"]["memory_bound"]
    assert bound["measured_floor_s"] == pytest.approx(4e-3, rel=0.05)
    assert bound["bandwidth_fraction"] == pytest.approx(15.1e9 / 8e12 / 4e-3, rel=0.05)
    assert result["replica"]["memory_bound"]["bandwidth_fraction"] < bound["bandwidth_fraction"]
    assert result["bandwidth_is_nominal"] is True
    json.dumps(result)
    decode = profile.measure_decode(target, prefixes, 16, EOS, clock=clock)
    assert decode["tokens"] == 32 and decode["seconds_per_token"] == pytest.approx(4e-3)
    target_only = profile.report(
        target_rows, None, tolerance=0.10, study={}, bandwidth_bytes_per_s=8e12
    )
    assert target_only["schedule"]["buffer_cap"] == 32 and target_only["replica"] is None
    with pytest.raises(ValueError):
        profile.measure_widths(target, prefixes, [], EOS)


def test_profiler_skips_widths_past_an_early_eos():
    clock = Clock()
    engine = FakeServer()  # The toy model emits EOS once the history reaches 25 tokens.
    rows = profile.measure_widths(engine, [(1,) * 20], [1, 4, 16], EOS, repetitions=1, clock=clock)
    assert {row["width"] for row in rows} == {1, 4}
    assert profile.continuation(engine, (1,) * 20, 16, EOS)[-1] in EOS


def test_dense_middle_tracks_outer_checks_when_both_checkpoints_match(tmp_path):
    experiment = Experiment("toy", "head_to_replica", "bf16", "bf16")
    env = {"TINYML_HIER_MODE": "hier", "TINYML_HIER_TARGET": "org/target"}
    rt, _ = make_runtime(tmp_path, experiment, {"extra_env": env})
    try:
        result = rt.generate(experiment, (1, 2), Schedule(16, 48), 3)
        assert "hierarchy_outer_checks" in result.counters
        assert "replica_verification_accepted" not in result.counters
    finally:
        rt.close()


def test_single_server_hierarchy_reports_scheduler_steps_without_replica_acceptance():
    from types import SimpleNamespace
    e = Experiment("qwen3_8b", "head_to_replica", "bf16", "nvfp4")
    inner = SimpleNamespace(fill=lambda prefix, cap, eos: cycle.Fill(
        tokens=(7,9,8), rounds=1, proposed=15, accepted=1))
    result = cycle.generate(None,inner,e,(1,2),Schedule(16,48),3,frozenset(),hierarchy_worker=True)
    assert result.counters["hierarchy_outer_checks"] == 1
    assert result.counters["scheduler_nominal_draft_slots"] == 15
    assert result.counters["scheduler_nonbonus_tokens"] == 1
    assert "replica_verification_accepted" not in result.counters
    assert "hierarchy_request" in result.stage_seconds
    inner.fill=lambda prefix, cap, eos: cycle.Fill(tokens=(7,), rounds=0)
    one = cycle.generate(None,inner,e,(1,2),Schedule(16,48),1,frozenset(),hierarchy_worker=True)
    assert one.counters["hierarchy_outer_checks"] == 0
