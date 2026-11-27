"""The trace replays in tools/analyze.py, on a request small enough to follow by hand."""

import importlib.util
from pathlib import Path


def load_analyze():
    source = Path(__file__).resolve().parents[1] / "tools" / "analyze.py"
    spec = importlib.util.spec_from_file_location("analyze_under_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def request():
    # First check: two rounds of three tokens; BF16 rejects the fourth token, where the
    # replica was unsure (gap 0.3), and takes the replica's second choice.
    first = {"round_tokens": [3, 3], "drafted": 6, "gaps": [0, 0, 0, 1.0, 0, 0], "second": True,
             "margins": [9, 9, 9, 0.3, 9, 9], "accepted": 3, "committed": 4}
    # Second check: two rounds of two tokens, all accepted; the answer ends.
    last = {"round_tokens": [2, 2], "drafted": 4, "gaps": [0, 0, 0, 0], "second": False,
            "margins": [9, 9, 9, 9], "accepted": 4, "committed": 4}
    return [first, last]


def test_kept_prefix_under_a_threshold():
    analyze = load_analyze()
    row = request()[0]
    assert [analyze.kept(row, d) for d in (0.0, 0.5, 1.0)] == [3, 3, 6]


def test_a_request_splits_into_accepted_runs_and_rejections():
    analyze = load_analyze()
    first, last = analyze.streams(request())
    assert [gap for gap, _ in first["tokens"]] == [9, 9, 9] and first["tokens"][2][1]  # A round ends there.
    assert first["rejected"] == (0.3, False) and len(first["doomed"]) == 2 and first["second"]
    assert len(last["tokens"]) == 4 and last["rejected"] is None


def test_replaying_the_schedule_that_ran_gives_the_run_back():
    analyze = load_analyze()
    # Drafted 6 + 4, two checks, committed (3 + BF16's token) + 4.
    assert analyze.simulate([request()], budget=6) == (10, 2, 8)


def test_a_branch_on_the_second_choice_keeps_the_buffer():
    analyze = load_analyze()
    # The rejection is survived: nothing is drafted twice, and the same 8 tokens commit.
    assert analyze.simulate([request()], budget=6, branch=0.5) == (8, 2, 8)
    # A branch only where the replica is even less sure does not cover a gap of 0.3.
    assert analyze.simulate([request()], budget=6, branch=0.25) == (10, 2, 8)


def test_checking_at_an_unsure_token_cuts_the_tail_short():
    analyze = load_analyze()
    group = request()
    group[0]["round_tokens"] = [4, 2]  # The unsure token now ends a round.
    # Check right after it: 4 drafted and 4 committed, then the 4 remaining tokens.
    assert analyze.simulate([group], budget=6, unsure=0.5) == (8, 2, 8)


def test_exact_ties_and_relaxed_stops_follow_runtime_decisions():
    analyze = load_analyze()
    row = {"drafted": 3, "accepted": 0, "delta": 0.0, "gaps": [0., .125, 0.],
           "argmax_matches": [False, False, True], "stop_mismatches": [False, True, False]}
    assert analyze.kept(row, 0.0) == 0
    assert analyze.kept(row, 1.0) == 1
    assert analyze.kept(dict(row, accepted=1, delta=1.), 0.0) == 0
