"""The trace replays in tools/analyze.py, on a request small enough to follow by hand."""

import importlib.util
import json
from pathlib import Path


def load_analyze():
    source = Path(__file__).resolve().parents[1] / "tools" / "analyze.py"
    spec = importlib.util.spec_from_file_location("analyze_under_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_analysis_renders_saved_tables_and_rebuilds_from_measurements(tmp_path, capsys):
    analyze = load_analyze()
    analyze.REPO = tmp_path
    out = tmp_path / "experiments/tables/analysis.json"
    out.parent.mkdir(parents=True)
    saved = '{"rounds": [{"run": "saved"}]}'
    out.write_text(saved)
    analyze.tables = lambda: {"rounds": []}
    analyze.main()
    assert "`saved`" in capsys.readouterr().out
    assert out.read_text() == saved

    measured = {"rounds": [{"run": "measured"}]}
    analyze.tables = lambda: measured
    analyze.main()
    assert "`measured`" in capsys.readouterr().out
    assert json.loads(out.read_text()) == measured
    assert not (tmp_path / "docs").exists()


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


def test_a_request_as_the_tokens_bf16_emitted():
    analyze = load_analyze()
    tokens = analyze.path(request())
    assert [t["rejected"] for t in tokens] == [False, False, False, True, False, False, False, False]
    assert tokens[3]["second"] and len(tokens[3]["doomed"]) == 2


def test_one_fork_without_an_unsure_token_is_the_plain_replay():
    analyze = load_analyze()
    plain = analyze.simulate([request()], budget=9, mean_round=3)
    forked = analyze.simulate_fork([request()], budget=9, threshold=0.25, mean_round=3)  # The gap is 0.3: no fork.
    assert plain == (13, 2, 8)
    assert (forked["drafted"], forked["checks"], forked["committed"]) == plain
    assert forked["forks"] == forked["paired"] == 0


def test_a_fork_commits_what_its_second_sequence_drafted_before_the_check():
    analyze = load_analyze()
    # Budget 9: the fork is in the second round; a third round of three runs both
    # sequences, and the second one drafts the next two true tokens (one round) meanwhile.
    count = analyze.simulate_fork([request()], budget=9, threshold=0.5, mean_round=3)
    assert count == {"drafted": 11, "paired": 3, "checks": 2, "committed": 8, "forks": 1, "used": 1}
    # Budget 6: the check comes at the end of the fork's own round, before the second
    # sequence has drafted anything, so the fork is right and still saves nothing.
    count = analyze.simulate_fork([request()], budget=6, threshold=0.5, mean_round=3)
    assert count == {"drafted": 10, "paired": 0, "checks": 2, "committed": 8, "forks": 1, "used": 1}


def test_a_second_unsure_token_brings_the_check_forward():
    analyze = load_analyze()
    group = request()
    group[0]["margins"] = [9, 0.3, 9, 0.3, 9, 9]  # The fork goes to an accepted token; the rejection is exposed.
    late = analyze.simulate_fork([group], budget=9, threshold=0.5, mean_round=3)
    early = analyze.simulate_fork([group], budget=9, threshold=0.5, minimum=4, mean_round=3)
    assert (late["drafted"], late["paired"], late["used"]) == (13, 6, 0)
    assert (early["drafted"], early["paired"], early["used"]) == (10, 3, 0)
    assert late["committed"] == early["committed"] == 8


def tied_request():
    # BF16's best logit is shared by two tokens at the third position: the replica's
    # token has a gap of 0 there, yet the engine rejected it (BF16's argmax was the other).
    first = {"round_tokens": [3, 3], "drafted": 6, "gaps": [0, 0, 0, 0, 0.5, 0], "second": True, "delta": 0.0,
             "margins": [9, 9, 0.1, 9, 9, 9], "accepted": 2, "committed": 3}
    last = {"round_tokens": [2, 2], "drafted": 4, "gaps": [0, 0, 0, 0], "second": False, "delta": 0.0,
            "margins": [9, 9, 9, 9], "accepted": 4, "committed": 4}
    return [first, last]


def test_an_exact_check_stops_at_a_tie_and_any_threshold_keeps_it():
    analyze = load_analyze()
    row = tied_request()[0]
    assert analyze.kept(row, 0.0) == 2 and analyze.rejected_at(row) == 2  # The engine's own count.
    assert analyze.kept(row, analyze.TIES) == 4  # Ties kept: up to the first real gap.
    assert analyze.kept(row, 0.5) == 6
    assert analyze.rejected_at(tied_request()[1]) is None


def test_keeping_ties_in_the_replay_removes_only_tie_rejections():
    analyze = load_analyze()
    # As run: 6 drafted for 3 committed, then 4. With ties kept the rejection is gone, and
    # the 7 tokens fill one buffer (it reaches 6 only at the end of the fourth round).
    assert analyze.simulate([tied_request()], budget=6) == (10, 2, 7)
    assert analyze.simulate([tied_request()], budget=6, ties=True) == (7, 1, 7)
    # The first request's rejection is a real one (gap 1.0), so keeping ties changes nothing.
    assert analyze.simulate([request()], budget=6, ties=True) == analyze.simulate([request()], budget=6)


def test_exact_ties_and_relaxed_stops_follow_runtime_decisions():
    analyze = load_analyze()
    row = {"drafted": 3, "accepted": 0, "delta": 0.0, "gaps": [0., .125, 0.],
           "argmax_matches": [False, False, True], "stop_mismatches": [False, True, False]}
    assert analyze.kept(row, 0.0) == 0
    assert analyze.kept(row, 1.0) == 1
    assert analyze.kept(dict(row, accepted=1, delta=1.), 0.0) == 0
