from copy import deepcopy
from tools.engaging.verifier_margin import describe, plan_interventions


def test_native_gap_coverage_uses_shared_histories(monkeypatch):
    monkeypatch.setattr("tools.engaging.verifier_margin.check_records", lambda *args: None)
    monkeypatch.setattr("tools.engaging.verifier_margin.check_trace", lambda *args: {"checks": 2})
    def row(pid, ids):
        return dict(prompt_id=pid, token_ids=ids, request_ids=[pid], dataset="math", latency_s=1.)
    fast = [row("a",[1,2,3,4]), row("b",[1,2,8,4]), row("c",[1,2,3,4])]
    plain = [row("a",[1,2,5,4]), row("b",[1,2,3,4]), row("c",[4,2,3,4])]
    trace = deepcopy(fast)
    trace[1]["token_ids"][1] = 9
    events = [dict(request=r["prompt_id"], committed=3, bf16_margins=[0.,.125,.5]) for r in trace]
    plan = plan_interventions({"plain":plain, "fast":fast, "traced":trace}, events)
    obs = []
    for p in plan["probes"]:
        obs.append(dict(prompt_id=p["prompt_id"],position=p["position"],roles=p["roles"],
                        cold_token=p.get("plain",p["traced"]),seconds=.01,cached_tokens=0))
    case = describe(plan,obs)
    assert plan["visible"] == 12
    assert plan["traced_equals_fast"] == 2
    assert case["advance"] is None
    assert case["unattributable_first"] == 2
    relevant = case["outcomes"][1]
    assert (relevant["caught"], relevant["recovered"], relevant["first_differences"]) == (1,1,3)
    assert relevant["trigger_positions"] == 6
    assert relevant["controls"] == 1
