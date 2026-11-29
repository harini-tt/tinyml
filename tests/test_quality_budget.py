import pytest
from tools.engaging.quality_budget import workload_frontier


def test_equal_domain_standardization_and_selection():
    def record(domain, i, sec, passed):
        return dict(dataset=domain, prompt_id=f"{domain}/{i}", correct=passed, latency_s=sec, status="ok")
    reference = [record("math", 0, 20, False), *[record("code", i, 2, True) for i in range(3)]]
    variant = [record("math", 0, 10, True), *[record("code", i, 2, i != 0) for i in range(3)]]
    same = [dict(r, latency_s=r["latency_s"] * 2) for r in reference]
    result = workload_frontier({"bf16": reference, "v": variant, "slow": same}, draws=24)
    v = result["methods"]["v"]
    assert v["speedup_over_bf16"]["estimate"] == pytest.approx(11 / 6)
    assert v["accuracy_difference"]["estimate"] == pytest.approx(1 / 3)
    assert v["flips"]["code"] == {"n": 3, "wins": 0, "losses": 1}
    assert v["lower_95_single"] > v["lower_95_selecting_among_methods"]
    assert result["fastest"]["observed"]["0.01"] == "v"
    assert result["fastest"]["simultaneous_bounds"]["0.03"] == "bf16"
    assert result["observed_nondominated"] == ["v"]
    with pytest.raises(ValueError, match="order"):
        workload_frontier({"bf16": reference, "v": variant[::-1]})
