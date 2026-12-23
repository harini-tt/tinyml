from itertools import product

import numpy as np
import pytest

from .task_choice import estimates, get_blocks, panels


def test_envelope_agrees_with_enumeration():
    rng = np.random.default_rng(133)
    parts = list(rng.uniform(.1, 1, size=(3, 1001, 5)))
    choices, speed, index, single, low = estimates(parts)
    denominator = sum(x[:, 0] for x in parts)
    alternatives = np.array([sum(x[:, k+1] for x, k in zip(parts, ks, strict=True)) / denominator
                             for ks in product(range(4), repeat=3)])
    assert speed == pytest.approx(min(alternatives[:, 0]))
    assert speed == pytest.approx(sum(p[0, i+1] for p, i in zip(parts, choices)) / denominator[0])
    assert single == pytest.approx(sum(x[0, index+1] for x in parts) / denominator[0])
    peak = (alternatives[:, 1:] - alternatives[:, :1]).max(0)
    assert low == pytest.approx(speed - np.quantile(peak, .95, method="higher"))


def test_blind_to_prompt_and_seed_identity_within_task():
    data = [dict(model="llama", task="mbpp", method=m, prompt_id=str(i),
                 seed=str(j), seconds=t) for i in range(3) for j in (43, 109)
            for m, t in (("s", 1), ("x", .5 if j == 109 else 3.5),
                         ("y", 1 if i == 0 else 4))]
    names = ["s", "x", "y"]
    seeds, tasks, blocks = get_blocks(data, "llama", names, 100)
    assert seeds == [43, 109] and tasks == ["mbpp"]
    assert np.all(blocks[0][:, 1] == 12)
    assert estimates(blocks)[1] == pytest.approx(2)
    for bad in [data[:-1], data+[data[-1]]]:
        with pytest.raises(AssertionError):
            get_blocks(bad, "llama", names, 100)


def test_controls_enforce_eligible_sets():
    choices = dict(panels("challenges"))
    assert "d4" in choices["s1"] and "d4" not in choices["adapt"]
    assert set(choices["sg"]) == {"direct0", "fd0", "dg"}
    assert {"fdb", "dg", "dbfast"} <= set(choices["adapt"])
    assert "fd1" not in choices["adapt"] and "routeD" not in choices["adapt"]
    assert "routeF" in dict(panels("nested"))["routeS"]
    assert "d4" not in dict(panels("transfer"))["s1"]
