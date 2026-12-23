"""Small arithmetic and alignment tests for the equal-retention reducer."""
import pytest
from .collect_allocation import pair


def trial(error=0., first=.8, second=1.1):
    costs = [[1., .2, first, .1], [1.1, .3, second, .25]]
    scores = {"s1.0": [2.1, .5]}
    row = dict(rid="a", prompt_id="b", dataset="mbpp", token_ids=[0, 5, 9], n=3)
    blocks = [dict(start=0, n=1, prefill=True),
              dict(start=1, n=2, minimum_kl=dict(costs=costs, max_retention_error=error),
                   sums=scores)]
    original = {("a", 0): dict(n=1), ("a", 1): dict(n=2, sums={"s1.0": [2.1, .5]})}
    return row, dict(row), blocks, original


def test_fixed_labels_and_threshold():
    data = trial(second=1.1)
    x = pair(*data)
    assert not data[-1] and x["positions"] == 2
    assert (x["base_after"], x["minimum_after"]) == (1, 0)
    assert x["minimum"] == pytest.approx(1.9)
    assert x["minimum_reverse_on_target"] == pytest.approx(.35)


@pytest.mark.parametrize("kind", ["token", "error", "worse", "old", "offset", "reverse"])
def test_invalid_replay(kind):
    row, target, b, old = trial(second=1.1)
    if kind == "token":
        target["token_ids"] = [0, 5, 8]
    elif kind == "error":
        b[1]["minimum_kl"]["max_retention_error"] = 1e-4
    elif kind == "worse":
        b[1]["minimum_kl"]["costs"][1][2] = 1.2
    elif kind == "old":
        old["a", 1]["sums"]["s1.0"][0] = 2.2
    elif kind == "offset":
        b[1]["start"] = 2
    else:
        b[1]["minimum_kl"]["costs"][1][3] = .32
    with pytest.raises(AssertionError):
        pair(row, target, b, old)
