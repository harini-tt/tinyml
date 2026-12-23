import numpy as np

from .check_intervals import construct_draws
from .task_sensitivity import summarize


def test_paired_intervals_preserve_task_counts():
    tasks = {i: str(i % 2) for i in range(5)}
    weights = construct_draws(list(tasks), tasks)
    assert np.allclose(weights[:, [0, 2, 4]].sum(axis=1), .6)
    assert np.allclose(weights[:, [1, 3]].sum(axis=1), .4)
    assert np.any(weights[:, 0] == 0.)


def test_ratios_of_sums_for_each_precision():
    # First dimension contains two prompts already averaged across seeds.
    x = np.ones((2, 2, 3, 2))
    x[:, 0, 0, 0] = (1, 3)
    x[:, 0, 1, 0] = (2, 3)
    x[:, 0, 2, 0] = (2, 4)
    x[0, 1, 2, 1] = 3
    w = np.array([[.5, .5], [1., 0.], [0., 1.]])
    out = summarize(x, w)
    np.testing.assert_allclose(out[:, 0, 0, 0], [1.25, 2, 1])
    np.testing.assert_allclose(out[:, 0, 1, 0], [1.5, 2, 4/3])
    np.testing.assert_allclose(out[:, 1, 1, 1], [1., 2., 0.])
    np.testing.assert_allclose(out[:, 1, 0, 1], [0., 0., 0.])
