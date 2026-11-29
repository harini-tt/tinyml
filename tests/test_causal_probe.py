import pytest
import torch
from tinyml_sglang.causality import intervention


@pytest.mark.parametrize("leak", [False, True])
def test_counterfactual_with_reused_graph_output(leak):
    ids = torch.tensor([[1, 3, 2, 4, 8, 7]])
    original = ids.clone()
    storage = torch.zeros(1, 6, 32)

    def forward():
        scores = torch.nn.functional.one_hot(ids, 32).float()
        data = scores.cumsum(1)
        if leak:
            data += scores.sum(1, keepdim=True)
        storage.copy_(data)
        return storage

    baseline = forward()[0].clone()
    restored, row = intervention(forward, ids, forward()[0], 2, [0, 2])
    assert torch.equal(restored, baseline) and torch.equal(ids, original)
    assert row["duplicate"]["max_abs"] == 0 and row["restored"]["max_abs"] == 0
    assert (row["future_effect_on_prefix"]["max_abs"] > 0) == leak
    assert (row["self_effect_on_prefix"]["max_abs"] > 0) == leak
    assert (
        row["self_effect_at_cut"]["max_abs"] > 0
        and row["future_effect_on_suffix"]["max_abs"] > 0
    )


def test_clean_window_scores_saved_tokens_and_restores_input_and_kv():
    from tinyml_sglang.causality import clean_window

    ids = torch.tensor([[1, 2, 3]])
    original = ids.clone()
    scratch = torch.zeros(1, 3, 8)

    def forward():
        scratch.copy_(torch.nn.functional.one_hot(ids, 8))
        return scratch

    target = dict(ids=[4, 5, 6], rows=[dict(cut=1, focus=[2, 5])])
    restored, row = clean_window(forward, ids, target)
    assert row["scores"][0]["best"] == 5
    assert row["scores"][0]["focus_scores"] == {"2": 0.0, "5": 1.0}
    assert row["duplicate"]["max_abs"] == 0
    assert torch.equal(ids, original) and restored.argmax(-1).tolist() == [1, 2, 3]
