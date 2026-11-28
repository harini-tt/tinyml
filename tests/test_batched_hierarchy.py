from types import SimpleNamespace

import pytest
import torch

from tinyml_sglang.batched import verified_rows, fixed_round_step


def test_stops_rejections_and_caps_are_per_lane():
    c = torch.tensor(
        [[4, 5, 9, 7], [4, 5, 9, 7], [4, 5, 9, 7], [4, 5, 9, 7], [4, 5, 9, 7]]
    )
    b = c.clone()
    b[1, 1] = 8
    b[4, 0] = 9
    out, n, a, limit = verified_rows(
        c,
        b,
        torch.tensor([4, 4, 4, 1, 4]),
        torch.tensor([4, 4, 2, 4, 4]),
        [{9}, {9}, {7}, {4}, {9}],
    )
    assert n.tolist() == [3, 2, 2, 1, 1]
    assert a.tolist() == [3, 1, 2, 1, 0]
    assert limit.tolist() == [3, 3, 2, 1, 3]
    assert out.tolist() == [
        [4, 5, 9, 0],
        [4, 8, 0, 0],
        [4, 5, 0, 0],
        [4, 0, 0, 0],
        [9, 0, 0, 0],
    ]


def test_native_unequal_rounds_and_corrected_next_bonus():
    # Lanes start at different offsets, fill at different rates, and have different caps.
    cfg = dict(width=4, delta=0.0, margin=None, trace=None)
    first = SimpleNamespace(bonus_tokens=torch.tensor([20, 21]), nxt_kv_lens_sum=88)
    reqs = [
        SimpleNamespace(
            sampling_params=SimpleNamespace(max_new_tokens=m, stop_token_ids=[t]),
            output_ids=[0],
            rid=str(t),
        )
        for m, t in [(10, 99), (3, 88)]
    ]
    batch = SimpleNamespace(
        reqs=reqs,
        spec_info=first,
        seq_lens_cpu=torch.tensor([7, 11]),
        seq_lens=torch.tensor([7, 11]),
    )

    def verify(b, starts, host, ids):
        assert starts.tolist() == host.tolist() == [7, 11]
        assert ids.tolist() == [[20, 2, 3, 4], [21, 6, 7, 8]]
        best = torch.tensor([[2, 9, 4, 0], [6, 7, 8, 0]])
        return torch.nn.functional.one_hot(best, 10).float()

    verifier = SimpleNamespace(
        config=cfg,
        verify=verify,
        module=SimpleNamespace(ForwardMode=SimpleNamespace(DECODE=42)),
    )
    owner = SimpleNamespace(
        _hier_verifier=verifier,
        block_size=2,
        _seen_hier_batches=set(),
        _make_next_draft_input_decode=lambda **k: SimpleNamespace(**k),
    )
    calls = []

    def forward(b):
        ix = len(calls)
        assert b.seq_lens.tolist() == b.seq_lens_cpu.tolist() == [[7, 11], [9, 12]][ix]
        calls.append(True)
        lens = torch.tensor(([2, 1], [1, 2])[ix])
        emitted = torch.tensor(([2, 3, 6, 9], [4, 0, 7, 8])[ix])
        return SimpleNamespace(
            accept_lens=lens,
            next_token_ids=emitted,
            next_draft_input=SimpleNamespace(),
            new_seq_lens=b.seq_lens + lens,
        )

    sent = []
    result = fixed_round_step(
        owner, batch, forward, 2, lambda lens: sent.append(lens.tolist())
    )
    assert result.next_token_ids.tolist() == [2, 9, 0, 0, 6, 7, 0, 0]
    assert result.accept_lens.tolist() == [2, 2]
    assert result.next_draft_input.bonus_tokens.tolist() == [9, 7]
    assert sent == [[9, 13]] and len(calls) == 2


def test_asynchronous_replacement_requires_one_request_to_change_partners():
    from tools.engaging.lane_arrivals import check_turnover
    import pytest

    rows = [
        dict(request_ids=[r], generation_budget=len(ids), token_ids=ids)
        for r,ids in (("a",[8,4,3]),("b",[7,2]),("c",[5,1]))
    ]
    def cycle(r, start, left, candidate, correct):
        return dict(request=r, start=start, batch_size=2, remaining=left,
                    candidates=[candidate], best=[correct], accepted=int(candidate==correct), emitted=[correct])
    trace = [cycle("a",10,2,2,4),cycle("b",12,1,2,2),
             cycle("a",11,1,3,3),cycle("c",14,1,1,1)]
    assert check_turnover(rows, trace)["requests_with_new_partners"] == 1
    for cycle_record in trace[2:]:
        cycle_record["batch_size"] = 1
    with pytest.raises(ValueError, match="replacement partner"):
        check_turnover(rows, trace)
