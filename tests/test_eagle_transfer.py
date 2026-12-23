"""CPU checks of the actual STEVE worker loop with deterministic fake EAGLE and BF16 runners."""

from types import SimpleNamespace as NS
import sys
import pytest
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sglang_plugin"))
from tinyml_sglang.eagle_hier import build_eagle
from tinyml_sglang.worker import Verifier


class Inner:
    def forward_batch_generation(self, batch, *a):
        # Shared virtual positions. Simulate an inner chain checked by the replica.
        offset = int(batch.seq_lens[0]) - 7
        x = self.tokens[offset : offset + 4]
        self.saved = (torch.arange(4) + offset)[:, None].expand(4, 3 * 4096)
        return NS(
            next_token_ids=x,
            accept_lens=torch.tensor([len(x)]),
            new_seq_lens=batch.seq_lens + len(x),
            next_draft_input=NS(bonus_tokens=x[-1:]),
        )


@pytest.mark.parametrize("delta", [0, 1])
@pytest.mark.parametrize("j", [0, 1, 3, 4, 7, 8, 10, None])
@pytest.mark.parametrize("limit", [1, 3, 9, 12, 15])
def test_rollback(monkeypatch, delta, j, limit):
    m = NS(torch=torch)
    e = NS(ForwardMode=NS(DECODE=0))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.speculative",
        NS(dflash_worker_v2=m, eagle_worker_v2=e, eagle_utils=None),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", NS(get_spec=None))
    cls = build_eagle(Inner)
    a = object.__new__(cls)
    a.speculative_num_steps = 3
    a.scratch = a.speculative_num_draft_tokens = 4
    a.width = 12
    a.audit = a.features = None
    a.forced = {}
    a.tokens = torch.arange(2, 19)
    a.tokens[10] = 24
    a.v = Verifier(a, m, dict(width=12, delta=delta), None, None)
    a.v.record = lambda **kw: None

    def verify(batch, start, cpu, ids):
        n = min(limit, 11)
        assert ids[0, 0] == 1 and torch.equal(ids[0, 1:n], a.tokens[: n - 1])
        logits = torch.zeros(12, 30)
        logits[torch.arange(12), a.tokens[:12]] = 2.0
        if j is not None:
            logits[j, 29] = 2.5
        return logits[None]

    a.v.verify = verify
    calls = []

    def fix(batch, result, start, cpu, out, k, left, anchor):
        assert left == k and a.features[k, 0] == k
        calls.append(k)
        return NS(bonus_tokens=out[k : k + 1])

    a.reextend = fix
    mode = NS(is_idle=lambda: False, is_extend=lambda: False)
    req = NS(
        output_ids=[1],
        kv=NS(kv_allocated_len=30),
        rid="test",
        sampling_params=NS(max_new_tokens=limit + 1, stop_token_ids=[24]),
    )
    b = NS(
        forward_mode=mode,
        reqs=[req],
        is_extend_in_batch=False,
        seq_lens=torch.tensor([7]),
        seq_lens_cpu=None,
        sampling_info=NS(is_all_greedy=True),
        spec_info=NS(bonus_tokens=torch.tensor([1])),
    )
    pubs = []
    res = a.forward_batch_generation(b, pubs.append)
    expected = a.tokens[: min(limit, 11)].tolist()
    if j is not None and j < len(expected) and (not delta or j == 10):
        expected = expected[:j] + [29]
        assert calls == [j]
    assert res.next_token_ids[: len(expected)].tolist() == expected
    assert (
        res.accept_lens.item() == len(expected)
        and res.next_draft_input.bonus_tokens.item() == expected[-1]
    )
    assert len(pubs) == 1 and pubs[0].item() == 7 + len(expected)


def test_eagle_replica_embedding():
    from tinyml_sglang.plugin import eagle_replica_embedding

    embed = NS(shape=(151936, 4096))
    target = NS(model=NS(embed_tokens=NS(weight=embed)), lm_head=NS())
    draft = NS(
        load_lm_head_from_target=False,
        config=NS(draft_vocab_size=32000),
        lm_head=NS(weight=NS(shape=(32000, 4096))),
    )
    worker = NS(
        speculative_algorithm=NS(is_eagle3=lambda: True),
        target_worker=NS(model_runner=NS(model=target)),
        draft_runner=NS(model=draft),
    )
    assert eagle_replica_embedding(None, worker) == (embed, None)
    draft.load_lm_head_from_target = True
    with pytest.raises(ValueError):
        eagle_replica_embedding(None, worker)
    target.lm_head.weight = "unpacked"
    assert eagle_replica_embedding(lambda w: "stock", worker) == "stock"
