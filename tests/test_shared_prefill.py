from types import SimpleNamespace
import pytest
from tinyml_sglang.shared_prefill import copy_prompt_kv, shared_prefill_target


def test_prompt_copy_translates_slots_and_preserves_the_verifier():
    torch = pytest.importorskip("torch")

    def pool():
        keys = [
            torch.arange(12, dtype=torch.bfloat16).view(6, 1, 2) + offset
            for offset in (0, 30)
        ]
        vals = [k + 80 for k in keys]
        return SimpleNamespace(
            start_layer=0,
            layer_num=2,
            get_key_buffer=keys.__getitem__,
            get_value_buffer=vals.__getitem__,
        ), keys + vals

    source, src = pool()
    destination, dst = pool()
    before = [r.clone() for r in src]
    for row in dst:
        row.fill_(-2)
    slots = torch.tensor([1, 4])
    other = torch.tensor([3, 2])
    copy_prompt_kv(torch, source, destination, slots, other, verify=True)
    for old, a, b in zip(before, src, dst):
        assert torch.equal(old, a)
        assert torch.equal(b[other], a[slots])
        assert bool((b[[0, 1, 4, 5]] == -2).all())
    with pytest.raises(ValueError, match="independent"):
        copy_prompt_kv(torch, source, source, slots, other, verify=True)
    with pytest.raises(ValueError, match="Repeated"):
        copy_prompt_kv(
            torch, source, destination, slots, torch.tensor([3, 3]), verify=True
        )


def test_stock_worker_restored_if_prefill_fails():
    original = object()
    owner = SimpleNamespace(_target_worker=original)
    with pytest.raises(RuntimeError, match="injected"):
        with shared_prefill_target(owner, object()):
            assert owner._target_worker is not original
            raise RuntimeError("injected")
    assert owner._target_worker is original


def test_short_prefill_promotion_needs_every_threshold_in_both_orders():
    import pytest
    from tools.engaging.prefill_panel import qualifies
    def vals(gain):
        return {"seeded_vs_ordinary":{"completion":{"all":{"completion_time_speedup":{"estimate":gain}}}}}
    row = {"4096-cold":vals(1.2),"natural-cold":vals(.98),"natural-primed":vals(1.1)}
    assert qualifies({"forward":row,"reverse":row})
    assert not qualifies({"forward":row, "reverse":{**row,"natural-primed":vals(.94)}})
    with pytest.raises(ValueError, match="Both"):
        qualifies({"forward":row})
