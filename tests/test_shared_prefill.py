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


@pytest.mark.parametrize("choice", ["bf16-bf16","replica-replica","bf16-replica","replica-bf16"])
def test_dual_forward_prefill_controls_kv_and_features_separately(choice, monkeypatch):
    from contextlib import nullcontext
    from tinyml_sglang.shared_prefill import PrefillFromVerifier
    torch = pytest.importorskip("torch")
    class Qwen3ForCausalLM:
        def __init__(self):
            self.config = SimpleNamespace(hidden_size=2)
            self.model = SimpleNamespace(layers_to_capture=[1])
            self.capture_aux_hidden_states = False
    class Pool:
        start_layer = 0
        layer_num = 1
        def __init__(self):
            self.key, self.value = [torch.zeros((4,1,2),dtype=torch.bfloat16) for _ in range(2)]
        def get_key_buffer(self, layer):
            assert layer == 0
            return self.key
        def get_value_buffer(self, layer):
            assert layer == 0
            return self.value
    def side(offset, slot):
        pool=Pool()
        runner=SimpleNamespace(model=Qwen3ForCausalLM(),runner_ids=slot,token_to_kv_pool=pool)
        def forward(batch, **kwargs):
            assert len(batch.reqs)==1
            pool.key[slot]=offset+1
            pool.value[slot]=offset+2
            return SimpleNamespace(iteration_ids=SimpleNamespace(write_ids=lambda rid:torch.tensor([rid])),
                logits_output=SimpleNamespace(hidden_states=torch.tensor([[offset,offset+1]],dtype=torch.bfloat16)),
                next_token_ids=torch.tensor([offset+2]))
        return SimpleNamespace(model_runner=runner,forward_batch_generation=forward)
    rep,target=side(3,1),side(8,2)
    verifier=SimpleNamespace(worker=target,runner=target.model_runner,_scope=lambda **kw:nullcontext(),
        module=SimpleNamespace(torch=torch,CaptureHiddenMode=SimpleNamespace(FULL="full")))
    monkeypatch.setenv("TINYML_HIER_PREFILL_COMPONENTS",choice)
    monkeypatch.setenv("TINYML_HIER_CHECK_PREFILL_KV","1")
    result=PrefillFromVerifier(rep,verifier).forward_batch_generation(
        SimpleNamespace(reqs=[1],extend_lens=[1]),return_iteration_ids=True,capture_hidden_mode="full")
    kv,hidden=choice.split("-")
    assert result.next_token_ids.tolist()==[10]
    assert result.logits_output.hidden_states[0,0]==(8 if hidden=="bf16" else 3)
    assert rep.model_runner.token_to_kv_pool.key[1,0,0]==(9 if kv=="bf16" else 4)
    assert target.model_runner.token_to_kv_pool.key[2,0,0]==9
    assert not target.model_runner.model.capture_aux_hidden_states
