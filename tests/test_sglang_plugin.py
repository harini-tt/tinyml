"""CPU checks for the SGLang plugin seam (no SGLang, no GPU): the entry point is inert
unless enabled, hooks only the DFlash worker, and the subclass adds nothing to it."""

import logging
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sglang_plugin"))

from tinyml_sglang import plugin, worker  # noqa: E402


class Algorithm:
    def __init__(self, dflash: bool):
        self._dflash = dflash

    def is_dflash(self) -> bool:
        return self._dflash


class StockWorker:
    def __init__(self, server_args, gpu_id, nccl_port, target_worker):
        self.constructed_with = (server_args, gpu_id, nccl_port, target_worker)

    def forward_batch_generation(self, batch):
        return ("stock", batch)


def test_mode_is_off_unless_set_and_rejects_unknown_values():
    for value in ("", "0", "off", "None", "  "):
        assert plugin.selected_mode({plugin.MODE_ENV: value}) is None
    assert plugin.selected_mode({}) is None
    assert plugin.selected_mode({plugin.MODE_ENV: " Passthrough "}) == "passthrough"
    with pytest.raises(ValueError, match="expected one of"):
        plugin.selected_mode({plugin.MODE_ENV: "hierarchical-typo"})


def test_register_is_inert_when_off_and_hooks_create_worker_when_on(monkeypatch):
    registered = []
    hook_registry = types.ModuleType("sglang.srt.plugins.hook_registry")
    hook_registry.HookType = types.SimpleNamespace(AROUND="around")
    hook_registry.HookRegistry = types.SimpleNamespace(
        register=lambda target, hook, hook_type: registered.append((target, hook, hook_type))
    )
    for name in ("sglang", "sglang.srt", "sglang.srt.plugins"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", hook_registry)

    monkeypatch.delenv(plugin.MODE_ENV, raising=False)
    plugin.register()
    assert registered == []  # An installed plugin never changes a stock server.

    monkeypatch.setenv(plugin.MODE_ENV, "passthrough")
    plugin.register()
    assert registered == [(plugin.CREATE_WORKER, plugin.create_worker, "around")]


def test_create_worker_hook_only_wraps_dflash_and_only_when_enabled(monkeypatch):
    original = lambda algorithm, server_args: StockWorker  # noqa: E731

    monkeypatch.delenv(plugin.MODE_ENV, raising=False)
    assert plugin.create_worker(original, Algorithm(dflash=True), None) is StockWorker

    monkeypatch.setenv(plugin.MODE_ENV, "passthrough")
    assert plugin.create_worker(original, Algorithm(dflash=False), None) is StockWorker
    wrapped = plugin.create_worker(original, Algorithm(dflash=True), None)
    assert wrapped is not StockWorker and issubclass(wrapped, StockWorker)
    assert wrapped.tinyml_hier_mode == "passthrough"


def test_hierarchy_leaves_the_plain_dflash_baseline_alone(monkeypatch):
    original = lambda algorithm, server_args: StockWorker  # noqa: E731
    monkeypatch.setenv(plugin.MODE_ENV, "hier")
    monkeypatch.setenv("TINYML_HIER_TARGET", "Qwen/Qwen3-8B")
    replica = types.SimpleNamespace(model_path="checkpoints/sglang/qwen3_8b-replica-nvfp4-a16")
    target = types.SimpleNamespace(model_path="Qwen/Qwen3-8B")
    # A replica server becomes the hierarchy; DFlash straight onto the target stays stock.
    assert plugin.create_worker(original, Algorithm(dflash=True), replica) is not StockWorker
    assert plugin.create_worker(original, Algorithm(dflash=True), target) is StockWorker
    # A relaxed hierarchy's baseline is DFlash with the same relaxed accept test.
    monkeypatch.setenv(worker.DELTA_ENV, "1.0")
    baseline = plugin.create_worker(original, Algorithm(dflash=True), target)
    assert baseline is not StockWorker and baseline.tinyml_hier_mode == "relaxed"
    assert plugin.create_worker(original, Algorithm(dflash=True), replica).tinyml_hier_mode == "hier"
    monkeypatch.setenv(worker.DELTA_ENV, "0")
    assert plugin.create_worker(original, Algorithm(dflash=True), target) is StockWorker
    monkeypatch.delenv(worker.DELTA_ENV)
    # The relaxed baseline is meant for the target server, so it still applies there.
    monkeypatch.setenv(plugin.MODE_ENV, "relaxed")
    assert plugin.create_worker(original, Algorithm(dflash=True), target) is not StockWorker
    assert not plugin.serves_the_target(types.SimpleNamespace(model_path="x"), {})


def test_verifier_settings_and_graph_width():
    env = {worker.TARGET_ENV: " Qwen/Qwen3-32B ", worker.BUFFER_ENV: "64"}
    config = worker.settings(env)
    # One verify pass scores the last committed token plus K candidates.
    assert config == {"target": "Qwen/Qwen3-32B", "revision": None, "buffer": 64,
                      "width": 65, "attention": None, "delta": 0.0, "margin": None}
    assert worker.settings({worker.TARGET_ENV: "p"})["buffer"] == 32
    with pytest.raises(ValueError, match="BF16 verifier checkpoint"):
        worker.settings({})
    with pytest.raises(ValueError, match="positive number"):
        worker.settings({worker.TARGET_ENV: "p", worker.BUFFER_ENV: "0"})
    # Only leaves the running SGLang actually has are overridden.
    assert worker.width_override({"speculative_num_draft_tokens": 16}, 65) == {
        "speculative_num_draft_tokens": 65
    }
    both = {"speculative_num_draft_tokens": 16, "max_speculative_num_draft_tokens": 16}
    assert worker.width_override(both, 33) == dict.fromkeys(both, 33)


def test_acceptance_rule_matches_the_reference_decoder():
    # Row i holds the verifier's argmax for the position candidate i fills.
    assert worker.accepted_prefix([5, 6, 7], [5, 6, 7], [False] * 3) == 3
    assert worker.accepted_prefix([5, 9, 7], [5, 6, 7], [False] * 3) == 1  # Stops at the first miss.
    assert worker.accepted_prefix([9, 6, 7], [5, 6, 7], [False] * 3) == 0
    # Relaxed: a near-miss within delta is kept, a far miss still ends the run.
    assert worker.accepted_prefix([5, 9, 8], [5, 6, 7], [False, True, False]) == 2
    # The reference decoder agrees on the exact rule (decoding.verify, delta = 0).
    from decoding import verify

    def row(top):
        return [1.0 if token == top else 0.0 for token in range(10)]

    for candidates, best in (([5, 6, 7], [5, 6, 7]), ([5, 9, 7], [5, 6, 7]), ([9, 6, 7], [5, 6, 7])):
        reference = verify(tuple(candidates), [row(t) for t in best] + [row(0)], frozenset())
        assert reference.accepted == worker.accepted_prefix(candidates, best, [False] * 3)


def test_relaxed_predict_forgives_only_near_misses():
    torch = pytest.importorskip("torch")
    block, vocab = 4, 6
    candidates = torch.tensor([[1, 2, 3, 4]])  # committed token, then three drafts
    logits = torch.zeros((block, vocab))
    logits[0, 2] = 5.0                     # row 0 agrees with draft 2
    logits[1, 5] = 5.0; logits[1, 3] = 4.6  # row 1 prefers 5; draft 3 is 0.4 behind
    logits[2, 0] = 5.0; logits[2, 4] = 1.0  # row 2 prefers 0; draft 4 is far behind
    logits[3, 1] = 5.0                     # bonus row
    exact = worker.relaxed_predict(torch, candidates, logits.clone(), 1, block, 0.0)
    assert exact.tolist() == [[2, 5, 0, 1]]  # delta 0 is the plain argmax
    relaxed = worker.relaxed_predict(torch, candidates, logits.clone(), 1, block, 0.5)
    # Row 1's near-miss becomes the draft; row 2 keeps the true argmax (the correction);
    # the bonus row is untouched.
    assert relaxed.tolist() == [[2, 3, 0, 1]]


def test_relaxed_mode_changes_only_the_accept_test(monkeypatch):
    torch = pytest.importorskip("torch")
    seen = {}

    class Stock(StockWorker):
        block_size = 2

        def _can_skip_verify_logits(self, batch, sampling_info):
            return True

        def _accept_block(self, **kwargs):
            seen.update(kwargs)
            return "accepted"

    monkeypatch.setitem(sys.modules, Stock.__module__ + ".torchshim", None)
    monkeypatch.setattr(sys.modules[Stock.__module__], "torch", torch, raising=False)
    monkeypatch.setenv(worker.DELTA_ENV, "0.5")
    relaxed = worker.build_worker_class(Stock, "relaxed")("args", 0, 1, "target")
    assert relaxed._hier_verifier is None  # No third model in this mode.
    assert relaxed._can_skip_verify_logits(None, None) is False
    logits = torch.tensor([[0.0, 1.0, 0.8], [3.0, 0.0, 0.0]])
    assert relaxed._accept_block(
        candidates=torch.tensor([[0, 2]]), next_token_logits=logits, bs=1
    ) == "accepted"
    assert seen["target_predict"].tolist() == [[2, 0]]  # Draft 2 was 0.2 behind: forgiven.
    # Any other mode leaves the stock accept alone.
    seen.clear()
    plain = worker.build_worker_class(Stock, "passthrough")("args", 0, 1, "target")
    assert plain._can_skip_verify_logits(None, None) is True
    plain._accept_block(candidates=torch.tensor([[0, 2]]), next_token_logits=logits, bs=1)
    assert "target_predict" not in seen


def test_verifier_loads_unquantized_even_with_a_quantized_drafter():
    # SGLang resolves a draft model's quantization from this list, last entry first.
    def resolved(args, name):
        for _, declared in reversed(getattr(args, "_resolved_overrides", None) or ()):
            if name in declared:
                return declared[name]
        return getattr(args, name)

    args = types.SimpleNamespace(speculative_draft_model_quantization="compressed-tensors")
    args._resolved_overrides = [("model", {"speculative_draft_model_quantization": "compressed-tensors"})]
    with worker.unquantized_draft(args):
        assert resolved(args, "speculative_draft_model_quantization") is None
    # The drafter's own setting is back afterwards, also when the build fails.
    assert resolved(args, "speculative_draft_model_quantization") == "compressed-tensors"
    with pytest.raises(RuntimeError):
        with worker.unquantized_draft(args):
            raise RuntimeError("load failed")
    assert len(args._resolved_overrides) == 1
    bare = types.SimpleNamespace(speculative_draft_model_quantization="compressed-tensors")
    with worker.unquantized_draft(bare):
        assert resolved(bare, "speculative_draft_model_quantization") is None
    assert not hasattr(bare, "_resolved_overrides")


def test_early_verification_triggers_on_an_unsure_replica_token():
    # Unset: never stop early and never compute gaps. 0: count gaps, never stop early.
    assert worker.settings({worker.TARGET_ENV: "p"})["margin"] is None
    assert worker.settings({worker.TARGET_ENV: "p", worker.MARGIN_ENV: "0"})["margin"] == 0.0
    assert worker.settings({worker.TARGET_ENV: "p", worker.MARGIN_ENV: "0.5"})["margin"] == 0.5
    with pytest.raises(ValueError):
        worker.settings({worker.TARGET_ENV: "p", worker.MARGIN_ENV: "-1"})
    assert not worker.unsure([0.0, 3.0], None) and not worker.unsure([0.0, 3.0], 0.0)
    assert worker.unsure([3.0, 0.25, 5.0], 0.5)
    assert not worker.unsure([3.0, 0.5, 5.0], 0.5)  # At the threshold is sure enough.
    assert not worker.unsure([], 0.5)


def test_margin_tally_counts_only_judged_tokens():
    assert [worker.margin_bucket(m) for m in (0.0, 0.25, 0.75, 1.0, 3.9, 4.0, 40.0)] == [0, 1, 2, 3, 4, 5, 5]
    histogram = [[0, 0] for _ in worker.MARGIN_LABELS]
    # Five tokens drafted; BF16 accepted two and rejected the third. The last two were
    # never judged.
    worker.tally_margins(histogram, [5.0, 0.25, 0.0, 0.0, 9.0], accepted=2, rejected=True)
    assert histogram == [[0, 1], [1, 0], [0, 0], [0, 0], [0, 0], [1, 0]]
    # A fully accepted buffer adds only agreements.
    worker.tally_margins(histogram, [0.0, 1.5], accepted=2, rejected=False)
    assert histogram == [[1, 1], [1, 0], [0, 0], [1, 0], [0, 0], [1, 0]]


def test_stopwatch_measures_only_when_enabled():
    syncs = []
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: syncs.append(1)))
    off = worker.Stopwatch(fake, enabled=False)
    with off.phase("verify"):
        pass
    assert syncs == [] and off.summary() == ""  # Off: no GPU waits, nothing recorded.
    on = worker.Stopwatch(fake, enabled=True)
    for _ in range(2):
        with on.phase("verify"):
            pass
    assert len(syncs) == 4 and on.calls == {"verify": 2}
    assert on.summary().startswith("verify ") and "(median " in on.summary()
    assert on.summary().endswith(") x 2")


def test_inner_budget_leaves_room_for_one_more_block_and_respects_the_request():
    # Width 33, block 16: stop once 17 tokens exist, so a further full block still fits.
    assert worker.inner_budget(33, 16, remaining=500) == 17
    assert worker.inner_budget(65, 16, remaining=500) == 49
    assert worker.inner_budget(65, 16, remaining=5) == 5  # Never past the request's budget.
    assert worker.inner_budget(17, 16, remaining=500) == 1
    assert worker.settings({worker.TARGET_ENV: "p", worker.DELTA_ENV: "0.5"})["delta"] == 0.5
    for bad in ("-1", "inf", "nan"):
        with pytest.raises(ValueError):
            worker.settings({worker.TARGET_ENV: "p", worker.DELTA_ENV: bad})


def test_build_mode_adds_the_verifier_after_the_stock_steps(monkeypatch):
    calls = []

    class Stock(StockWorker):
        _hosts_draft = True

        def alloc_memory_pool(self, *args, **kwargs):
            calls.append(("stock", "alloc", kwargs))

        def init_attention_backends(self):
            calls.append(("stock", "attention"))

        def init_cuda_graphs(self):
            calls.append(("stock", "graphs"))

    class FakeVerifier:
        @classmethod
        def build(cls, owner, module, **arguments):
            calls.append(("verifier", "build", sorted(arguments)))
            return cls()

        def alloc_memory_pool(self, *args, **kwargs):
            calls.append(("verifier", "alloc", kwargs))

        def init_attention_backends(self):
            calls.append(("verifier", "attention"))

        def init_cuda_graphs(self):
            calls.append(("verifier", "graphs"))

    monkeypatch.setattr(worker, "Verifier", FakeVerifier)
    cls = worker.build_worker_class(Stock, "build")
    built = cls(server_args="args", gpu_id=0, nccl_port=1, target_worker="target")
    built.alloc_memory_pool(memory_pool_config="cfg")
    built.init_attention_backends()
    built.init_cuda_graphs()
    assert calls == [
        ("verifier", "build", ["gpu_id", "nccl_port", "server_args", "target_worker"]),
        ("stock", "alloc", {"memory_pool_config": "cfg"}),
        ("verifier", "alloc", {"memory_pool_config": "cfg"}),
        ("stock", "attention"), ("verifier", "attention"),
        ("stock", "graphs"), ("verifier", "graphs"),
    ]
    # Passthrough never builds one.
    calls.clear()
    worker.build_worker_class(Stock, "passthrough")("args", 0, 1, "target").init_cuda_graphs()
    assert calls == [("stock", "graphs")]


def test_passthrough_worker_keeps_the_scheduler_contract(caplog):
    cls = worker.build_worker_class(StockWorker, "passthrough")
    with caplog.at_level(logging.WARNING):
        # The scheduler constructs it with keywords (managers/scheduler.py:1131-1139).
        built = cls(server_args="args", gpu_id=0, nccl_port=1, target_worker="target")
    assert built.constructed_with == ("args", 0, 1, "target")
    assert built.forward_batch_generation("batch") == ("stock", "batch")
    assert "HierDFlashWorker constructed over StockWorker" in caplog.text
