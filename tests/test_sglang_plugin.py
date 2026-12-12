"""CPU checks for the SGLang plugin seam (no SGLang, no GPU): the entry point is inert
unless enabled, hooks only the DFlash worker, and the subclass adds nothing to it."""

import logging
import json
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
    # One verify pass feeds [bonus, tokens[0..count-2]] (count positions) -> width == buffer.
    assert config == {
        "target": "Qwen/Qwen3-32B", "revision": None, "buffer": 64,
        "width": 64, "attention": None, "delta": 0.0, "margin": None,
        "risk_cap": None, "risk_min_tokens": 16, "pipeline": True, "trace": None,
    }
    assert worker.settings({worker.TARGET_ENV: "p"})["buffer"] == 32
    assert worker.settings({worker.TARGET_ENV: "p", worker.PIPELINE_ENV: "0"})["pipeline"] is False
    assert worker.settings({worker.TARGET_ENV: "p", worker.PIPELINE_ENV: "1"})["pipeline"] is True
    with pytest.raises(ValueError, match="boolean flag"):
        worker.settings({worker.TARGET_ENV: "p", worker.PIPELINE_ENV: "maybe"})
    with pytest.raises(ValueError, match="BF16 verifier checkpoint"):
        worker.settings({})
    with pytest.raises(ValueError, match="positive number"):
        worker.settings({worker.TARGET_ENV: "p", worker.BUFFER_ENV: "0"})
    # Only leaves the running SGLang actually has are overridden.
    assert worker.width_override({"speculative_num_draft_tokens": 16}, 64) == {
        "speculative_num_draft_tokens": 64
    }
    both = {"speculative_num_draft_tokens": 16, "max_speculative_num_draft_tokens": 16}
    assert worker.width_override(both, 32) == dict.fromkeys(both, 32)


def test_acceptance_rule_matches_the_reference_decoder():
    # Row i holds the verifier's argmax for the position candidate i fills.
    assert worker.accepted_prefix([5, 6, 7], [5, 6, 7], [False] * 3) == 3
    assert worker.accepted_prefix([5, 9, 7], [5, 6, 7], [False] * 3) == 1  # Stops at the first miss.
    assert worker.accepted_prefix([9, 6, 7], [5, 6, 7], [False] * 3) == 0
    # Relaxed: a near-miss within delta is kept, a far miss still ends the run.
    assert worker.accepted_prefix([5, 9, 8], [5, 6, 7], [False, True, False]) == 2
    # The reference decoder agrees on the exact rule (steve.verification.verify, delta = 0).
    from steve.verification import verify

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


def test_a_tiny_delta_keeps_ties_and_nothing_else():
    """TINYML_HIER_DELTA=0.0001: a draft level with BF16's best logit is kept, one step below is not."""
    torch = pytest.importorskip("torch")
    assert worker._delta("0.0001") == pytest.approx(1e-4)
    block, vocab = 3, 6
    candidates = torch.tensor([[1, 4, 5]])  # committed token, then two drafts
    logits = torch.zeros((block, vocab), dtype=torch.bfloat16)
    logits[0, 2] = 20.0; logits[0, 4] = 20.0     # row 0: tokens 2 and 4 tie; the draft is 4
    logits[1, 0] = 20.0; logits[1, 5] = 19.875   # row 1: the draft is one BF16 step behind
    logits[2, 3] = 20.0                          # bonus row
    exact = worker.relaxed_predict(torch, candidates, logits.clone(), 1, block, 0.0)
    ties = worker.relaxed_predict(torch, candidates, logits.clone(), 1, block, worker._delta("0.0001"))
    assert ties.tolist() == [[4, 0, 3]]  # The tie goes to the draft; the one-step miss is still corrected.
    assert exact.tolist()[0][1:] == [0, 3]
    # The same test the BF16 check applies to a buffer (worker._hier_step): best minus chosen.
    top, best = logits.max(dim=-1)
    chosen = logits.gather(1, torch.tensor([[4], [5], [3]])).squeeze(1)
    assert ((top - chosen) <= worker._delta("0.0001")).tolist() == [True, False, True]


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


def test_cumulative_risk_settings_and_formula():
    cfg = worker.settings({
        worker.TARGET_ENV: "p",
        worker.MARGIN_ENV: "0.5",
        worker.RISK_CAP_ENV: "1.0",
    })
    assert cfg["margin"] == 0.5
    assert cfg["risk_cap"] == 1.0
    assert cfg["risk_min_tokens"] == 16

    cfg_custom = worker.settings({
        worker.TARGET_ENV: "p",
        worker.MARGIN_ENV: "0.4",
        worker.RISK_CAP_ENV: "0.75",
        worker.RISK_MIN_TOKENS_ENV: "0",
    })
    assert cfg_custom["risk_cap"] == 0.75 and cfg_custom["risk_min_tokens"] == 0

    # RISK_CAP requires a positive MARGIN threshold.
    for bad_margin in ({}, {worker.MARGIN_ENV: "0"}):
        with pytest.raises(ValueError, match=worker.MARGIN_ENV):
            worker.settings({worker.TARGET_ENV: "p", worker.RISK_CAP_ENV: "1.0", **bad_margin})
    for bad_cap in ("0", "-0.5", "inf", "nan"):
        with pytest.raises(ValueError, match=worker.RISK_CAP_ENV):
            worker.settings({
                worker.TARGET_ENV: "p", worker.MARGIN_ENV: "0.5", worker.RISK_CAP_ENV: bad_cap,
            })
    with pytest.raises(ValueError, match=worker.RISK_MIN_TOKENS_ENV):
        worker.settings({worker.TARGET_ENV: "p", worker.RISK_MIN_TOKENS_ENV: "-1"})

    # Risk formula: clamp(1 - gap / T, min=0).
    assert worker.token_risk(0.0, 0.5) == pytest.approx(1.0)
    assert worker.token_risk(0.25, 0.5) == pytest.approx(0.5)
    assert worker.token_risk(0.5, 0.5) == pytest.approx(0.0)
    assert worker.token_risk(3.0, 0.5) == pytest.approx(0.0)
    assert worker.token_risk(0.0, 0.0) == 0.0
    assert worker.round_risk([0.0, 0.25, 0.5, 2.0], 0.5) == pytest.approx(1.5)
    assert worker.round_risk([0.0, 0.25], None) == 0.0
    assert worker.round_risk([0.0, 0.25], 0.0) == 0.0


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


def test_inner_budget_leaves_tight_headroom_and_respects_the_request():
    # Headroom is min(block, 8) so a typical DFlash round fills close to `width`.
    assert worker.inner_budget(48, 16, remaining=500) == 40
    assert worker.inner_budget(32, 16, remaining=500) == 24
    assert worker.inner_budget(64, 16, remaining=500) == 56
    assert worker.inner_budget(64, 8, remaining=500) == 56
    assert worker.inner_budget(64, 16, remaining=5) == 5  # Never past the request's budget.
    assert worker.inner_budget(8, 16, remaining=500) == 1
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


def test_prefill_graph_defaults_to_off(monkeypatch):
    called = []
    runner = types.SimpleNamespace(
        init_prefill_cuda_graph=lambda **kw: called.append(kw),
        prefill_cuda_graph_runner=None,
    )
    verifier = worker.Verifier(None, None, {"width": 48}, None, runner)
    monkeypatch.delenv(worker.PREFILL_GRAPH_ENV, raising=False)
    verifier._capture_prefill_graph()
    assert called == []

    # Enabling via env invokes SGLang's breakable check + init_prefill_cuda_graph.
    cfg_mod = types.ModuleType("sglang.srt.model_executor.cuda_graph_config")
    cfg_mod.Backend = types.SimpleNamespace(BREAKABLE="breakable")
    cfg_mod.Phase = types.SimpleNamespace(PREFILL="prefill")
    cfg_mod.check_cuda_graph_backend = lambda phase, backend: True
    for name in ("sglang", "sglang.srt", "sglang.srt.model_executor"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.cuda_graph_config", cfg_mod)
    monkeypatch.setenv(worker.PREFILL_GRAPH_ENV, "1")
    verifier._capture_prefill_graph()
    assert called == [{"force_for_draft_worker": True}]


def test_hier_can_skip_verify_logits_and_bf16_margins(monkeypatch):
    torch = pytest.importorskip("torch")

    class Stock(StockWorker):
        _hosts_draft = True
        block_size = 4

        def _can_skip_verify_logits(self, batch, sampling_info):
            return True

        def _accept_block(self, **kwargs):
            return (
                torch.tensor([3]),
                torch.tensor([4]),
                torch.tensor([1]),
                torch.zeros((1, 4), dtype=torch.long),
                torch.tensor([14]),
                None,
            )

    monkeypatch.setattr(sys.modules[Stock.__module__], "torch", torch, raising=False)

    def make_worker(margin):
        fake_v = worker.Verifier(None, sys.modules[Stock.__module__], {"width": 16, "margin": margin}, None, None)
        monkeypatch.setattr(worker.Verifier, "build", classmethod(lambda cls, *a, **k: fake_v))
        return worker.build_worker_class(Stock, "hier")("args", 0, 1, "target")

    no_margin = make_worker(None)
    assert no_margin._can_skip_verify_logits(None, None) is True

    with_margin = make_worker(0.5)
    assert with_margin._can_skip_verify_logits(None, None) is False

    logits_bf16 = torch.tensor(
        [
            [5.0, 4.75, 0.0, 0.0],
            [1.0, 3.5, 2.0, 0.0],
            [0.0, 0.0, 2.0, 2.0],
            [0.0, 10.0, 6.0, 0.0],
        ],
        dtype=torch.bfloat16,
    )
    with_margin._accept_block(candidates=torch.zeros((1, 4), dtype=torch.long), next_token_logits=logits_bf16, bs=1)
    assert with_margin._hier_margins.dtype == torch.float32
    assert with_margin._hier_margins.tolist() == pytest.approx([0.25, 1.5, 0.0, 4.0])


def _run_hier_step_scenario(
    monkeypatch,
    *,
    width: int,
    block: int,
    rounds_script: list[tuple[list[int], list[list[float]] | None]],
    verify_logits_fn,
    stops: set[int] = frozenset({99}),
    max_new_tokens: int = 100,
    delta: float = 0.0,
    margin: float | None = None,
    risk_cap: float | None = None,
    risk_min_tokens: int = 16,
    pipeline: bool = True,
    start_len: int = 10,
    bonus_id: int = 7,
):
    """Drive HierDFlashWorker._hier_step end-to-end on real CPU tensors."""
    torch = pytest.importorskip("torch")

    class FakeForwardMode:
        def __init__(self, kind: str):
            self.kind = kind

        def is_idle(self) -> bool:
            return self.kind == "idle"

        def is_extend(self) -> bool:
            return self.kind == "extend"

    FakeForwardMode.DECODE = FakeForwardMode("decode")
    FakeForwardMode.TARGET_VERIFY = FakeForwardMode("verify")

    mod = types.ModuleType("_fake_dflash_mod")
    mod.torch = torch
    mod.ForwardMode = FakeForwardMode
    monkeypatch.setitem(sys.modules, mod.__name__, mod)

    events = {"on_publish_calls": 0, "round_seq_lens_cpu": [], "verified_ids": None}

    class FakeDraftInput:
        def __init__(self, bonus_tokens, new_seq_lens):
            self.bonus_tokens = bonus_tokens
            self.new_seq_lens = new_seq_lens
            self.nxt_kv_lens_cpu = torch.tensor([start_len + width + block])
            self.nxt_kv_lens_sum = start_len + width + block

    class FakeDFlashBase:
        __module__ = mod.__name__
        _hosts_draft = True
        block_size = block

        def __init__(self, server_args, gpu_id, nccl_port, target_worker):
            self._round = 0
            # Mirror DFlashWorkerV2's 2-slot double-buffered output tensors.
            self._tok_bufs = [torch.zeros((1, block), dtype=torch.long) for _ in range(2)]
            self._len_bufs = [torch.zeros((1,), dtype=torch.int32) for _ in range(2)]
            self._slot = 0

        def _make_next_draft_input_decode(self, *, bonus_tokens, new_seq_lens):
            return FakeDraftInput(bonus_tokens=bonus_tokens, new_seq_lens=new_seq_lens)

        def _accept_block(self, **kwargs):
            toks = kwargs["script_tokens"]
            prefix_lens = kwargs["prefix_lens"]
            slot = self._slot
            self._slot = (slot + 1) % 2
            out_buf = self._tok_bufs[slot]
            out_buf.zero_()
            out_buf[0, : len(toks)] = torch.tensor(toks, dtype=torch.long)
            commit = self._len_bufs[slot]
            commit.fill_(len(toks))
            new_seq = prefix_lens + len(toks)
            bonus = torch.tensor([toks[-1]], dtype=torch.long)
            return (commit - 1, commit, bonus, out_buf, new_seq, None)

        def forward_batch_generation(self, batch, on_publish=None, **kwargs):
            events["round_seq_lens_cpu"].append(int(batch.seq_lens_cpu[0]))
            toks, replica_logits = rounds_script[self._round]
            self._round += 1
            if replica_logits is not None:
                logits_t = torch.tensor(replica_logits, dtype=torch.bfloat16)
            else:
                logits_t = None
            _, commit, bonus, out_buf, new_seq, _ = self._accept_block(
                candidates=torch.zeros((1, block), dtype=torch.long),
                next_token_logits=logits_t,
                prefix_lens=batch.seq_lens,
                bs=1,
                script_tokens=toks,
            )
            if on_publish is not None:
                events["on_publish_calls"] += 1
                on_publish(new_seq)
            nxt = self._make_next_draft_input_decode(bonus_tokens=bonus, new_seq_lens=new_seq)
            return types.SimpleNamespace(
                next_token_ids=out_buf.reshape(-1),
                accept_lens=commit,
                new_seq_lens=new_seq,
                next_draft_input=nxt,
                speculative_num_draft_tokens=block,
                speculative_output_stride=block,
                block_accept_lens=None,
                cap_lens=None,
            )

    config = {
        "target": "Qwen/Qwen3-8B",
        "revision": None,
        "buffer": width,
        "width": width,
        "attention": None,
        "delta": delta,
        "margin": margin,
        "risk_cap": risk_cap,
        "risk_min_tokens": risk_min_tokens,
        "pipeline": pipeline,
    }

    class FakeVerifier(worker.Verifier):
        def verify(self, batch, prefix_lens, committed_cpu, ids):
            events["verified_ids"] = ids.clone()
            return verify_logits_fn(ids)

    verifier = FakeVerifier(None, mod, config, None, None)
    monkeypatch.setattr(worker.Verifier, "build", classmethod(lambda cls, *a, **k: verifier))

    cls = worker.build_worker_class(FakeDFlashBase, "hier")
    inst = cls("args", 0, 1, "target")
    req = types.SimpleNamespace(
        sampling_params=types.SimpleNamespace(stop_token_ids=list(stops), max_new_tokens=max_new_tokens),
        eos_token_ids=list(stops),
        output_ids=[],
    )
    batch = types.SimpleNamespace(
        reqs=[req],
        forward_mode=FakeForwardMode.DECODE,
        is_extend_in_batch=False,
        seq_lens=torch.tensor([start_len], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([start_len], dtype=torch.int64),
        seq_lens_sum=start_len,
        spec_info=FakeDraftInput(
            bonus_tokens=torch.tensor([bonus_id], dtype=torch.long),
            new_seq_lens=torch.tensor([start_len], dtype=torch.int64),
        ),
        input_ids=None,
    )
    result = inst.forward_batch_generation(batch)
    return result, verifier, events


def _make_logits(torch, width: int, vocab: int, preferred: list[int], extras: dict[int, dict[int, float]] | None = None):
    logits = torch.full((1, width, vocab), -10.0, dtype=torch.float32)
    for pos, tok in enumerate(preferred):
        logits[0, pos, tok] = 5.0
    for pos, overrides in (extras or {}).items():
        for tok, val in overrides.items():
            logits[0, pos, tok] = val
    return logits


def test_hier_step_scenarios_and_pipeline_equivalence(monkeypatch):
    torch = pytest.importorskip("torch")
    vocab = 120
    eos = 99

    # 1) Full accept without truncation (width=16, block=8 -> budget=8; 5 + 4 = 9 <= 16).
    for pipe in (False, True):
        script = [([10, 11, 12, 13, 14], None), ([15, 16, 17, 18], None)]
        expected = [10, 11, 12, 13, 14, 15, 16, 17, 18]
        res, ver, ev = _run_hier_step_scenario(
            monkeypatch,
            width=16,
            block=8,
            rounds_script=script,
            verify_logits_fn=lambda ids: _make_logits(torch, 16, vocab, expected),
            pipeline=pipe,
        )
        assert ev["on_publish_calls"] == (2 if pipe else 0)
        assert ev["round_seq_lens_cpu"] == [10, 15]
        # Verify ids = [bonus=7, tokens[0..count-2], 0-padding].
        assert ev["verified_ids"][0].tolist()[:9] == [7, 10, 11, 12, 13, 14, 15, 16, 17]
        assert ev["verified_ids"][0].tolist()[9:] == [0] * 7
        assert int(res.accept_lens[0]) == 9
        assert res.next_token_ids[:9].tolist() == expected
        assert int(res.new_seq_lens[0]) == 19
        assert res.next_draft_input.bonus_tokens.tolist() == [18]
        assert int(res.next_draft_input.new_seq_lens[0]) == 19
        assert ver._totals == {"cycles": 1, "rounds": 2, "drafted": 9, "committed": 9}

    # 2) Full accept WITH width truncation (width=12, block=8 -> budget=4; 3 + 12 = 15 > 12).
    results = []
    for pipe in (False, True):
        script = [([1, 2, 3], None), ([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], None)]
        expected = list(range(1, 13))
        res, ver, _ = _run_hier_step_scenario(
            monkeypatch,
            width=12,
            block=12,
            rounds_script=script,
            verify_logits_fn=lambda ids: _make_logits(torch, 12, vocab, expected),
            pipeline=pipe,
        )
        assert int(res.accept_lens[0]) == 12
        assert res.next_token_ids.tolist() == expected
        assert int(res.new_seq_lens[0]) == 22
        # Truncated from 15 to 12 -> next_draft_input rebuilt with bonus=12, seq_len=22.
        assert res.next_draft_input.bonus_tokens.tolist() == [12]
        assert int(res.next_draft_input.new_seq_lens[0]) == 22
        results.append((res.next_token_ids.tolist(), int(res.accept_lens[0]), int(res.new_seq_lens[0])))
    assert results[0] == results[1]

    # 3) Mid-buffer rejection and first-token rejection.
    for reject_at in (0, 3):
        pair = []
        for pipe in (False, True):
            script = [([20, 21, 22, 23, 24, 25], None)]
            preferred = [20, 21, 22, 23, 24, 25]
            preferred[reject_at] = 77
            res, _, _ = _run_hier_step_scenario(
                monkeypatch,
                width=10,
                block=8,
                rounds_script=script,
                verify_logits_fn=lambda ids, p=preferred: _make_logits(torch, 10, vocab, p),
                pipeline=pipe,
            )
            want = [20, 21, 22, 23, 24, 25][:reject_at] + [77]
            assert int(res.accept_lens[0]) == reject_at + 1
            assert res.next_token_ids[: reject_at + 1].tolist() == want
            assert res.next_draft_input.bonus_tokens.tolist() == [77]
            assert int(res.new_seq_lens[0]) == 10 + reject_at + 1
            pair.append((res.next_token_ids.tolist(), int(res.accept_lens[0]), int(res.new_seq_lens[0])))
        assert pair[0] == pair[1]

    # 4) EOS mid-round in exact mode truncates tokens after EOS and rebuilds draft input.
    for pipe in (False, True):
        script = [([30, 31, eos, 32, 33], None)]
        res, ver, _ = _run_hier_step_scenario(
            monkeypatch,
            width=16,
            block=8,
            rounds_script=script,
            verify_logits_fn=lambda ids: _make_logits(torch, 16, vocab, [30, 31, eos]),
            stops={eos},
            pipeline=pipe,
        )
        assert int(res.accept_lens[0]) == 3
        assert res.next_token_ids[:3].tolist() == [30, 31, eos]
        assert res.next_draft_input.bonus_tokens.tolist() == [eos]
        assert int(res.new_seq_lens[0]) == 13
        assert ver._totals["drafted"] == 3 and ver._totals["committed"] == 3

    # 5) Relaxed mode (delta=1.0): forgives normal near-misses, NEVER forgives EOS.
    # 5a) Normal near-miss forgiven; replica EOS vs BF16 non-EOS NOT forgiven.
    for pipe in (False, True):
        script = [([40, 41, eos], None)]
        # pos 0: exact 40; pos 1: BF16 prefers 50 (5.0), replica 41 at 4.5 (within 1.0 -> forgiven);
        # pos 2: BF16 prefers 51 (5.0), replica EOS at 4.8 (within 1.0, but EOS -> REJECTED!).
        extras = {1: {41: 4.5}, 2: {eos: 4.8}}
        res, _, _ = _run_hier_step_scenario(
            monkeypatch,
            width=16,
            block=8,
            rounds_script=script,
            verify_logits_fn=lambda ids: _make_logits(torch, 16, vocab, [40, 50, 51], extras),
            stops={eos},
            delta=1.0,
            pipeline=pipe,
        )
        assert int(res.accept_lens[0]) == 3
        assert res.next_token_ids[:3].tolist() == [40, 41, 51]

    # 5b) Replica non-EOS vs BF16 EOS NOT forgiven even within delta (width=10 -> budget=2).
    for pipe in (False, True):
        script = [([40, 42, 43], None)]
        extras = {1: {42: 4.9}}  # BF16 prefers EOS at pos 1 -> NOT forgiven.
        res, _, _ = _run_hier_step_scenario(
            monkeypatch,
            width=10,
            block=8,
            rounds_script=script,
            verify_logits_fn=lambda ids: _make_logits(torch, 10, vocab, [40, eos, 43], extras),
            stops={eos},
            delta=1.0,
            pipeline=pipe,
        )
        assert int(res.accept_lens[0]) == 2
        assert res.next_token_ids[:2].tolist() == [40, eos]

    # 5c) Both replica and BF16 agree on EOS in relaxed mode -> accepted.
    for pipe in (False, True):
        script = [([40, eos], None)]
        res, _, _ = _run_hier_step_scenario(
            monkeypatch,
            width=16,
            block=8,
            rounds_script=script,
            verify_logits_fn=lambda ids: _make_logits(torch, 16, vocab, [40, eos]),
            stops={eos},
            delta=1.0,
            pipeline=pipe,
        )
        assert int(res.accept_lens[0]) == 2
        assert res.next_token_ids[:2].tolist() == [40, eos]

    # 6) Remaining cap < width stops after 1 round.
    for pipe in (False, True):
        script = [([60, 61, 62], None), ([63, 64, 65], None)]
        res, ver, _ = _run_hier_step_scenario(
            monkeypatch,
            width=16,
            block=8,
            rounds_script=script,
            verify_logits_fn=lambda ids: _make_logits(torch, 16, vocab, [60, 61, 62]),
            max_new_tokens=2,
            pipeline=pipe,
        )
        assert ver._totals["rounds"] == 1
        assert int(res.accept_lens[0]) == 2
        assert res.next_token_ids[:2].tolist() == [60, 61]
        assert int(res.new_seq_lens[0]) == 12
        assert res.next_draft_input.bonus_tokens.tolist() == [61]

    # 7) Early verification on unsure replica margin (< 0.5) matches pipeline=0 vs pipeline=1.
    def row_with_gap(gap: float) -> list[float]:
        r = [0.0] * 4
        r[0] = 4.0
        r[1] = 4.0 - gap
        return r

    pair_margin = []
    for pipe in (False, True):
        # Round 0 has a 0.25 gap at emitted index 1 -> triggers early stop before round 1!
        r0_logits = [row_with_gap(2.0), row_with_gap(0.25), row_with_gap(3.0), row_with_gap(3.0)]
        r1_logits = [row_with_gap(3.0)] * 4
        script = [([80, 81], r0_logits), ([82, 83], r1_logits)]
        res, ver, _ = _run_hier_step_scenario(
            monkeypatch,
            width=16,
            block=4,
            rounds_script=script,
            verify_logits_fn=lambda ids: _make_logits(torch, 16, vocab, [80, 88]),
            margin=0.5,
            pipeline=pipe,
        )
        assert ver._totals["rounds"] == 1
        assert res.next_token_ids[:2].tolist() == [80, 88]
        # Token 0 (gap 2.0 -> bucket 4) agreed; token 1 (gap 0.25 -> bucket 1) rejected.
        assert ver._margins == [[0, 0], [0, 1], [0, 0], [0, 0], [1, 0], [0, 0]]
        pair_margin.append((res.next_token_ids.tolist(), ver._margins))
    assert pair_margin[0] == pair_margin[1]


def test_cumulative_risk_early_verification_and_pipeline_equivalence(monkeypatch):
    torch = pytest.importorskip("torch")
    vocab = 200

    def row_with_gap(gap: float) -> list[float]:
        r = [0.0] * 4
        r[0] = 6.0
        r[1] = 6.0 - gap
        return r

    def pad_block(gaps: list[float], block: int, tail_gap: float = 0.0) -> list[list[float]]:
        # Intentionally fill unemitted tail slots with `tail_gap=0.0` (exact ties) so any
        # bug failing to mask by `emitted` immediately shows up.
        return [row_with_gap(g) for g in gaps] + [row_with_gap(tail_gap)] * (block - len(gaps))

    # 1) Accumulating half-threshold risk across rounds:
    #    width=64, block=16, margin=0.5, risk_cap=1.0, risk_min_tokens=16.
    #    Round 0 (10 toks): one 0.25 gap -> risk 0.5 (below cap, continues).
    #    Round 1 (8 toks): all safe (>=0.5) -> total 18, risk still 0.5 (continues).
    #    Round 2 (6 toks): one 0.25 gap -> total 24 >= 16, risk 1.0 >= 1.0 -> STOPS!
    #    Round 3 must never run.
    pair = []
    for pipe in (False, True):
        r0 = (list(range(10, 20)), pad_block([2.0] * 4 + [0.25] + [2.0] * 5, 16))
        r1 = (list(range(20, 28)), pad_block([0.5] * 8, 16))
        r2 = (list(range(28, 34)), pad_block([3.0, 0.25, 3.0, 3.0, 3.0, 3.0], 16))
        r3 = (list(range(34, 42)), pad_block([3.0] * 8, 16))
        expected = list(range(10, 34))
        res, ver, ev = _run_hier_step_scenario(
            monkeypatch,
            width=64,
            block=16,
            rounds_script=[r0, r1, r2, r3],
            verify_logits_fn=lambda ids, e=expected: _make_logits(torch, 64, vocab, e),
            margin=0.5,
            risk_cap=1.0,
            risk_min_tokens=16,
            pipeline=pipe,
        )
        assert ev["on_publish_calls"] == (3 if pipe else 0)
        assert ver._totals == {"cycles": 1, "rounds": 3, "drafted": 24, "committed": 24}
        assert int(res.accept_lens[0]) == 24
        assert res.next_token_ids[:24].tolist() == expected
        # Cumulative-risk mode skips per-token margin copies and histogram logging.
        assert "_margins" not in ver.__dict__
        pair.append((res.next_token_ids.tolist(), int(res.accept_lens[0]), ver._totals))
    assert pair[0] == pair[1]

    # 2) risk_min_tokens gating: an exact tie (risk=1.0) in round 0 (6 toks) waits until
    #    total >= 16 (after round 2: 6 + 6 + 5 = 17 toks), even if rounds 1-2 are safe.
    pair_gate = []
    for pipe in (False, True):
        r0 = (list(range(1, 7)), pad_block([2.0, 0.0, 2.0, 2.0, 2.0, 2.0], 16))
        r1 = (list(range(7, 13)), pad_block([4.0] * 6, 16))
        r2 = (list(range(13, 18)), pad_block([4.0] * 5, 16))
        r3 = (list(range(18, 25)), pad_block([4.0] * 7, 16))
        expected = list(range(1, 18))
        res, ver, _ = _run_hier_step_scenario(
            monkeypatch,
            width=64,
            block=16,
            rounds_script=[r0, r1, r2, r3],
            verify_logits_fn=lambda ids, e=expected: _make_logits(torch, 64, vocab, e),
            margin=0.5,
            risk_cap=1.0,
            risk_min_tokens=16,
            pipeline=pipe,
        )
        assert ver._totals == {"cycles": 1, "rounds": 3, "drafted": 17, "committed": 17}
        pair_gate.append((res.next_token_ids.tolist(), int(res.accept_lens[0])))
    assert pair_gate[0] == pair_gate[1]

    # 3) Single round emitting >= 16 tokens with an exact tie stops immediately after round 0.
    for pipe in (False, True):
        r0 = (list(range(1, 17)), pad_block([3.0] * 15 + [0.0], 16))
        r1 = (list(range(17, 25)), pad_block([3.0] * 8, 16))
        expected = list(range(1, 17))
        res, ver, _ = _run_hier_step_scenario(
            monkeypatch,
            width=64,
            block=16,
            rounds_script=[r0, r1],
            verify_logits_fn=lambda ids, e=expected: _make_logits(torch, 64, vocab, e),
            margin=0.5,
            risk_cap=1.0,
            risk_min_tokens=16,
            pipeline=pipe,
        )
        assert ver._totals == {"cycles": 1, "rounds": 1, "drafted": 16, "committed": 16}

    # 4) Unemitted tail ties (gap=0 in slots >= emitted) do NOT contribute risk;
    #    safe emitted tokens fill all the way to inner_budget=56.
    for pipe in (False, True):
        script = [
            (list(range(1, 16)), pad_block([3.0] * 15, 16, tail_gap=0.0)),
            (list(range(16, 31)), pad_block([3.0] * 15, 16, tail_gap=0.0)),
            (list(range(31, 46)), pad_block([3.0] * 15, 16, tail_gap=0.0)),
            (list(range(46, 61)), pad_block([3.0] * 15, 16, tail_gap=0.0)),
        ]
        expected = list(range(1, 61))
        res, ver, _ = _run_hier_step_scenario(
            monkeypatch,
            width=64,
            block=16,
            rounds_script=script,
            verify_logits_fn=lambda ids, e=expected: _make_logits(torch, 64, vocab, e),
            margin=0.5,
            risk_cap=1.0,
            risk_min_tokens=16,
            pipeline=pipe,
        )
        assert ver._totals == {"cycles": 1, "rounds": 4, "drafted": 60, "committed": 60}

    # 5) Diagnostic MARGIN=0 (without RISK_CAP) never stops early and still logs histogram.
    pair_diag = []
    for pipe in (False, True):
        r0 = ([10, 11], pad_block([0.0, 0.25], 6, tail_gap=5.0))
        r1 = ([12, 13, 14, 15, 16, 17], pad_block([2.0, 5.0, 5.0, 5.0, 5.0, 5.0], 6))
        expected = [10, 11, 12, 13, 14, 15, 16, 17]
        res, ver, _ = _run_hier_step_scenario(
            monkeypatch,
            width=12,
            block=6,
            rounds_script=[r0, r1],
            verify_logits_fn=lambda ids, e=expected: _make_logits(torch, 12, vocab, e),
            margin=0.0,
            risk_cap=None,
            pipeline=pipe,
        )
        assert ver._totals == {"cycles": 1, "rounds": 2, "drafted": 8, "committed": 8}
        assert ver._margins == [[1, 0], [1, 0], [0, 0], [0, 0], [1, 0], [5, 0]]
        pair_diag.append((res.next_token_ids.tolist(), ver._margins))
    assert pair_diag[0] == pair_diag[1]


def test_k64_buffer_boundaries_and_pipeline_equivalence(monkeypatch):
    torch = pytest.importorskip("torch")
    vocab = 200
    assert worker.inner_budget(64, 16, remaining=500) == 56

    # 1) 16 + 16 + 16 + 7 = 55 (< 56) takes one more round (+8 = 63 <= 64), zero truncation.
    pair_fit = []
    for pipe in (False, True):
        script = [
            (list(range(1, 17)), None),
            (list(range(17, 33)), None),
            (list(range(33, 49)), None),
            (list(range(49, 56)), None),
            (list(range(56, 64)), None),
        ]
        expected = list(range(1, 64))
        res, ver, _ = _run_hier_step_scenario(
            monkeypatch,
            width=64,
            block=16,
            rounds_script=script,
            verify_logits_fn=lambda ids, e=expected: _make_logits(torch, 64, vocab, e),
            pipeline=pipe,
        )
        assert ver._totals == {"cycles": 1, "rounds": 5, "drafted": 63, "committed": 63}
        assert int(res.accept_lens[0]) == 63
        assert res.next_token_ids[:63].tolist() == expected
        assert res.next_draft_input.bonus_tokens.tolist() == [63]
        assert int(res.new_seq_lens[0]) == 10 + 63
        pair_fit.append((res.next_token_ids.tolist(), int(res.accept_lens[0])))
    assert pair_fit[0] == pair_fit[1]

    # 2) 55 + 15 = 70 > 64 truncates cleanly to 64 and rebuilds next_draft_input at bonus=64.
    pair_trunc = []
    for pipe in (False, True):
        script = [
            (list(range(1, 17)), None),
            (list(range(17, 33)), None),
            (list(range(33, 49)), None),
            (list(range(49, 56)), None),
            (list(range(56, 71)), None),
        ]
        expected = list(range(1, 65))
        res, ver, _ = _run_hier_step_scenario(
            monkeypatch,
            width=64,
            block=16,
            rounds_script=script,
            verify_logits_fn=lambda ids, e=expected: _make_logits(torch, 64, vocab, e),
            pipeline=pipe,
        )
        assert ver._totals == {"cycles": 1, "rounds": 5, "drafted": 64, "committed": 64}
        assert int(res.accept_lens[0]) == 64
        assert res.next_token_ids.tolist() == expected
        assert res.next_draft_input.bonus_tokens.tolist() == [64]
        assert int(res.next_draft_input.new_seq_lens[0]) == 10 + 64
        pair_trunc.append((res.next_token_ids.tolist(), int(res.accept_lens[0])))
    assert pair_trunc[0] == pair_trunc[1]


def test_rejections_are_counted_by_gap_with_the_second_choice_and_the_discarded_tail():
    logged = []
    verifier = worker.Verifier.__new__(worker.Verifier)
    verifier.log = lambda message, *args: logged.append(message % args)
    verifier.graph_replays = 0
    verifier._watch = worker.Stopwatch(None, enabled=False)
    # 6 drafted, BF16 accepts 2 and rejects the third (gap 0.3) for the replica's second choice.
    record = lambda **extra: worker.Verifier.record(verifier, rounds=1, **extra)  # noqa: E731
    record(drafted=6, committed=3, margins=[5.0, 3.0, 0.3, 9.0, 9.0, 9.0], accepted=2, second=True)
    record(drafted=4, committed=2, margins=[5.0, 1.5, 9.0, 9.0], accepted=1, second=False)
    record(drafted=3, committed=3, margins=[5.0, 5.0, 5.0], accepted=3)  # Nothing rejected.
    by_label = dict(zip(worker.MARGIN_LABELS, verifier._rejections))
    assert by_label["0.25"] == [1, 1, 3]  # One rejection, second choice, three tokens discarded.
    assert by_label["1-2"] == [1, 0, 2]
    assert sum(row[0] for row in verifier._rejections) == 2


def test_a_trace_row_lets_other_acceptance_rules_be_replayed():
    row = worker.trace_row(
        request="r1", start=120, round_tokens=[3, 2], margins=[4.0, 0.3, 2.0, 1.0, 5.0],
        gaps=[0.0, 0.25, 0.0, 1.5, 0.0], accepted=1, committed=2, second=True, delta=0.0,
    )
    assert row["drafted"] == 5 and row["rounds"] == 2 and row["second"] is True
    kept = lambda d: next((i for i, gap in enumerate(row["gaps"]) if gap > d), len(row["gaps"]))  # noqa: E731
    # Exact keeps one token, a threshold of 0.25 keeps three, 1.5 keeps the whole buffer.
    assert [kept(d) for d in (0.0, 0.25, 1.0, 1.5)] == [1, 3, 3, 5]
    assert json.loads(json.dumps(row)) == row


def test_the_runner_up_is_never_the_emitted_token():
    # Sure token, then two exact ties where the sort listed the emitted token second or first.
    assert worker.runner_up([[5, 9], [7, 3], [3, 7]], [5, 3, 3]) == [9, 7, 7]


def test_relaxed_stops_in_both_directions_and_tied_ids():
    torch = pytest.importorskip("torch")
    candidates = torch.tensor([[0, 2, 1], [0, 2, 1]])
    logits = torch.tensor([[[0., 5., 4.5], [0., 4.5, 5.], [5., 0., 0.]]] * 2)
    stops = torch.tensor([[[2]], [[0]]])
    assert worker.relaxed_predict(torch, candidates, logits, 2, 3, 1., stops).tolist() == [
        [1, 2, 0], [2, 1, 0],
    ]
    logits[:, 0, 2] = 5.
    assert worker.relaxed_predict(torch, candidates, logits, 2, 3, 0., stops)[:, 0].tolist() == [1, 1]


def test_quantized_draft_sampler_skips_each_seed_and_reuses_output_storage():
    import torch
    from tinyml_sglang.draft_projection import CaptureSampler

    original = types.SimpleNamespace(block_size=3, out=torch.full((6,), -1, dtype=torch.long))
    sampler = CaptureSampler(original, lambda states: states)
    hs = torch.eye(6)
    sampler(hs)
    assert original.out.tolist() == [1, 2, 4, 5, -1, -1]
    sampler(hs[:3].flip(1))
    assert original.out.tolist() == [4, 3, 4, 5, -1, -1]
