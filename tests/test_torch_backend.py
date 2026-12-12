"""Cached verifier, quantized replica and on-policy tooling on tiny random models (no network)."""

import copy
import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from steve.config import Experiment, Schedule, Trial, load_study  # noqa: E402
from steve.decoding import generate  # noqa: E402
from steve.verification import verify  # noqa: E402
from steve.models import ToyVerifier, load_models, toy_runtime  # noqa: E402
from steve.onpolicy import accepted, as_ids, distill, measure, rollout, run_onpolicy  # noqa: E402
from steve.replica import (  # noqa: E402
    CachedVerifier,
    QuantizedKVLayer,
    build_runtime,
    make_replica,
    weight_bytes,
)

VOCAB = 64
QUANTIZED = ["int8", "nvfp4", "int4", "int2", "int1"]


def tiny(seed=0):
    torch.manual_seed(seed)
    config = transformers.Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        eos_token_id=0,
        initializer_range=0.2,
    )
    return transformers.Qwen3ForCausalLM(config).eval().requires_grad_(False)


def tiny_recurrent():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        max_position_embeddings=512,
        eos_token_id=0,
        initializer_range=0.2,
    )
    return transformers.Qwen3_5ForCausalLM(config).eval().requires_grad_(False)


def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = {f"w{i}": i for i in range(VOCAB)}
    backend = Tokenizer(models.WordLevel(words, unk_token="w1"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="w0",
        unk_token="w1",
        chat_template="{% for m in messages %}{{ m['content'] }} {% endfor %}w2",
    )


def tokens(rng, low, high):
    return tuple(rng.randrange(1, VOCAB) for _ in range(rng.randrange(low, high)))


def fed(verifier):
    """Record how many tokens each cached model pass consumes (the uncached oracle is skipped)."""
    passes = []

    def hook(module, args, kwargs):
        if kwargs["use_cache"]:
            passes.append(kwargs["input_ids"].shape[1])

    verifier.body.register_forward_pre_hook(hook, with_kwargs=True)
    return passes


def random_walk(verifier, steps, seed=0, tolerance=1e-4):
    rng = random.Random(seed)
    history = tokens(rng, 4, 8)
    for _ in range(steps):
        # Keep part of the last branch, then diverge with tokens that were never fed.
        prefix = history[: rng.randrange(1, len(history) + 1)] + tokens(rng, 0, 3)
        if rng.random() < 0.7:
            verifier.restore(prefix)
        candidates = tokens(rng, 0, 7)
        cached = verifier.rows(prefix, candidates)
        recomputed = verifier.reference(prefix, candidates)
        assert cached.shape == (len(candidates) + 1, VOCAB)
        assert torch.allclose(cached, recomputed, atol=tolerance, rtol=tolerance)
        assert torch.equal(cached.argmax(-1), recomputed.argmax(-1))
        assert verifier.tokens == prefix + candidates
        history = (prefix + candidates)[:48]


def test_cached_scores_equal_uncached_recompute_across_divergent_rollbacks():
    verifier = CachedVerifier(tiny(), {0})
    assert verifier.state_restoration == "kv_crop"
    random_walk(verifier, 150)


def test_score_feeds_only_uncached_tokens_in_one_pass():
    verifier = CachedVerifier(tiny(), {0})
    passes = fed(verifier)
    prefix, buffer = (5, 6, 7), (8, 9, 10, 11)
    assert len(verifier.score(prefix, buffer)) == 5
    assert passes == [7]
    # BF16 accepted two tokens and corrected the third: a divergent, never-fed token.
    committed = prefix + buffer[:2] + (20,)
    verifier.restore(committed)
    assert verifier.tokens == prefix + buffer[:2]
    rows = verifier.rows(committed, (21, 22))
    assert passes == [7, 3]
    assert torch.allclose(rows, verifier.reference(committed, (21, 22)), atol=1e-4)
    # A full match appends the bonus token; the cached rows need no model pass at all.
    verifier.restore(committed + (21, 22, 23))
    assert torch.equal(verifier.rows(committed, (21, 22)), rows)
    assert passes == [7, 3]
    assert len(verifier.score(committed + (21, 22, 23), ())) == 1
    assert passes == [7, 3, 1]
    # An unrelated prefix shares nothing: the whole cache is dropped and rebuilt.
    assert torch.allclose(verifier.rows((30, 31), (32,)), verifier.reference((30, 31), (32,)))
    assert passes == [7, 3, 1, 3] and verifier.tokens == (30, 31, 32)


def test_recurrent_state_falls_back_to_recompute_and_says_so():
    model = tiny_recurrent()
    verifier = CachedVerifier(model, {0})
    assert verifier.state_restoration == "recompute_on_rollback"
    # transformers' own chunked and incremental gated-delta paths differ by about 1e-4.
    random_walk(verifier, 40, tolerance=2e-3)
    runtime = build_runtime(model, None, Experiment("tiny", "bf16_ar"), {})
    assert runtime.metadata["state_restoration"] == "recompute_on_rollback"


def test_head_modes_are_unsupported_before_any_weights_load():
    for experiment in (
        Experiment("qwen3_8b", "direct", "bf16"),
        Experiment("qwen3_8b", "hierarchical", "int4", "int4"),
        Experiment("qwen3_8b", "head_to_replica", "int1", "int8"),
    ):
        with pytest.raises(NotImplementedError, match="DFlash head"):
            load_models(experiment, load_study(), "torch")


def test_new_precisions_plan_and_run_on_the_toy_backend(tmp_path):
    study = load_study("configs/study.dev.toml")
    assert set(study["matrix"]["replica_precisions"]) == set(QUANTIZED)
    experiment = Experiment("toy", "hierarchical", "int8", "int4")
    runtime = toy_runtime(experiment, {})
    result = generate(runtime, experiment, (1, 2), Schedule(4, 8), 32)
    reference = generate(runtime, Experiment("toy", "bf16_ar"), (1, 2), Schedule(), 32)
    assert result.token_ids == reference.token_ids
    text = open("configs/study.dev.toml").read()
    for name, table in (("valid", 'int4 = "nvfp4"'), ("target", 'bf16 = "int4"')):
        (tmp_path / name).write_text(text.replace('# int4 = "nvfp4"', table))
    assert load_study(tmp_path / "valid")["replica_cache"] == {"int4": "nvfp4"}
    with pytest.raises(ValueError, match="replica_cache"):
        load_study(tmp_path / "target")  # The BF16 target cache is never quantized.


def test_onpolicy_metrics_on_a_hand_checkable_case():
    # The toy replica prefers the target's runner-up (BF16 gap 0.2) at every even length.
    target, replica = ToyVerifier(), ToyVerifier(2)
    prefix = (1, 3)
    continuation = rollout(target, prefix, 10)
    assert len(continuation) == 10
    result = measure(target, replica, [(prefix, continuation)], [1, 4], [0.0, 0.25], starts=2)
    assert result["positions"] == 10 and result["windows"] == 2
    assert result["top1_agreement"] == 0.5  # Lengths 2..11: five even, five odd.
    assert result["mean_gap"] == pytest.approx(0.1)
    assert result["gap_within"] == {"0": 0.5, "0.25": 1.0}
    assert result["kl"] > 0
    # Windows start at lengths 2 (first token wrong) and 7 (second token wrong).
    exact, relaxed = result["survival"]["4"]["0"], result["survival"]["4"]["0.25"]
    assert exact == {"accepted": 0.5, "survival": 0.125, "full": 0.0}
    assert relaxed == {"accepted": 4.0, "survival": 1.0, "full": 1.0}
    assert result["survival"]["1"]["0"] == {"accepted": 0.5, "survival": 0.5, "full": 0.5}
    same = measure(target, target, [(prefix, continuation)], [4], [0.0], starts=2)
    assert same["top1_agreement"] == 1 and same["mean_gap"] == 0 and same["kl"] == 0
    assert same["survival"]["4"]["0"] == {"accepted": 4.0, "survival": 1.0, "full": 1.0}


def test_accepted_matches_the_reference_verifier():
    rng = random.Random(0)
    eos = frozenset({0})
    for _ in range(300):
        candidates = tuple(rng.randrange(5) for _ in range(rng.randrange(0, 6)))
        # Coarse logits make ties and threshold-sized gaps common.
        rows = [[rng.randrange(4) / 4 for _ in range(5)] for _ in range(len(candidates) + 1)]
        for delta in (0.0, 0.25, 0.5):
            expected = verify(candidates, rows, eos, delta).accepted
            assert accepted(candidates, torch.tensor(rows), eos, delta) == expected


def trajectories(verifier, count=4, length=24, seed=1):
    rng = random.Random(seed)
    prefixes = [tokens(rng, 4, 9) for _ in range(count)]
    return [(prefix, rollout(verifier, prefix, length)) for prefix in prefixes]


def test_bf16_rollouts_follow_the_target_and_become_calibration_inputs(monkeypatch):
    quant = pytest.importorskip("steve.quant")
    model = tiny()
    target = CachedVerifier(model, {0})
    followed = trajectories(target)
    for prefix, continuation in followed:
        greedy = target.reference(prefix, continuation)[:-1].argmax(-1)
        assert continuation == tuple(greedy.tolist())
    samples = as_ids(followed, target.device)
    assert all(x.shape == (1, len(p) + len(c)) for x, (p, c) in zip(samples, followed, strict=True))
    seen = {}
    original = quant.quantize_model

    def spy(replica, scheme, **kwargs):
        seen.update(kwargs, scheme=scheme)
        return original(replica, scheme, **kwargs)

    monkeypatch.setattr(quant, "quantize_model", spy)
    make_replica(model, "int4", samples)
    assert seen["scheme"] == "int4" and seen["calibration"] is samples


@pytest.mark.parametrize("precision", QUANTIZED)
def test_exact_replica_to_target_reproduces_bf16_token_ids(precision):
    pytest.importorskip("steve.quant")
    model = tiny()
    pristine = copy.deepcopy(model.state_dict())
    experiment = Experiment("tiny", "replica_to_target", replica_precision=precision)
    runtime = build_runtime(model, None, experiment, {})
    assert all(torch.equal(v, pristine[k]) for k, v in model.state_dict().items())
    assert runtime.replica.model is not model
    rng = random.Random(3)
    for schedule in (Schedule(1, 1), Schedule(1, 8), Schedule(1, 32, 4)):
        prefix = tokens(rng, 4, 9)
        expected = generate(runtime, Experiment("tiny", "bf16_ar"), prefix, Schedule(), 48)
        actual = generate(runtime, experiment, prefix, schedule, 48)
        assert actual.token_ids == expected.token_ids
        assert actual.cap_hit == expected.cap_hit
        assert runtime.target.tokens[: len(prefix) + len(actual.token_ids) - 1] == (
            prefix + actual.token_ids[:-1]
        )


def test_low_bit_replica_is_off_policy_but_exact_mode_still_holds():
    pytest.importorskip("steve.quant")
    model = tiny()
    experiment = Experiment("tiny", "replica_to_target", replica_precision="int1")
    runtime = build_runtime(model, None, experiment, {})
    prefix = (7, 8, 9, 10)
    result = generate(runtime, experiment, prefix, Schedule(1, 8), 48)
    alone = generate(
        runtime, Experiment("tiny", "replica_ar", replica_precision="int1"), prefix, Schedule(), 48
    )
    assert result.counters["bf16_verification_rejections"] > 0  # The test is not vacuous.
    assert alone.token_ids != result.token_ids


@pytest.mark.parametrize("cache_precision", ["bf16", "nvfp4", "int4"])
def test_replica_ar_equals_the_replicas_uncached_greedy(cache_precision):
    pytest.importorskip("steve.quant")
    experiment = Experiment("tiny", "replica_ar", replica_precision="int4")
    runtime = build_runtime(tiny(), None, experiment, {"replica_cache": {"int4": cache_precision}})
    prefix = (3, 4, 5, 6)
    actual = generate(runtime, experiment, prefix, Schedule(), 32).token_ids
    history = prefix
    for token in actual:
        assert token == int(runtime.replica.reference(history)[-1].argmax())
        history += (token,)
    assert len(actual) == 32 or actual[-1] == 0
    if cache_precision != "bf16":  # Chunked and rolled-back passes read the same quantized cache.
        random_walk(runtime.replica, 60)


def test_quantized_kv_changes_only_the_replica():
    pytest.importorskip("steve.quant")
    model = tiny()
    experiment = Experiment("tiny", "replica_to_target", replica_precision="int8")
    plain = build_runtime(model, None, experiment, {})
    runtime = build_runtime(model, None, experiment, {"replica_cache": {"int8": "int2"}})
    assert runtime.metadata["replica"]["cache_precision"] == "int2"
    assert plain.metadata["replica"]["cache_precision"] == "bf16"
    prefix, candidates = (9, 8, 7, 6), (5, 4, 3)
    scores = runtime.target.rows(prefix, candidates)
    assert torch.equal(scores, plain.target.rows(prefix, candidates))
    assert not any(isinstance(layer, QuantizedKVLayer) for layer in runtime.target.cache.layers)
    assert all(isinstance(layer, QuantizedKVLayer) for layer in runtime.replica.cache.layers)
    coarse, fine = runtime.replica.rows(prefix, candidates), plain.replica.rows(prefix, candidates)
    assert not torch.allclose(coarse, fine, atol=1e-3)
    # Exact mode stays lossless because the BF16 target never reads the replica's cache.
    expected = generate(runtime, Experiment("tiny", "bf16_ar"), prefix, Schedule(), 32)
    assert generate(runtime, experiment, prefix, Schedule(1, 8), 32).token_ids == expected.token_ids


def test_metadata_never_implies_an_emulated_speedup():
    pytest.importorskip("steve.quant")
    model = tiny()
    reference = build_runtime(model, None, Experiment("tiny", "bf16_ar"), {})
    assert reference.metadata["kernels"] == "transformers"
    assert reference.metadata["speedup_eligible"] is False and reference.replica is None
    assert reference.metadata["target_weight_bytes"] == weight_bytes(model)
    sizes = {}
    for precision in QUANTIZED:
        experiment = Experiment("tiny", "replica_ar", replica_precision=precision)
        metadata = build_runtime(model, None, experiment, {}).metadata
        assert metadata["kernels"] == "emulated" and metadata["speedup_eligible"] is False
        assert metadata["replica"]["source"] == "in_process"
        sizes[precision] = metadata["replica"]["weight_bytes"]
        assert 0 < sizes[precision] < metadata["target_weight_bytes"]
    assert sizes["int8"] > sizes["int4"] > sizes["int2"] > sizes["int1"]


def test_measured_survival_is_perfect_for_bf16_and_degrades_with_precision():
    pytest.importorskip("steve.quant")
    model = tiny()
    target = CachedVerifier(model, {0})
    followed = trajectories(target)
    caps, deltas = [4, 16], [0.0, 0.5]
    same = measure(target, CachedVerifier(model, {0}), followed, caps, deltas, starts=3)
    assert same["top1_agreement"] == 1 and same["survival"]["16"]["0"]["survival"] == 1
    replica, _ = make_replica(model, "int1")
    low = measure(target, CachedVerifier(replica, {0}), followed, caps, deltas, starts=3)
    assert low["top1_agreement"] < 1 and low["mean_gap"] > 0 and low["kl"] > 0
    for k in ("4", "16"):  # Acceptance is monotone in the threshold and in the buffer cap.
        assert low["survival"][k]["0"]["accepted"] <= low["survival"][k]["0.5"]["accepted"]
    assert low["survival"]["4"]["0"]["accepted"] <= low["survival"]["16"]["0"]["accepted"] < 16


def test_distillation_reduces_kl_and_returns_a_frozen_replica():
    quant = pytest.importorskip("steve.quant")
    model = tiny()
    pristine = copy.deepcopy(model.state_dict())
    target = CachedVerifier(model, {0})
    train = trajectories(target, 24, 32, seed=1)
    held_out = trajectories(target, 6, 32, seed=2)
    caps, deltas = [8], [0.0]
    ptq, _ = make_replica(model, "int2")
    before = measure(target, CachedVerifier(ptq, {0}), held_out, caps, deltas, starts=2)
    student, _ = make_replica(model, "int2", trainable=True)
    assert any(isinstance(m, quant.QuantLinear) for m in student.modules())
    report = distill(model, student, train, steps=120, lr=5e-4)
    assert report["last_kl"] < report["first_kl"]
    assert not any(isinstance(m, quant.QuantLinear) for m in student.modules())
    assert not any(p.requires_grad for p in student.parameters())
    assert next(student.parameters()).dtype == next(model.parameters()).dtype
    assert all(torch.equal(v, pristine[k]) for k, v in model.state_dict().items())
    after = measure(target, CachedVerifier(student, {0}), held_out, caps, deltas, starts=2)
    assert after["kl"] < 0.9 * before["kl"]  # Held-out prompts, not the distillation rollouts.
    assert after["top1_agreement"] > before["top1_agreement"]


def test_saved_replica_is_reloaded_and_runs_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("steve.quant")
    from benchmarks.evaluate import run

    model, words = tiny(), tokenizer()
    study = load_study("configs/study.dev.toml")
    study.update(max_new_tokens=12, timed_repetitions=1, warmup_repetitions=0)
    study["models"] = {"tiny": {"target": "tiny-random", "revision": "none"}}
    study["torch"] = {"replica_dir": str(tmp_path / "replicas")}
    study["pilot"]["buffer_caps"] = [4, 8]
    monkeypatch.setattr("steve.replica.load_target", lambda *args: (model, words))
    prompts = [
        {"prompt_id": f"p{i}", "dataset": "synthetic", "split": "smoke", "prompt": text}
        for i, text in enumerate(("w5 w6 w7", "w9 w8", "w11 w3 w4 w12"))
    ]
    result = run_onpolicy(
        study,
        "tiny",
        prompts[:2],
        prompts[2:],
        ["bf16", "int2"],
        calibrate=True,
        distill_steps=20,
        lr=1e-3,
        rollout_tokens=16,
        starts=2,
        save=study["torch"]["replica_dir"],
    )
    variants = [(row["precision"], row["variant"]) for row in result["rows"]]
    assert variants == [
        ("bf16", "identity"),
        ("int2", "ptq"),
        ("int2", "calibrated"),
        ("int2", "distilled"),
    ]
    assert result["kernels"] == "emulated" and result["rows"][0]["top1_agreement"] == 1
    assert (tmp_path / "replicas/tiny-int2.safetensors").exists()

    experiments = [
        Experiment("tiny", "bf16_ar"),
        Experiment("tiny", "replica_ar", replica_precision="int2"),
        Experiment("tiny", "replica_to_target", replica_precision="int2"),
        Experiment("tiny", "replica_to_target", replica_precision="int4", delta=0.25),
        Experiment("tiny", "hierarchical", "int4", "int4"),
    ]
    plan = [Trial(experiment, Schedule(1, 8), "smoke") for experiment in experiments]
    counts = run(plan, prompts, study, "torch", tmp_path / "run")
    assert counts == {"ok": 12, "error": 0, "unsupported": 1}
    from steve.utils import read_jsonl

    rows = read_jsonl(tmp_path / "run/records.jsonl")
    by_mode = {(r["trial"]["experiment"]["mode"], r["backend"]["kernels"]) for r in rows}
    assert by_mode == {
        ("bf16_ar", "transformers"),
        ("replica_ar", "emulated"),
        ("replica_to_target", "emulated"),
    }
    assert all(r["exact_match"] for r in rows if r["trial"]["experiment"]["delta"] == 0 and (
        r["trial"]["experiment"]["mode"] == "replica_to_target"
    ))
    sources = {r["backend"]["replica"]["variant"] for r in rows if "replica" in r["backend"]}
    assert sources == {"distilled", "ptq"}  # int2 came from the checkpoint; int4 was built here.
    with pytest.raises(ValueError, match="another target"):
        build_runtime(tiny(seed=1), words, experiments[1], study)


def test_bf16_containers_hold_exactly_the_packed_low_bit_values():
    quant = pytest.importorskip("steve.quant")
    model = tiny().to(torch.bfloat16)
    target = CachedVerifier(model, {0})
    prefix, candidates = (4, 5, 6, 7), (8, 9, 10)
    rows = target.rows(prefix, candidates)
    assert rows.dtype == torch.float32  # BF16 logits, widened only for comparison.
    assert torch.allclose(rows, target.reference(prefix, candidates), atol=0.25)
    followed = trajectories(target, 4, 16)
    ptq, report = make_replica(model, "nvfp4", as_ids(followed, target.device))
    assert report["method"] == "act_mse" and report["calibration"]["sequences"] == 4
    student, _ = make_replica(model, "int2", trainable=True)
    distill(model, student, followed, steps=4, lr=1e-4)
    for replica in (ptq, student):
        assert next(replica.parameters()).dtype == torch.bfloat16
        linears = [m for m in replica.modules() if hasattr(m, "quant_packed")]
        assert len(linears) == 14
        for linear in linears:  # Low-bit values with power-of-two scales fit BF16 exactly.
            assert torch.equal(linear.weight.float(), quant.unpack(linear.quant_packed).float())
    verifier = CachedVerifier(student, {0}, "nvfp4")
    assert verifier.rows(prefix, candidates).isfinite().all()


def test_onpolicy_cli_never_measures_its_calibration_prompts(tmp_path, monkeypatch, capsys):
    pytest.importorskip("steve.quant")
    import json

    from steve.utils import write_jsonl
    from benchmarks.evaluate import main

    model, words = tiny(), tokenizer()
    seen = {}

    def load(key, study, device):
        seen.update(key=key, device=device)
        return model, words

    monkeypatch.setattr("steve.replica.load_target", load)
    study = tmp_path / "study.toml"
    study.write_text(open("configs/study.dev.toml").read().replace("[models.qwen3_8b]", "[models.tiny]"))
    manifest, output = tmp_path / "prompts.jsonl", tmp_path / "onpolicy.json"
    rows = [
        {"prompt_id": f"p{i}", "dataset": "synthetic", "split": "smoke", "prompt": f"w{i + 3}"}
        for i in range(6)
    ]
    write_jsonl(manifest, rows)
    command = ["--study", str(study), "onpolicy", "--model", "tiny", "--precision", "int4"]
    command += ["--manifest", str(manifest), "--calibration", str(manifest), "--calibrate"]
    command += ["--limit", "2", "--rollout-tokens", "8", "--starts", "1", "--device", "cpu"]
    main([*command, "--output", str(output)])
    result = json.loads(output.read_text())
    assert seen == {"key": "tiny", "device": "cpu"}
    assert result["calibration_prompts"] == ["p0", "p2"] and result["prompts"] == ["p1", "p3"]
    assert [row["variant"] for row in result["rows"]] == ["ptq", "calibrated"]
    assert result["rows"][1]["quantization"]["calibration"]["sequences"] == 2
    assert set(result["rows"][0]["survival"]) == {"8", "16", "32", "64"}
    assert "Emulated quantization" in capsys.readouterr().out
    with pytest.raises(ValueError, match="not used for calibration"):
        run_onpolicy(load_study(study), "tiny", rows[:2], rows[1:3], ["int4"], calibrate=True)


def test_torch_backend_loads_any_checkpoint_named_by_the_study(tmp_path):
    pytest.importorskip("steve.quant")
    from steve import replica as torch_backend

    checkpoint = tmp_path / "checkpoint"
    tiny().save_pretrained(checkpoint)
    tokenizer().save_pretrained(checkpoint)
    study = load_study("configs/study.dev.toml")
    study["models"] = {"local": {"target": str(checkpoint), "revision": "main"}}
    study["torch"] = {"device": "cpu", "replica_dir": str(tmp_path / "none")}
    study["replica_cache"] = {"int4": "nvfp4"}
    try:
        experiment = Experiment("local", "replica_to_target", replica_precision="int4")
        runtime = load_models(experiment, study, "torch")
        metadata = runtime.metadata
        assert metadata["activation_dtype"] == metadata["cache_dtype"] == study["cache_dtype"]
        assert metadata["target_checkpoint"] == str(checkpoint) and metadata["device"] == "cpu"
        assert metadata["replica"]["cache_precision"] == "nvfp4"
        prefix = runtime.encode("w5 w6 w7", study["thinking"])
        assert prefix == (5, 6, 7, 2)
        result = runtime.generate(experiment, prefix, Schedule(1, 8), 16)
        assert runtime.decode(result.token_ids).startswith("w")
        target = runtime.target.model
        runtime.close()
        # The next configuration of the same model reuses the loaded BF16 target.
        again = load_models(Experiment("local", "bf16_ar"), study, "torch")
        assert again.target.model is target and again.replica is None
        study["models"]["local"]["model_class"] = "Qwen3ForCausalLM"
        study["torch"]["dtype"] = "float32"
        other = load_models(Experiment("local", "bf16_ar"), study, "torch")
        assert other.target.model is not target
        assert other.metadata["activation_dtype"] == "float32"
    finally:
        torch_backend._LOADED.clear()
