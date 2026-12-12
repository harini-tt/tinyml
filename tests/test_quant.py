"""Bit-level checks for the quantization reference: tiny tensors and models, no network."""

import copy
import dataclasses
import json
import math

import pytest

torch = pytest.importorskip("torch")

from steve import quant  # noqa: E402
from steve.quant import SCHEMES, QuantLinear, freeze, pack, quantize_model, quantize_tensor, unpack  # noqa: E402

QUANTIZED = ["nvfp4", "int8", "int4", "int2", "int1"]
E4M3_SCHEMES = ["nvfp4", "int4", "int2", "int1"]  # FP8 E4M3 group scale x FP32 tensor scale
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
LEVELS = {
    "nvfp4": {s * v for v in E2M1 for s in (1, -1)},
    "int8": set(range(-127, 128)),
    "int4": set(range(-7, 8)),
    "int2": {-3, -1, 1, 3},
    "int1": {-1, 1},
}
BITS = {"nvfp4": 4.5, "int8": 8.5, "int4": 4.5, "int2": 2.5, "int1": 1.5}
# Every finite non-negative FP8 E4M3 value, from the bit layout S.EEEE.MMM (bias 7).
E4M3 = [
    m / 8 * 2.0**-6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    for e, m in ((byte >> 3, byte & 7) for byte in range(0x7F))
]


def weights(*shape, seed=0, std=0.05):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * std


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def full_scale(p):
    return p.scale.float() if p.scale2 is None else p.scale.float() * p.scale2


@pytest.mark.parametrize("scheme", QUANTIZED)
@pytest.mark.parametrize("method", ["absmax", "mse"])
def test_every_value_is_a_documented_level_times_its_stored_scale(scheme, method):
    p = pack(weights(32, 96), scheme, method=method)
    levels = unpack(p).unflatten(-1, (-1, SCHEMES[scheme].group)) / full_scale(p).unsqueeze(-1)
    seen = set(levels.unique().tolist())
    assert seen <= LEVELS[scheme] == set(SCHEMES[scheme].levels)
    assert scheme == "int8" or seen == LEVELS[scheme]
    assert {max(seen), min(seen)} == {max(LEVELS[scheme]), min(LEVELS[scheme])}


def test_e2m1_rounds_ties_to_even_and_packs_nibbles_like_modelopt():
    # amax 6 gives tensor scale 2^-8 and block scale 256, i.e. an effective scale of 1.
    ties = [6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    x = torch.tensor(ties + [-0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.26])
    expected = [float(v) for v in "6 0 1 1 2 2 4 4 -0 -1 -1 -2 -2 -4 -4 .5".split()]
    assert quantize_tensor(x, "nvfp4").tolist() == expected
    p = pack(x, "nvfp4")
    # sign << 3 | index, even element in the low nibble; -0.25 keeps its sign bit (0x8).
    assert p.codes.tolist() == [0x07, 0x22, 0x44, 0x66, 0xA8, 0xCA, 0xEC, 0x1E]
    assert p.scale.view(torch.uint8).tolist() == [0x78] and p.scale2.item() == 2.0**-8
    # With those scales held fixed, anything beyond the top level saturates at +-6.
    fixed = {"scale": p.scale.float(), "scale2": p.scale2}
    wild = torch.tensor([7.9, -100.0, 5.01, -5.0] * 4)
    assert quantize_tensor(wild, "nvfp4", **fixed).tolist() == [6.0, -6.0, 6.0, -4.0] * 4


def test_e4m3_rounding_matches_the_bit_layout_and_torch_cast():
    table = torch.tensor(E4M3)
    assert torch.equal(
        torch.arange(0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn).float(), table
    )
    midpoints = (table[1:] + table[:-1]) / 2  # exact ties must go to the even mantissa
    t = torch.cat(
        [table, midpoints, 10 ** torch.linspace(-5, 4, 4001), weights(4000, std=30).abs()]
    )
    mine = quant._e4m3(t)
    assert torch.isin(mine, table[1:]).all()
    native = t.clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn).float()
    assert torch.equal(mine, native)


@pytest.mark.parametrize("method", ["absmax", "mse"])
def test_nvfp4_storage_decodes_by_the_published_formula(method):
    w = weights(24, 160, seed=3) * 10 ** torch.linspace(-3, 1, 24).unsqueeze(-1)
    p = pack(w, "nvfp4", method=method)
    assert p.codes.dtype == torch.uint8 and p.codes.shape == (24, 80)
    assert p.scale.dtype == torch.float8_e4m3fn and p.scale.shape == (24, 10)
    assert p.scale2.dtype == torch.float32 and p.scale2.ndim == 0
    assert math.frexp(p.scale2.item())[0] == 0.5  # power-of-two tensor scale
    assert p.nbytes == 24 * 80 + 24 * 10 + 4
    raw = p.scale.view(torch.uint8)
    assert (raw <= 0x7E).all() and (raw > 0).all()  # finite, positive, representable
    block = torch.tensor(E4M3)[raw.long()]
    assert block.max() <= 448
    assert method == "mse" or block.max() > 224  # unclipped, the largest block is in the top binade
    nibbles = torch.stack([p.codes & 0xF, p.codes >> 4], -1).flatten(-2)
    element = torch.tensor(E2M1)[(nibbles & 7).long()] * torch.where(nibbles & 8 > 0, -1.0, 1.0)
    decoded = element.unflatten(-1, (-1, 16)) * (block * p.scale2).unsqueeze(-1)
    assert torch.equal(decoded.flatten(-2), quantize_tensor(w, "nvfp4", method=method))


def modelopt_nvfp4(w):
    """Port of NVFP4QTensor.quantize/dequantize (NVIDIA Model-Optimizer, nvfp4_tensor.py)."""
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    scale2 = w.abs().amax().float() / (6.0 * 448.0)
    blocks = w.unflatten(-1, (-1, 16))
    scale = blocks.abs().amax(-1).float() / (6.0 * scale2)
    scale = torch.where(scale == 0, 1.0, scale).clamp(min=2**-9, max=448.0).to(torch.float8_e4m3fn)
    inverse = (
        (scale.to(torch.float32) * scale2).reciprocal().clamp(max=torch.finfo(torch.float32).max)
    )
    y = (blocks * inverse.unsqueeze(-1)).flatten(-2)
    code = torch.searchsorted(bounds, y.abs(), out_int32=True).to(torch.uint8)
    code += torch.any(y.abs().unsqueeze(-1) == bounds[[1, 3, 5]], dim=-1).to(torch.uint8)
    code += (y < 0).to(torch.uint8) << 3
    packed = torch.bitwise_left_shift(code[..., 1::2], 4) | code[..., 0::2]
    decoded = values[code.long()].unflatten(-1, (-1, 16)) * (scale.float() * scale2).unsqueeze(-1)
    return packed, scale, scale2, decoded.flatten(-2)


def test_nvfp4_with_the_amax_tensor_scale_is_bit_identical_to_modelopt():
    reference = dataclasses.replace(SCHEMES["nvfp4"], global_scale="amax")
    for seed in range(8):
        w = weights(16, 128, seed=seed) * 10 ** torch.linspace(-4, 2, 16).unsqueeze(-1)
        w[2, 16:48] = 0  # all-zero blocks store scale 1.0
        w[5, :8] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]) * w[5].abs().max() / 6
        packed, scale, scale2, decoded = modelopt_nvfp4(w)
        p = pack(w, reference)
        assert torch.equal(p.codes, packed)
        assert torch.equal(p.scale.view(torch.uint8), scale.view(torch.uint8))
        assert torch.equal(p.scale2, scale2)
        assert torch.equal(unpack(p), decoded)
        # The default power-of-two tensor scale changes only where scales land, not quality.
        assert abs(rel(quantize_tensor(w, "nvfp4"), w) - rel(decoded, w)) < 0.01


@pytest.mark.parametrize("scheme", QUANTIZED)
@pytest.mark.parametrize("method", ["absmax", "mse"])
def test_quantizing_a_quantized_tensor_is_a_no_op(scheme, method):
    for x in (weights(16, 96), weights(3, 5, 37, seed=1, std=3.0)):
        x[..., 1, 32:48] = 0
        once = quantize_tensor(x, scheme, method=method)
        assert torch.equal(quantize_tensor(once, scheme, method=method), once)
        assert torch.equal(quantize_tensor(once, scheme), once)


@pytest.mark.parametrize("scheme", E4M3_SCHEMES)
def test_e4m3_schemes_dequantize_exactly_into_bf16_and_fp16(scheme):
    for dtype in (torch.bfloat16, torch.float16):
        x = weights(16, 96).to(dtype)
        once = quantize_tensor(x, scheme, method="mse")
        assert once.dtype == dtype
        assert torch.equal(once.float(), quantize_tensor(x.float(), scheme, method="mse"))
        assert torch.equal(quantize_tensor(once, scheme, method="mse"), once)


@pytest.mark.parametrize("scheme", list(SCHEMES))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64])
def test_pack_unpack_equals_fake_quant_at_the_real_bit_width(scheme, dtype):
    sch = SCHEMES[scheme]
    for shape in [(8, 64), (3, 5, 37), (7,), (2, 16), (4, 1)]:
        for method in ("absmax", "mse"):
            x = weights(*shape, seed=len(shape)).to(dtype)
            p = pack(x, scheme, method=method)
            fake = quantize_tensor(x, scheme, method=method)
            restored = unpack(p)
            assert restored.dtype == fake.dtype == dtype and restored.shape == fake.shape == x.shape
            assert torch.equal(restored, fake)
            if scheme == "bf16":
                assert fake is x and p.nbytes == x.numel() * x.element_size()
                continue
            n, rows = shape[-1], math.prod(shape[:-1])
            assert p.codes.shape == (*shape[:-1], math.ceil(n * sch.bits / 8))
            assert p.scale.shape == (*shape[:-1], math.ceil(n / sch.group))
            scale_bytes = 1 if sch.scale == "e4m3" else 2
            tensor_scale = 4 if sch.scale == "e4m3" else 0
            groups = rows * math.ceil(n / sch.group)
            assert p.nbytes == p.codes.numel() + groups * scale_bytes + tensor_scale
    big = pack(weights(64, 1024), scheme)
    if scheme != "bf16":
        assert 8 * big.nbytes / (64 * 1024) == pytest.approx(BITS[scheme], abs=1e-3)


@pytest.mark.parametrize("method", ["absmax", "mse"])
def test_error_orders_by_precision_and_the_search_never_hurts(method):
    w = weights(64, 256)
    error = {s: rel(quantize_tensor(w, s, method=method), w) for s in SCHEMES}
    assert error["bf16"] == 0 < error["int8"] < min(error["nvfp4"], error["int4"])
    assert max(error["nvfp4"], error["int4"]) < error["int2"] < error["int1"] < 1
    for scheme in QUANTIZED:
        searched = rel(quantize_tensor(w, scheme, method="mse"), w)
        assert searched <= rel(quantize_tensor(w, scheme), w) + 1e-9
    assert rel(quantize_tensor(w, "int2", method="mse"), w) < 0.9 * rel(
        quantize_tensor(w, "int2"), w
    )


@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_straight_through_gradient(scheme):
    x = weights(4, 40).requires_grad_()
    coefficient = weights(4, 40, seed=1)
    y = quantize_tensor(x, scheme, ste=True)
    assert torch.equal(y.detach(), quantize_tensor(x.detach(), scheme))
    (y * coefficient).sum().backward()
    assert torch.equal(x.grad, coefficient)
    assert scheme == "bf16" or not quantize_tensor(x, scheme).requires_grad


@pytest.mark.parametrize("scheme", QUANTIZED)
def test_zeros_scaling_and_invalid_inputs(scheme):
    assert not quantize_tensor(torch.zeros(3, 40), scheme).any()
    x = weights(4, 64)
    x[1, 16:48] = 0  # whole groups of zeros stay zero, even on grids without a zero level
    assert not quantize_tensor(x, scheme, method="mse")[1, 16:48].any()
    if SCHEMES[scheme].kind != "odd":  # ...and elsewhere zero is a level
        x[2, 3] = 0
        assert quantize_tensor(x, scheme)[2, 3] == 0
    for factor in (2.0**-30, 2.0**20):  # floating scales: exact power-of-two equivariance
        assert torch.equal(quantize_tensor(x * factor, scheme), quantize_tensor(x, scheme) * factor)
    wide = weights(2, 64) * torch.tensor([1e-12, 1e9]).repeat_interleave(32)
    assert torch.isfinite(quantize_tensor(wide, scheme, method="mse")).all()
    for bad in (float("nan"), float("inf"), float("-inf")):
        poisoned = x.clone()
        poisoned[0, 0] = bad
        with pytest.raises(ValueError, match="non-finite"):
            quantize_tensor(poisoned, scheme)
        with pytest.raises(ValueError, match="non-finite"):
            pack(poisoned, scheme)
    with pytest.raises(TypeError):
        quantize_tensor(torch.ones(4, dtype=torch.long), scheme)
    with pytest.raises(ValueError, match="Unknown scheme"):
        quantize_tensor(x, "int3")
    with pytest.raises(ValueError, match="Unknown method"):
        quantize_tensor(x, scheme, method="gptq")
    assert quantize_tensor(torch.zeros(0, 16), scheme).shape == (0, 16)


def test_vector_tensor_scale_makes_kv_quantization_token_local():
    local = dataclasses.replace(SCHEMES["nvfp4"], global_scale="vector")
    kv = weights(2, 3, 6, 32, std=1.0)  # [batch, heads, tokens, head_dim]
    whole = quantize_tensor(kv, local)
    assert torch.equal(whole[:, :, 2:4], quantize_tensor(kv[:, :, 2:4], local))
    loud = kv.clone()
    loud[0, 0, 0] *= 1e7  # one huge token must not change any other token
    assert torch.equal(quantize_tensor(loud, local)[:, :, 1:], whole[:, :, 1:])
    assert not torch.equal(quantize_tensor(loud, "nvfp4")[:, :, 1:], whole[:, :, 1:])
    p = pack(kv, local)
    assert p.scale2.shape == (2, 3, 6, 1) and torch.equal(unpack(p), whole)
    assert torch.equal(quantize_tensor(kv, "int8")[:, :, :2], quantize_tensor(kv[:, :, :2], "int8"))


def test_activation_weighted_search_lowers_output_error_on_a_linear():
    spread = 10 ** torch.linspace(-1.5, 1.5, 64)  # anisotropic input features
    inputs = [weights(1, 256, 64, seed=i, std=1.0) * spread for i in range(4)]
    for scheme in ("nvfp4", "int4", "int2", "int1"):
        error = {}
        for name, options in {
            "absmax": {"method": "absmax"},
            "mse": {},
            "act_mse": {"calibration": inputs},
        }.items():
            torch.manual_seed(0)
            model = torch.nn.Sequential(torch.nn.Linear(64, 48, bias=False))
            exact = torch.cat([model(x) for x in inputs]).detach()
            report = quantize_model(model, scheme, **options)
            assert report["method"] == name and not model[0]._forward_pre_hooks
            error[name] = rel(torch.cat([model(x) for x in inputs]), exact)
        assert error["act_mse"] < error["mse"] <= error["absmax"]
        assert report["layers"]["0"]["rel_output_error"] == pytest.approx(error["act_mse"], rel=0.2)


# Model-level checks on a tiny randomly initialised Qwen3 causal LM.
transformers = pytest.importorskip("transformers")
LINEARS = 14  # 2 layers x (q, k, v, o, gate, up, down)


def tiny(seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    config = transformers.Qwen3Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=160,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    return transformers.Qwen3ForCausalLM(config).eval().to(dtype)


def rollouts(count=4, length=24):
    generator = torch.Generator().manual_seed(7)
    return [torch.randint(0, 96, (1, length), generator=generator) for _ in range(count)]


def logits(model, ids):
    with torch.no_grad():
        return torch.cat([model(i).logits for i in ids]).float()


@pytest.mark.parametrize("scheme", QUANTIZED)
def test_quantize_model_skip_rules_and_report(scheme):
    model = tiny()
    original = copy.deepcopy(model.state_dict())
    report = quantize_model(model, scheme)
    assert json.loads(json.dumps(report)) == report
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    assert report["skipped"] == ["lm_head"] and len(names) == LINEARS + 1
    assert set(report["layers"]) == set(names) - {"lm_head"}
    assert report["scheme"] == scheme and report["method"] == "mse" and not report["trainable"]
    assert report["calibration"] is None and report["format"]["levels"] == sorted(LEVELS[scheme])
    assert report["layers_quantized"] == LINEARS
    packed_bytes = 0
    for name, tensor in model.state_dict().items():
        layer = report["layers"].get(name.removesuffix(".weight"))
        if layer is None:  # embeddings, norms and the tied lm_head are untouched
            assert torch.equal(tensor, original[name])
            continue
        p = model.get_submodule(name.removesuffix(".weight")).quant_packed
        assert torch.equal(tensor, unpack(p)) and not torch.equal(tensor, original[name])
        assert layer["shape"] == list(tensor.shape)
        assert layer["rel_error"] == pytest.approx(rel(tensor, original[name]), rel=1e-5)
        tensor_scale = 32 / tensor.numel() if scheme in E4M3_SCHEMES else 0  # one FP32 each
        assert layer["bits_per_weight"] == 8 * p.nbytes / tensor.numel()
        assert layer["bits_per_weight"] == pytest.approx(BITS[scheme] + tensor_scale, abs=1e-12)
        packed_bytes += p.nbytes
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert report["packed_bytes"] == packed_bytes
    assert report["weights_quantized"] == sum(
        math.prod(v["shape"]) for v in report["layers"].values()
    )
    assert report["bits_per_weight"] == 8 * packed_bytes / report["weights_quantized"]
    assert BITS[scheme] <= report["bits_per_weight"] < report["model_bits_per_param"] < 32
    errors = [v["rel_error"] for v in report["layers"].values()]
    assert report["mean_rel_error"] == pytest.approx(sum(errors) / LINEARS)
    assert 0 < report["mean_rel_error"] < 1
    if scheme in E4M3_SCHEMES:  # fusable siblings share one power-of-two weight_scale_2
        attention = model.model.layers[0].self_attn
        projections = [attention.q_proj, attention.k_proj, attention.v_proj, attention.o_proj]
        shared = {m.quant_packed.scale2.item() for m in projections}
        assert len(shared) == 1 and math.frexp(shared.pop())[0] == 0.5

    partial = tiny()
    report = quantize_model(partial, scheme, skip=("lm_head", "mlp", "layers.1."))
    assert report["layers_quantized"] == 4 and len(report["skipped"]) == LINEARS + 1 - 4
    assert all(".layers.0.self_attn." in name for name in report["layers"])
    assert torch.equal(
        partial.model.layers[0].mlp.up_proj.weight, original["model.layers.0.mlp.up_proj.weight"]
    )


def test_bf16_scheme_reports_the_container_and_changes_nothing():
    model = tiny(dtype=torch.bfloat16)
    original = copy.deepcopy(model.state_dict())
    report = quantize_model(model, "bf16", calibration=rollouts(), trainable=True)
    assert (
        report["method"] == "none" and report["bits_per_weight"] == 16 and not report["trainable"]
    )
    assert report["mean_rel_error"] == 0 and report["layers_quantized"] == LINEARS
    assert not any(isinstance(m, QuantLinear) for m in model.modules())
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("scheme", QUANTIZED)
def test_trainable_layers_match_ptq_take_gradients_and_freeze_exactly(scheme):
    ids = rollouts()
    ptq, student = tiny(), tiny()
    keys = list(student.state_dict())
    quantize_model(ptq, scheme, calibration=ids)
    report = quantize_model(student, scheme, calibration=ids, trainable=True)
    assert report["trainable"] and report["method"] == "act_mse"
    layers = [m for m in student.modules() if isinstance(m, QuantLinear)]
    assert len(layers) == LINEARS and isinstance(student.lm_head, torch.nn.Linear)
    assert torch.equal(logits(student, ids), logits(ptq, ids))  # starts at the PTQ replica

    latent = [layer.weight for layer in layers]
    before = [w.detach().clone() for w in latent]
    optimizer = torch.optim.SGD(latent, lr=0.05)
    student(ids[0]).logits.square().mean().backward()
    assert all(w.grad is not None and w.grad.isfinite().all() and w.grad.any() for w in latent)
    optimizer.step()
    assert all(
        not torch.equal(w, b) for w, b in zip(latent, before, strict=True)
    )  # latent stays full precision
    trained = logits(student, ids)
    assert not torch.equal(trained, logits(ptq, ids))

    freeze(student)
    assert not any(isinstance(m, QuantLinear) for m in student.modules())
    assert list(student.state_dict()) == keys
    assert torch.equal(logits(student, ids), trained)  # baking changes nothing
    for module in student.modules():
        if hasattr(module, "quant_packed"):
            assert type(module) is torch.nn.Linear
            assert torch.equal(module.weight, unpack(module.quant_packed))
            again = pack(
                module.weight.data,
                scheme,
                scale=module.quant_packed.scale.float(),
                scale2=module.quant_packed.scale2,
            )
            assert torch.equal(unpack(again), module.weight)  # already on its grid


def test_requantizing_a_trainable_model_rederives_scales_from_latent_weights():
    ids = rollouts()
    student = tiny()
    quantize_model(student, "int2", trainable=True)
    start = logits(student, ids)
    layer = student.model.layers[0].mlp.down_proj
    with torch.no_grad():
        layer.weight.mul_(4.0)
    stale = layer.scale * layer.scale2
    assert torch.equal(logits(student, ids), start) is False  # grid no longer fits the weight
    report = quantize_model(student, "int2", trainable=True)  # QuantLinear stays, scales follow
    assert report["layers_quantized"] == LINEARS and student.model.layers[0].mlp.down_proj is layer
    assert torch.equal(layer.scale * layer.scale2, stale * 4)
    report = quantize_model(student, "nvfp4")  # ...or bake straight to another scheme
    assert not any(isinstance(m, QuantLinear) for m in student.modules())
    assert student.model.layers[0].mlp.down_proj.quant_packed.scheme.name == "nvfp4"


@pytest.mark.parametrize("scheme", ["nvfp4", "int2"])
def test_calibration_improves_output_error_over_absmax(scheme):
    ids = rollouts(8)
    target = tiny()
    exact = logits(target, ids)
    error = {}
    for name, options in {"absmax": {"method": "absmax"}, "act_mse": {"calibration": ids}}.items():
        replica = copy.deepcopy(target)
        report = quantize_model(replica, scheme, **options)
        assert report["method"] == name
        error[name] = (logits(replica, ids) - exact).square().mean().item()
        hooks = [m._forward_pre_hooks for m in replica.modules()]
        assert not any(hooks)
    assert report["calibration"] == {"sequences": 8, "tokens": 8 * 24}
    assert all("rel_output_error" in layer for layer in report["layers"].values())
    assert error["act_mse"] < (0.8 if scheme == "int2" else 1.0) * error["absmax"]
    with pytest.raises(ValueError, match="no sequences"):
        quantize_model(copy.deepcopy(target), scheme, calibration=[])


@pytest.mark.parametrize("scheme", QUANTIZED)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_checkpoint_round_trip(tmp_path, scheme, dtype):
    safetensors = pytest.importorskip("safetensors.torch")
    ids = rollouts(2)
    model = tiny(dtype=dtype)
    full_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    report = quantize_model(model, scheme)
    path = tmp_path / "replica.safetensors"
    saved = quant.save_packed(model, path, {"note": "tiny", "bits": report["bits_per_weight"]})
    assert saved["packed_bytes"] == report["packed_bytes"]
    rest = full_bytes - report["weights_quantized"] * model.lm_head.weight.element_size()
    header = saved["file_bytes"] - saved["packed_bytes"] - rest  # names, shapes, metadata
    assert 0 < header < 16384

    raw = safetensors.load_file(path)
    name = "model.layers.0.self_attn.q_proj"
    assert raw[f"{name}.weight"].dtype == torch.uint8
    assert "lm_head.weight" not in raw  # tied to the embedding: stored once
    if scheme in E4M3_SCHEMES:
        assert raw[f"{name}.weight_scale"].dtype == torch.float8_e4m3fn
        assert raw[f"{name}.weight_scale_2"].dtype == torch.float32
    else:
        assert (
            raw[f"{name}.weight_scale"].dtype == torch.bfloat16
            and f"{name}.weight_scale_2" not in raw
        )

    fresh = tiny(seed=1, dtype=dtype)
    assert quant.load_packed(fresh, path) == {"note": "tiny", "bits": report["bits_per_weight"]}
    assert fresh.lm_head.weight is fresh.model.embed_tokens.weight
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in fresh.state_dict().items())
    assert torch.equal(logits(fresh, ids), logits(model, ids))
    packed, others, extra = quant.read_packed(path)
    assert len(packed) == LINEARS and extra["note"] == "tiny" and "lm_head.weight" in others
    assert torch.equal(unpack(packed[name]), model.get_submodule(name).weight)

    with torch.no_grad():
        model.get_submodule(name).weight.add_(1.0)
    with pytest.raises(ValueError, match="changed after"):
        quant.save_packed(model, tmp_path / "stale.safetensors")


def test_checkpoints_need_frozen_packed_layers_and_survive_a_bf16_cast(tmp_path):
    student = tiny()
    with pytest.raises(ValueError, match="No packed layers"):
        quant.save_packed(student, tmp_path / "none.safetensors")
    quantize_model(student, "nvfp4", trainable=True)
    with pytest.raises(ValueError, match="freeze"):
        quant.save_packed(student, tmp_path / "latent.safetensors")
    freeze(student)
    reference = logits(student, rollouts(1))
    student.to(torch.bfloat16)  # trained in FP32, served in BF16: NVFP4 values survive the cast
    quant.save_packed(student, tmp_path / "cast.safetensors")
    fresh = tiny(seed=2, dtype=torch.bfloat16)
    quant.load_packed(fresh, tmp_path / "cast.safetensors")
    for module in fresh.modules():
        if hasattr(module, "quant_packed"):
            assert module.weight.dtype == torch.bfloat16
            assert torch.equal(module.weight.float(), unpack(module.quant_packed).float())
    assert (logits(fresh, rollouts(1)) - reference).abs().max() < 0.5  # BF16 activations only
    with pytest.raises(ValueError, match="not a tinyml-quant"):
        from safetensors.torch import save_file

        save_file({"x": torch.zeros(1)}, tmp_path / "plain.safetensors")
        quant.read_packed(tmp_path / "plain.safetensors")
