"""Bit-accurate low-bit quantization for replica weights and KV tensors.

A hardware-independent numerical reference (CPU/MPS/CUDA): fake-quant, true packed
storage and packed checkpoints. It reproduces the values a low-bit kernel would
compute with; it runs no fast kernels and is never eligible for reported speedups.

Every scheme splits the last dim into groups, keeps one scale per group and rounds
x / scale to the nearest level, so dequant = level * scale:

  scheme  levels, in units of the group scale      group  group scale             bits/weight
  bf16    identity                                 -      -                       container
  nvfp4   FP4 E2M1: +-{0, .5, 1, 1.5, 2, 3, 4, 6}  16     FP8 E4M3 x FP32/tensor  4.5
  int8    integers -127..127                       32     BF16                    8.5
  int4    integers -7..7                           16     as nvfp4                4.5
  int2    {-3, -1, +1, +3}         (no zero)       16     as nvfp4                2.5
  int1    {-1, +1}: sign * scale   (no zero)       16     as nvfp4                1.5

nvfp4 is NVIDIA's format as TensorRT Model Optimizer writes it: a code is
sign << 3 | index into E2M1, two per byte with the even column in the low nibble;
value = e2m1 * (float32(e4m3) * weight_scale_2); elements and E4M3 scales round to
nearest-even and saturate; all-zero blocks store scale 1.0. One deliberate choice:
weight_scale_2 defaults to the smallest power of two that keeps every block scale
<= 448 rather than ModelOpt's amax / (6 * 448). Any FP32 value is valid NVFP4 (ModelOpt
pins it to 2^m itself when casting MXFP4), and a power of two makes every dequantized
value fit BF16/FP16 exactly: fake-quant weights in a BF16 model are then precisely the
kernel's values, and requantizing them is a no-op (while block scales stay in E4M3's
normal range, i.e. within about 2^14 of the tensor's largest). For ModelOpt's rule use
dataclasses.replace(SCHEMES["nvfp4"], global_scale="amax"); global_scale="vector"
keeps one power-of-two scale per last-dim vector, so KV entries quantize independently.
This is weight/KV quantization only: activations stay in the model's dtype (W4A16).

int4/int2/int1 reuse that scale container, so they differ from nvfp4 only in the
element grid and also dequantize exactly into BF16. int8 needs a finer scale (BF16)
and is exact in FP16/FP32 containers only. int1's scale is mean|x| (XNOR-Net); every
other scale is absmax / top level. Whole groups of zeros stay zero; a zero inside a
nonzero int2/int1 group becomes +scale because those grids have no zero level.

Scale selection: "absmax" uses the rule above; "mse" also tries per-group clip ratios
and keeps the least squared error, weighted by per-input-feature activation second
moments when calibration data is given (a diagonal proxy for output error).
"""

import json
import math
import os
from collections import defaultdict
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E4M3_MAX, E4M3_MIN = 448.0, 2.0**-9
GRID = {  # clip ratios tried by the MSE search; 1.0 first so ties keep absmax
    "amax": tuple(1 - 0.05 * i for i in range(14)),
    "mean": (1.0, 0.7, 0.8, 0.9, 1.1, 1.2, 1.35, 1.5),
}
FORMAT = "tinyml-quant/1"


@dataclass(frozen=True)
class Scheme:
    name: str
    bits: int  # stored bits per element
    group: int  # elements per scale along the last dim
    top: float  # largest level, in units of the group scale
    kind: str  # "none" | "e2m1" | "int" (integers) | "odd" (odd integers, no zero)
    scale: str = "e4m3"  # "e4m3": FP8 E4M3 group scale x FP32 tensor scale | "bf16"
    global_scale: str = "pow2"  # FP32 scale rule: "pow2" | "amax" (ModelOpt) | "vector"

    @property
    def stat(self) -> str:
        return "mean" if self.bits == 1 else "amax"

    @property
    def levels(self) -> tuple[float, ...]:
        if self.kind == "none":
            return ()
        if self.kind == "e2m1":
            return tuple(sorted({s * v for v in E2M1 for s in (-1.0, 1.0)}))
        top = int(self.top)
        return tuple(float(v) for v in range(-top, top + 1, 2 if self.kind == "odd" else 1))


SCHEMES: dict[str, Scheme] = {
    "bf16": Scheme("bf16", 16, 1, 0.0, "none"),
    "nvfp4": Scheme("nvfp4", 4, 16, 6.0, "e2m1"),
    "int8": Scheme("int8", 8, 32, 127.0, "int", scale="bf16"),
    "int4": Scheme("int4", 4, 16, 7.0, "int"),
    "int2": Scheme("int2", 2, 16, 3.0, "odd"),
    "int1": Scheme("int1", 1, 16, 1.0, "odd"),
}


def _scheme(scheme: str | Scheme) -> Scheme:
    if isinstance(scheme, Scheme):
        return scheme
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown scheme {scheme!r}; expected one of {sorted(SCHEMES)}")
    return SCHEMES[scheme]


def _check(x: torch.Tensor) -> None:
    if not torch.is_tensor(x) or not x.is_floating_point() or x.ndim < 1:
        raise TypeError("Expected a floating-point tensor with at least one dimension")
    if not torch.isfinite(x).all():
        raise ValueError("Cannot quantize non-finite values")


def _e4m3(t: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even onto FP8 E4M3, saturating to [2^-9, 448] like ModelOpt."""
    exponent = torch.frexp(t)[1].clamp(min=-5)  # subnormals share the 2^-9 step
    step = torch.ldexp(torch.ones_like(t), exponent - 4)  # 3 mantissa bits
    return ((t / step).round() * step).clamp(E4M3_MIN, E4M3_MAX)


def _tensor_scale(stat: torch.Tensor, sch: Scheme) -> torch.Tensor:
    """FP32 scale above the E4M3 group scales, from the unclipped group statistics.

    "amax" is ModelOpt's amax / (6 * 448). "pow2" is the smallest power of two that keeps
    every group scale <= 448; "vector" does that per last-dim vector ([..., 1]), which
    makes each vector's result independent of the rest of the tensor (KV entries).
    """
    peak = stat.amax(-1, keepdim=True) if sch.global_scale == "vector" else stat.max()
    value = peak / (sch.top * E4M3_MAX)
    if sch.global_scale != "amax":
        mantissa, exponent = torch.frexp(value * max(GRID[sch.stat]))
        exponent = (exponent - (mantissa == 0.5).int()).clamp(min=-126)
        value = torch.ldexp(torch.ones_like(value), exponent)
    return torch.where(value > 0, value, torch.ones_like(value))


def _scales(target: torch.Tensor, sch: Scheme, scale2) -> torch.Tensor:
    """Round the wanted top-level magnitude of each group to a scale exactly as stored."""
    if sch.scale == "bf16":
        return (target / sch.top).to(torch.bfloat16).float()
    zero = 0.0 if sch.kind == "odd" else 1.0  # ModelOpt stores 1.0; no-zero grids need 0
    return torch.where(target > 0, _e4m3(target / (sch.top * scale2)), zero)


def _levels(xg: torch.Tensor, scale: torch.Tensor, sch: Scheme) -> torch.Tensor:
    # Multiply by the correctly rounded reciprocal, as ModelOpt's NVFP4 kernels do.
    y = xg * scale.reciprocal().clamp(max=torch.finfo(torch.float32).max).unsqueeze(-1)
    if sch.kind == "int":
        return y.round().clamp(-sch.top, sch.top)
    if sch.kind == "odd":
        return ((y / 2).floor() * 2 + 1).clamp(-sch.top, sch.top)
    a = y.abs()  # E2M1 is a tiny float: step .5 below 2, 1 below 4, 2 up to 6
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    q = ((a / step).round() * step).clamp(max=sch.top)
    return torch.where(y < 0, -q, q)


def _groups(x: torch.Tensor, sch: Scheme) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (float32 x in zero-padded groups [..., G, g], per-group statistic [..., G])."""
    pad = -x.shape[-1] % sch.group
    xg = F.pad(x.detach().float(), (0, pad)).unflatten(-1, (-1, sch.group))
    if sch.stat == "amax":
        return xg, xg.abs().amax(-1)
    count = torch.full(xg.shape[-2:-1], float(sch.group), device=x.device)
    count[-1] -= pad
    return xg, xg.abs().sum(-1) / count


def _encode(x, sch: Scheme, method="absmax", importance=None, scale=None, scale2=None):
    """-> (levels [..., G, g], group scale as stored [..., G], tensor scale, their product)."""
    if method not in ("absmax", "mse"):
        raise ValueError(f"Unknown method {method!r}; expected 'absmax' or 'mse'")
    xg, stat = _groups(x, sch)
    if scale2 is not None:
        scale2 = torch.as_tensor(scale2, dtype=torch.float32, device=x.device)
    elif sch.scale == "e4m3":
        scale2 = _tensor_scale(stat, sch)

    def full(stored):
        return stored if scale2 is None else stored * scale2

    if scale is not None:  # fixed group scales, already exactly encodable
        stored = scale.detach().float()
    elif method == "absmax":
        stored = _scales(stat, sch, scale2)
    else:  # per-group clip ratio with the least (importance-weighted) squared error
        n = x.shape[-1]
        h = torch.ones(n) if importance is None else importance.detach().float()
        if h.shape != (n,):
            raise ValueError("importance must have one entry per last-dim element")
        h = F.pad(h.to(x.device), (0, xg.shape[-1] * xg.shape[-2] - n)).view(-1, sch.group)
        stored = best = None
        for ratio in GRID[sch.stat]:
            trial = _scales(stat * ratio, sch, scale2)
            decoded = _levels(xg, full(trial), sch) * full(trial).unsqueeze(-1)
            error = ((decoded - xg).square() * h).sum(-1)
            if best is None:
                stored, best = trial, error
                continue
            better = error < best
            stored, best = torch.where(better, trial, stored), torch.where(better, error, best)
    return _levels(xg, full(stored), sch), stored, scale2, full(stored)


def quantize_tensor(
    x: torch.Tensor,
    scheme: str | Scheme,
    *,
    ste: bool = False,
    method: str = "absmax",
    importance: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    scale2: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Fake-quant along the last dim: same shape/dtype/device; "bf16" is identity.

    ste=True passes the gradient straight through to x. importance weights the "mse"
    search per last-dim element. scale fixes the group scales (as stored in a Packed);
    scale2 fixes the FP32 tensor scale (a scalar, or [..., 1] per last-dim vector).
    """
    sch = _scheme(scheme)
    _check(x)
    if sch.kind == "none" or x.numel() == 0:
        return x
    with torch.no_grad():
        q, _, _, full = _encode(x, sch, method, importance, scale, scale2)
        out = (q * full.unsqueeze(-1)).flatten(-2)[..., : x.shape[-1]].to(x.dtype)
    return out + (x - x.detach()) if ste else out


@dataclass
class Packed:
    scheme: Scheme
    shape: tuple[int, ...]
    dtype: torch.dtype  # container dtype that unpack() restores
    codes: torch.Tensor  # uint8 [..., ceil(n * bits / 8)], first element in the low bits
    scale: torch.Tensor | None = None  # [..., ceil(n / group)] float8_e4m3fn or bfloat16
    scale2: torch.Tensor | None = None  # float32 tensor scale of E4M3 schemes, 0-dim or [..., 1]

    @property
    def nbytes(self) -> int:
        parts = (self.codes, self.scale, self.scale2)
        return sum(t.numel() * t.element_size() for t in parts if t is not None)


def _to_codes(q: torch.Tensor, sch: Scheme) -> torch.Tensor:
    if sch.kind == "int":  # two's complement
        return q.to(torch.int16).bitwise_and(2**sch.bits - 1).to(torch.uint8)
    if sch.kind == "odd":  # -top -> 0 ... +top -> 2^bits - 1
        return ((q + sch.top) / 2).to(torch.uint8)
    doubled = (q.abs() * 2).to(torch.uint8)  # 0 1 2 3 4 6 8 12 -> index 0..7
    index = doubled.clamp(max=4) + (doubled >= 6) + (doubled >= 8) + (doubled >= 12)
    return index | (torch.signbit(q).to(torch.uint8) << 3)  # -0.0 keeps its sign, as ModelOpt


def _from_codes(codes: torch.Tensor, sch: Scheme) -> torch.Tensor:
    if sch.kind == "int":
        sign = 1 << (sch.bits - 1)
        return ((codes.to(torch.int16) ^ sign) - sign).float()
    if sch.kind == "odd":
        return codes.float() * 2 - sch.top
    value = torch.tensor(E2M1, device=codes.device)[(codes & 7).long()]
    return torch.where(codes & 8 > 0, -value, value)


def _shifts(bits: int, device) -> torch.Tensor:
    return torch.arange(8 // bits, device=device, dtype=torch.uint8) * bits


def pack(
    x: torch.Tensor,
    scheme: str | Scheme,
    *,
    method: str = "absmax",
    importance: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    scale2: torch.Tensor | float | None = None,
) -> Packed:
    """Quantize to real storage; unpack(pack(x, ...)) equals quantize_tensor(x, ...)."""
    sch = _scheme(scheme)
    _check(x)
    if sch.kind == "none":
        return Packed(sch, tuple(x.shape), x.dtype, x.detach().clone())
    if x.numel() == 0:
        raise ValueError("Cannot pack an empty tensor")
    q, stored, scale2, _ = _encode(x, sch, method, importance, scale, scale2)
    per_byte = 8 // sch.bits
    codes = _to_codes(q.flatten(-2)[..., : x.shape[-1]], sch)
    codes = F.pad(codes, (0, -codes.shape[-1] % per_byte)).unflatten(-1, (-1, per_byte))
    codes = (codes << _shifts(sch.bits, x.device)).sum(-1, dtype=torch.uint8)
    if sch.scale == "bf16":
        return Packed(sch, tuple(x.shape), x.dtype, codes, stored.to(torch.bfloat16))
    stored = stored.to(torch.float8_e4m3fn)
    return Packed(sch, tuple(x.shape), x.dtype, codes, stored, scale2.clone())


def unpack(p: Packed) -> torch.Tensor:
    sch, n = p.scheme, p.shape[-1]
    if sch.kind == "none":
        return p.codes.clone()
    codes = (p.codes.unsqueeze(-1) >> _shifts(sch.bits, p.codes.device)) & (2**sch.bits - 1)
    q = F.pad(_from_codes(codes.flatten(-2)[..., :n], sch), (0, -n % sch.group))
    full = p.scale.float() if p.scale2 is None else p.scale.float() * p.scale2
    q = q.unflatten(-1, (-1, sch.group)) * full.unsqueeze(-1)
    return q.flatten(-2)[..., :n].to(p.dtype)


class QuantLinear(nn.Module):
    """nn.Linear with a latent FP weight and STE fake-quant in forward (for distillation).

    The scales are fixed buffers (absmax of the wrapped weight unless given), so the
    grid stays put while the latent weight trains and freeze() reproduces forward
    exactly. Calling quantize_model on the model again re-derives them.
    """

    def __init__(self, linear: nn.Linear, scheme: str | Scheme, scale=None, scale2=None):
        super().__init__()
        self.scheme = _scheme(scheme)
        if self.scheme.kind == "none":
            raise ValueError(f"{self.scheme.name} has nothing to quantize")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight, self.bias = linear.weight, linear.bias
        if scale is None:
            p = pack(linear.weight.data, self.scheme, scale2=scale2)
            scale, scale2 = p.scale, p.scale2
        self.register_buffer("scale", scale.float())  # group scales, values exactly as stored
        self.register_buffer("scale2", scale2)  # FP32 tensor scale or None

    def packed(self) -> Packed:
        return pack(self.weight.data, self.scheme, scale=self.scale, scale2=self.scale2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fixed = {"scale": self.scale, "scale2": self.scale2}
        return F.linear(x, quantize_tensor(self.weight, self.scheme, ste=True, **fixed), self.bias)

    def extra_repr(self) -> str:
        return f"{self.in_features}, {self.out_features}, scheme={self.scheme.name}"


def _moments(model: nn.Module, targets: dict, calibration) -> tuple[dict, dict]:
    """Mean-normalised E[a_j^2] of each target layer's inputs over on-policy rollouts."""
    sums, hooks, seen = {}, [], {"sequences": 0, "tokens": 0}

    def hook(name):
        def collect(module, args):
            a = args[0].detach().float().flatten(0, -2)
            sums[name] = sums.get(name, 0) + a.square().sum(0)

        return collect

    for name, module in targets.items():
        hooks.append(module.register_forward_pre_hook(hook(name)))
    device = next(model.parameters()).device
    try:
        with torch.no_grad():
            for ids in calibration:
                model(ids.to(device))
                seen["sequences"] += 1
                seen["tokens"] += ids.numel()
    finally:
        for handle in hooks:
            handle.remove()
    if not seen["sequences"]:
        raise ValueError("calibration yielded no sequences")
    # 1% damping keeps features that never fired from being quantized arbitrarily.
    return {n: s / s.mean().clamp_min(1e-30) + 0.01 for n, s in sums.items()}, seen


def _install(model: nn.Module, name: str, module: nn.Module, p: Packed, trainable: bool) -> None:
    """Put packed weights into the model as a QuantLinear or as a plain nn.Linear."""
    if trainable and isinstance(module, QuantLinear):
        new = module
        new.scheme, new.scale, new.scale2 = p.scheme, p.scale.float(), p.scale2
    elif trainable:
        new = QuantLinear(module, p.scheme, p.scale, p.scale2)
    else:
        new = module
        if isinstance(module, QuantLinear):
            new = nn.utils.skip_init(nn.Linear, 1, 1, bias=False).train(module.training)
            new.in_features, new.out_features = module.in_features, module.out_features
            new.weight, new.bias = module.weight, module.bias
        new.weight.data.copy_(unpack(p))
        new.quant_packed = p
    if new is not module:
        if not name:
            raise ValueError("Cannot replace the root module; wrap the Linear in a parent")
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, new)


def quantize_model(
    model: nn.Module,
    scheme: str | Scheme,
    *,
    skip: tuple[str, ...] = ("lm_head",),
    calibration=None,
    trainable: bool = False,
    method: str = "mse",
) -> dict:
    """Quantize in place every nn.Linear weight whose qualified name has no skip substring.

    calibration: iterable of input_ids LongTensors [1, T]; the "mse" search is then
    weighted by each layer's input second moments. trainable=False overwrites weights
    with dequantized values and keeps the packed form on module.quant_packed;
    trainable=True swaps in QuantLinear (undo with freeze). Existing QuantLinear
    layers are requantized from their latent weights. Returns a JSON-serializable report.

    Linears under one parent module share the FP32 tensor scale: serving stacks fuse
    q/k/v and gate/up into one NVFP4 matrix with a single weight_scale_2.
    """
    sch = _scheme(scheme)
    linears = {n: m for n, m in model.named_modules() if isinstance(m, (nn.Linear, QuantLinear))}
    targets = {n: m for n, m in linears.items() if not any(s in n for s in skip)}
    moments, seen = {}, None
    if calibration is not None and method == "mse" and sch.kind != "none":
        moments, seen = _moments(model, targets, calibration)
    siblings = defaultdict(dict)
    for name, module in targets.items():
        siblings[name.rpartition(".")[0]][name] = module
    layers, packed_bytes = {}, 0
    for group in siblings.values():
        shared = None
        if sch.scale == "e4m3" and sch.kind != "none" and sch.global_scale != "vector":
            stats = [_groups(m.weight.data, sch)[1] for m in group.values()]
            shared = max(_tensor_scale(stat, sch) for stat in stats)
        for name, module in group.items():
            w = module.weight.data
            if sch.kind == "none":  # report the container as it is
                bits = 8.0 * w.element_size()
                layers[name] = {"shape": list(w.shape), "bits_per_weight": bits, "rel_error": 0.0}
                packed_bytes += w.numel() * w.element_size()
                continue
            p = pack(w, sch, method=method, importance=moments.get(name), scale2=shared)
            diff, w = (unpack(p).float() - w.float()).square(), w.float()
            layers[name] = {
                "shape": list(w.shape),
                "bits_per_weight": 8 * p.nbytes / w.numel(),
                "rel_error": math.sqrt(diff.sum().item() / max(w.square().sum().item(), 1e-30)),
            }
            if name in moments:  # activation-weighted, i.e. the search objective
                h = moments[name].to(w.device)
                ratio = (diff * h).sum().item() / max((w.square() * h).sum().item(), 1e-30)
                layers[name]["rel_output_error"] = math.sqrt(ratio)
            packed_bytes += p.nbytes
            _install(model, name, module, p, trainable)
    quantized = {id(m.weight) for m in targets.values()}
    rest = [p for p in model.parameters() if id(p) not in quantized]
    weights = sum(math.prod(v["shape"]) for v in layers.values())
    total_bytes = packed_bytes + sum(p.numel() * p.element_size() for p in rest)
    used = "none" if sch.kind == "none" else "absmax" if method == "absmax" else "mse"
    return {
        "scheme": sch.name,
        "format": {**asdict(sch), "levels": list(sch.levels)},
        "method": "act_mse" if moments else used,
        "calibration": seen if moments else None,
        "trainable": trainable and sch.kind != "none",
        "layers_quantized": len(layers),
        "weights_quantized": weights,
        "packed_bytes": packed_bytes,
        "bits_per_weight": 8 * packed_bytes / max(weights, 1),
        "model_bits_per_param": 8 * total_bytes / max(weights + sum(p.numel() for p in rest), 1),
        "mean_rel_error": sum(v["rel_error"] for v in layers.values()) / max(len(layers), 1),
        "skipped": [n for n in linears if n not in targets],
        "layers": layers,
    }


def freeze(model: nn.Module) -> None:
    """Bake every QuantLinear back into a plain nn.Linear holding dequantized weights."""
    for name, module in list(model.named_modules()):
        if isinstance(module, QuantLinear):
            _install(model, name, module, module.packed(), trainable=False)


def _packed_layers(model: nn.Module) -> dict[str, Packed]:
    found = {n: getattr(m, "quant_packed", None) for n, m in model.named_modules()}
    return {n: p for n, p in found.items() if isinstance(p, Packed)}


def save_packed(model: nn.Module, path, metadata: dict | None = None) -> dict:
    """Write a safetensors checkpoint: packed quantized Linears, everything else raw.

    Per quantized layer: `<name>.weight` (packed uint8 codes), `<name>.weight_scale`
    and, for E4M3 schemes, `<name>.weight_scale_2`: ModelOpt's NVFP4 tensor names and
    per-tensor layout. Scheme, shape and dtype per layer live in the header metadata;
    the file is this repo's container, not a drop-in serving checkpoint.
    """
    from safetensors.torch import save_file

    if any(isinstance(m, QuantLinear) for m in model.modules()):
        raise ValueError("Call freeze(model) before saving a packed checkpoint")
    packed = _packed_layers(model)
    if not packed:
        raise ValueError("No packed layers: call quantize_model or load_packed first")
    tensors, layers, aliases, first = {}, {}, {}, {}
    for name, p in packed.items():
        weight = model.get_submodule(name).weight.data  # may have been cast since
        if not torch.equal(unpack(p).to(weight.device, weight.dtype), weight):
            raise ValueError(f"{name}.weight changed after it was quantized")
        tensors[f"{name}.weight"], tensors[f"{name}.weight_scale"] = p.codes, p.scale
        if p.scale2 is not None:
            tensors[f"{name}.weight_scale_2"] = p.scale2
        dtype = str(weight.dtype).removeprefix("torch.")
        layers[name] = {"scheme": asdict(p.scheme), "shape": list(p.shape), "dtype": dtype}
    for key, value in model.state_dict().items():
        storage = (value.data_ptr(), tuple(value.shape), value.dtype)
        if key in tensors:
            continue
        if value.numel() and storage in first:  # tied weights are stored once
            aliases[key] = first[storage]
            continue
        first[storage], tensors[key] = key, value
    header = {"layers": layers, "aliases": aliases, "extra": metadata or {}}
    header = {"format": FORMAT, **{k: json.dumps(v) for k, v in header.items()}}
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, path, header)
    packed_bytes = sum(p.nbytes for p in packed.values())
    return {"path": str(path), "file_bytes": os.path.getsize(path), "packed_bytes": packed_bytes}


def read_packed(path) -> tuple[dict[str, Packed], dict[str, torch.Tensor], dict]:
    """-> (packed layers by module name, all other tensors, the metadata passed to save)."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(path, "pt") as handle:
        header = handle.metadata() or {}
    if header.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} checkpoint")
    tensors, packed = load_file(path), {}
    for name, info in json.loads(header["layers"]).items():
        packed[name] = Packed(
            Scheme(**info["scheme"]),
            tuple(info["shape"]),
            getattr(torch, info["dtype"]),
            tensors.pop(f"{name}.weight"),
            tensors.pop(f"{name}.weight_scale"),
            tensors.pop(f"{name}.weight_scale_2", None),
        )
    for key, source in json.loads(header["aliases"]).items():
        tensors[key] = tensors[source]
    return packed, tensors, json.loads(header["extra"])


def load_packed(model: nn.Module, path) -> dict:
    """Load a save_packed checkpoint into a freshly built model of the same architecture."""
    packed, tensors, extra = read_packed(path)
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    missing = set(missing) - {f"{name}.weight" for name in packed}
    if missing or unexpected:
        raise ValueError(f"Checkpoint mismatch: missing {sorted(missing)}, unexpected {unexpected}")
    for name, p in packed.items():
        module = model.get_submodule(name)
        module.weight.data.copy_(unpack(p))
        module.quant_packed = p
    return extra
