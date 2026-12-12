"""Cached BF16 target and fake-quantized replica on a transformers causal LM.

Hardware-independent correctness reference. Quantization is emulated in the target's
dtype: quantized configurations report emulated kernels and are never speedup-eligible.
"""

import copy
import gc
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers.cache_utils import DynamicCache, DynamicLayer

from steve.config import HEAD_MODES
from steve.utils import Logits, Tokens
from steve.models import Runtime


def quantize_kv(x: torch.Tensor, scheme: str) -> torch.Tensor:
    """Fake-quantize [batch, heads, tokens, head_dim] with one FP32 tensor scale per token.

    A scale shared by a whole pass would make cached values depend on how tokens were
    chunked into passes; per token it is quant's power-of-two rule and append-only.
    """
    from steve import quant

    spec = quant.SCHEMES[scheme]
    if spec.scale != "e4m3":
        return quant.quantize_tensor(x, spec)
    peak = x.detach().float().abs().amax((1, 3), keepdim=True) / (spec.top * quant.E4M3_MAX)
    mantissa, exponent = torch.frexp(peak)
    scale = torch.ldexp(torch.ones_like(peak), exponent - (mantissa == 0.5).int())
    return quant.quantize_tensor(x, spec, scale2=scale)


class QuantizedKVLayer(DynamicLayer):
    """Fake-quantize keys and values on write.

    Tokens of the same pass also read their own quantized entries, so the result is a
    function of the token sequence alone and never of how it was chunked into passes.
    """

    def __init__(self, scheme: str):
        super().__init__()
        self.scheme = scheme

    def update(self, key_states, value_states, *args, **kwargs):
        keys, values = quantize_kv(key_states, self.scheme), quantize_kv(value_states, self.scheme)
        return super().update(keys, values, *args, **kwargs)


def _shared(a: Tokens, b: Tokens) -> int:
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    return next(i for i in range(n) if a[i] != b[i])


class CachedVerifier:
    """Verifier with a persistent KV cache, one-pass scoring and exact rollback.

    `tokens` are the cached positions and `hidden` their final hidden states, so any
    causal row at or after a cached position costs one lm_head call and no model pass.
    """

    def __init__(self, model, eos_token_ids, cache_precision: str = "bf16"):
        self.model = model.eval()
        self.eos_token_ids = frozenset(eos_token_ids)
        self.cache_precision = cache_precision
        self.device = next(model.parameters()).device
        self.body, self.head = model.base_model, model.get_output_embeddings()
        names = inspect.signature(self.body.forward).parameters
        self.cache_argument = "cache" if "cache" in names else "past_key_values"
        self.state_restoration = "kv_crop"
        self._reset()
        self._probe()

    def _new_cache(self):
        cache = DynamicCache(config=self.model.config)
        if self.cache_precision != "bf16":
            if not cache.layers or any(type(layer) is not DynamicLayer for layer in cache.layers):
                raise NotImplementedError("Quantized KV emulation needs plain attention layers")
            cache.layers = [QuantizedKVLayer(self.cache_precision) for _ in cache.layers]
        if self.state_restoration == "kv_crop":
            cache.activate_past_recording()
        return cache

    def _reset(self):
        self.cache, self.tokens, self.hidden = self._new_cache(), (), None

    @torch.inference_mode()
    def _probe(self):
        """Check the body/lm_head split and whether a crop restores all cached state."""
        seen = {}
        hooks = [
            self.body.register_forward_hook(lambda m, a, out: seen.update(body=out[0])),
            self.head.register_forward_hook(lambda m, a, out: seen.update(input=a[0], out=out)),
        ]
        logits = self.model(input_ids=torch.tensor([[0, 1]], device=self.device)).logits
        for hook in hooks:
            hook.remove()
        if not (torch.equal(seen["input"], seen["body"]) and torch.equal(seen["out"], logits)):
            raise NotImplementedError("Logits are not lm_head(last_hidden_state) for this model")
        self.rows((0,), (1,))
        if not self.cache.is_croppable:
            # Recurrent/convolutional state (e.g. Qwen3.5) cannot be cropped: recompute instead.
            self.state_restoration = "recompute_on_rollback"
        self._reset()

    def restore(self, prefix: Tokens) -> None:
        """Drop every cached position that is not on this prefix; new tokens are fed by score."""
        keep = _shared(self.tokens, prefix)
        if keep == len(self.tokens):
            return
        if self.state_restoration == "kv_crop":
            self.cache.crop(keep - len(self.tokens))
            self.tokens, self.hidden = self.tokens[:keep], self.hidden[:keep]
        else:
            self._reset()

    @torch.inference_mode()
    def rows(self, prefix: Tokens, candidates: Tokens = ()) -> torch.Tensor:
        """Float32 [len(candidates)+1, vocab] causal rows from one pass over uncached tokens."""
        if not prefix:
            raise ValueError("A nonempty prefix is required")
        sequence = prefix + candidates
        self.restore(sequence)
        fresh = sequence[len(self.tokens) :]
        if fresh:
            ids = torch.tensor([fresh], device=self.device, dtype=torch.long)
            output = self.body(input_ids=ids, use_cache=True, **{self.cache_argument: self.cache})
            hidden = output.last_hidden_state[0]
            self.hidden = hidden if self.hidden is None else torch.cat([self.hidden, hidden])
            self.tokens = sequence
        return self.head(self.hidden[len(prefix) - 1 :]).float()

    @torch.inference_mode()
    def reference(self, prefix: Tokens, candidates: Tokens = ()) -> torch.Tensor:
        """Uncached full recompute through the unsplit model; the oracle for rows()."""
        ids = torch.tensor([prefix + candidates], device=self.device, dtype=torch.long)
        kwargs = {"use_cache": False}
        if self.cache_precision != "bf16":  # The quantized cache is part of the replica.
            kwargs = {"use_cache": True, self.cache_argument: self._new_cache()}
        return self.model(input_ids=ids, **kwargs).logits[0, len(prefix) - 1 :].float()

    def score(self, prefix: Tokens, candidates: Tokens) -> Logits:
        return self.rows(prefix, candidates).cpu().tolist()

    def features(self, prefix: Tokens):
        raise NotImplementedError("DFlash feature extraction belongs in the model-specific adapter")


@dataclass
class TorchRuntime(Runtime):
    tokenizer: Any = None

    @property
    def device(self):
        return (self.target or self.replica).device

    def encode(self, prompt, thinking):
        return tuple(
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        )

    def decode(self, tokens):
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def reset_peak_memory(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_bytes(self):
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device)
        return None

    def close(self):
        # The BF16 target stays loaded for the next configuration of the same model.
        self.target = self.replica = None
        release()


def release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def weight_bytes(model) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def eos_ids(model, tokenizer=None) -> frozenset[int]:
    eos = model.generation_config.eos_token_id
    if eos is None and tokenizer is not None:
        eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Checkpoint has no EOS token")
    return frozenset(eos if isinstance(eos, list) else [eos])


def make_replica(model, precision: str, calibration=None, trainable: bool = False):
    """Copy the target and fake-quantize the copy's linear weights; returns (replica, report).

    Peak memory is the target plus one copy. Embeddings and the skipped lm_head are never
    quantized, so an inference replica shares those tensors with the target. A trainable
    replica is a full float32 copy whose quant.QuantLinear layers hold latent weights.
    """
    from steve import quant

    untouched = (model.get_input_embeddings().weight, model.get_output_embeddings().weight)
    replica = copy.deepcopy(model, {} if trainable else {id(p): p for p in untouched})
    if trainable:
        replica.float()
    report = quant.quantize_model(replica, precision, calibration=calibration, trainable=trainable)
    return replica, report


def packed_weight_bytes(replica, report: dict) -> int:
    """True replica size: quant's packed linears plus every parameter left unquantized."""
    container = next(replica.parameters()).element_size()
    unquantized = weight_bytes(replica) - report["weights_quantized"] * container
    return report["packed_bytes"] + unquantized


def save_replica(replica, path: str | Path, record: dict) -> dict:
    """Write quant's packed safetensors checkpoint with a JSON record in its header."""
    from steve import quant

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return quant.save_packed(replica, path, record)


def load_replica(model, path: str | Path):
    """Rebuild a replica of this target from a packed checkpoint; returns (replica, record)."""
    from steve import quant

    packed, rest, record = quant.read_packed(path)
    state = model.state_dict()
    for key, value in rest.items():  # Everything left unquantized must be this target's.
        if key not in state or not torch.equal(value.to(state[key].device), state[key]):
            raise ValueError(f"{path} was built from another target")
    weights = {f"{name}.weight" for name in packed}
    shared = {id(p): p for name, p in model.named_parameters() if name not in weights}
    replica = copy.deepcopy(model, shared)
    for name, layer in packed.items():
        module = replica.get_submodule(name)
        module.weight.data.copy_(quant.unpack(layer))
        module.quant_packed = layer
    return replica, record


def build_runtime(model, tokenizer, experiment, study, calibration=None) -> TorchRuntime:
    """Assemble verifiers around an already loaded BF16 target (tests pass a tiny model)."""
    if experiment.mode in HEAD_MODES:
        raise NotImplementedError(
            "The torch reference backend has no learned DFlash head yet; "
            "it supports bf16_ar, replica_ar and replica_to_target."
        )
    eos = eos_ids(model, tokenizer)
    target = CachedVerifier(model, eos)
    parameter = next(model.parameters())
    spec = study.get("models", {}).get(experiment.model, {})
    metadata = {
        "backend": "torch_reference",
        "synthetic": False,
        "speedup_eligible": False,
        "reason": "Python reference loop over transformers; correctness reference only.",
        "target_checkpoint": spec.get("target"),
        "requested_revision": spec.get("revision"),
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "device": str(parameter.device),
        "activation_dtype": str(parameter.dtype).removeprefix("torch."),
        "cache_dtype": str(parameter.dtype).removeprefix("torch."),
        "kernels": "transformers",
        "state_restoration": target.state_restoration,
        "target_weight_bytes": weight_bytes(model),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    replica = None
    if experiment.replica_precision:
        precision = experiment.replica_precision
        cache_precision = study.get("replica_cache", {}).get(precision, "bf16")
        directory = study.get("torch", {}).get("replica_dir", "checkpoints/replicas")
        checkpoint = Path(directory) / f"{experiment.model}-{precision}.safetensors"
        if checkpoint.exists():  # Calibrated or distilled by `benchmarks.evaluate onpolicy --save`.
            quantized, record = load_replica(model, checkpoint)
            source = {"source": str(checkpoint), "variant": record["variant"]}
            report = record["quantization"]
        else:
            quantized, report = make_replica(model, precision, calibration)
            source = {"source": "in_process", "variant": "calibrated" if calibration else "ptq"}
        replica = CachedVerifier(quantized, eos, cache_precision)
        metadata.update(
            kernels="emulated",
            reason="Fake-quantized replica computed with BF16 kernels; emulated, never a speedup.",
            replica={
                "precision": precision,
                "cache_precision": cache_precision,
                **source,
                "weight_bytes": packed_weight_bytes(quantized, report),
                "quantization": {k: v for k, v in report.items() if k != "layers"},
            },
        )
    return TorchRuntime(target, replica, None, metadata, tokenizer)


_LOADED: dict = {}  # One entry: every configuration of a model shares its BF16 target.


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_target(model_key: str, study: dict, device: str | None = None):
    """Load any transformers causal LM named by [models.<key>]; returns (model, tokenizer)."""
    spec, settings = study["models"][model_key], study.get("torch", {})
    where = resolve_device(device or settings.get("device", "auto"))
    dtype = getattr(torch, settings.get("dtype", study["cache_dtype"]))
    if where.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected CUDA GPU does not support BF16")
    model_class = getattr(transformers, spec.get("model_class", "AutoModelForCausalLM"))
    key = (spec["target"], spec["revision"], model_class, str(where), dtype)
    if key not in _LOADED:
        _LOADED.clear()
        release()
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            spec["target"], revision=spec["revision"]
        )
        model = model_class.from_pretrained(spec["target"], revision=spec["revision"], dtype=dtype)
        _LOADED[key] = (model.to(where).eval().requires_grad_(False), tokenizer)
    return _LOADED[key]


def torch_runtime(experiment, study) -> TorchRuntime:
    if experiment.mode in HEAD_MODES:  # Refuse before loading any weights.
        return build_runtime(None, None, experiment, study)
    model, tokenizer = load_target(experiment.model, study)
    runtime = build_runtime(model, tokenizer, experiment, study)
    if runtime.device.type == "cuda":
        runtime.metadata["gpu"] = torch.cuda.get_device_name(runtime.device)
    return runtime
