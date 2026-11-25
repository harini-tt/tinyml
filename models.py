"""Model interfaces, synthetic smoke models, and the BF16 reference loader."""

from dataclasses import dataclass, field
from typing import Any, Protocol

Tokens = tuple[int, ...]


Logits = list[list[float]]


class Verifier(Protocol):
    eos_token_ids: frozenset[int]

    def score(self, prefix: Tokens, candidates: Tokens) -> Logits:
        """Return len(candidates)+1 causal rows, including the full-match bonus row.

        Row i predicts the next token at prefix + candidates[:i]. A production
        backend must obtain these in one causal verification pass.
        """
        ...

    def features(self, prefix: Tokens) -> Any:
        """Return fresh model-specific features for the learned draft adapter."""
        ...

    def restore(self, prefix: Tokens) -> None:
        """Restore ALL state to this prefix, including KV, recurrent and convolutional state.

        This can roll back to a divergent branch and include a correction/bonus
        token not previously consumed. A KV-only crop is insufficient for Qwen3.5.
        """
        ...


class DraftHead(Protocol):
    def propose(self, prefix: Tokens, verifier: Verifier, max_tokens: int) -> Tokens:
        """Use the supplied verifier's features, never stale features from another branch."""
        ...

    def restore(self, prefix: Tokens) -> None: ...


@dataclass
class Runtime:
    target: Verifier | None
    replica: Verifier | None = None
    head: DraftHead | None = None
    metadata: dict = field(default_factory=dict)

    def encode(self, prompt: str, thinking: bool) -> Tokens:
        raise NotImplementedError

    def decode(self, tokens: Tokens) -> str:
        raise NotImplementedError

    def generate(self, experiment, prefix, schedule, max_new_tokens):
        """Override with a validated device-resident loop for performance experiments."""
        from decoding import generate

        return generate(self, experiment, prefix, schedule, max_new_tokens)

    def synchronize(self) -> None:
        """GPU adapters must synchronize the device at timing boundaries."""

    def reset_peak_memory(self) -> None:
        pass

    def peak_memory_bytes(self) -> int | None:
        return None

    def close(self) -> None:
        """Release this configuration before loading the next one."""


class ToyVerifier:
    eos_token_ids = frozenset({0})

    def __init__(self, perturbation: int = 0):
        self.perturbation = perturbation
        self.restored_prefix = ()

    def next_logits(self, prefix: Tokens) -> list[float]:
        # EOS depends on length; all other choices depend on the actual history.
        preferred = 0 if len(prefix) >= 25 else 1 + (sum(prefix) + len(prefix)) % 6
        alternate = 1 + preferred % 6
        logits = [-5.0] * 7
        logits[preferred] = 1.0
        if preferred:
            logits[alternate] = 0.8
            if self.perturbation and len(prefix) % self.perturbation == 0:
                logits[alternate] = 1.1
        return logits

    def score(self, prefix, candidates):
        return [self.next_logits(prefix + candidates[:i]) for i in range(len(candidates) + 1)]

    def features(self, prefix):
        return self.next_logits(prefix)

    def restore(self, prefix):
        self.restored_prefix = prefix


class ToyHead:
    def __init__(self, error_period=4):
        self.error_period = error_period
        self.restored_prefix = ()

    def propose(self, prefix, verifier, max_tokens):
        from decoding import greedy

        proposed = ()
        for i in range(max_tokens):
            token = greedy(verifier.features(prefix + proposed))
            if token and (len(prefix) + i) % self.error_period == 0:
                token = 1 + token % 6
            proposed += (token,)
            if token in verifier.eos_token_ids:
                break
        return proposed

    def restore(self, prefix):
        self.restored_prefix = prefix


class ToyRuntime(Runtime):
    def encode(self, prompt, thinking):
        return (1, 1 + sum(prompt.encode()) % 6)

    def decode(self, tokens):
        return " ".join(map(str, tokens))


def toy_runtime(experiment, study):
    periods = {"bf16": 11, "int8": 9, "nvfp4": 7, "int4": 5, "int2": 4, "int1": 2}
    return ToyRuntime(
        target=ToyVerifier(),
        replica=ToyVerifier(periods[experiment.replica_precision])
        if experiment.replica_precision
        else None,
        head=ToyHead(periods[experiment.head_precision]) if experiment.head_precision else None,
        metadata={
            "backend": "toy",
            "synthetic": True,
            "speedup_eligible": False,
            "reason": "Synthetic logits; precision names only choose deterministic perturbations.",
            "activation_dtype": "python_float",
            "cache_dtype": "none",
            "kernels": "none",
        },
    )


class HuggingFaceVerifier:
    def __init__(self, model, tokenizer, torch):
        self.model, self.tokenizer, self.torch = model, tokenizer, torch
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        if eos is None:
            raise ValueError("Checkpoint has no EOS token")
        self.eos_token_ids = frozenset(eos if isinstance(eos, list) else [eos])

    def score(self, prefix, candidates):
        torch = self.torch
        ids = torch.tensor([prefix + candidates], device=self.model.device, dtype=torch.long)
        with torch.inference_mode():
            output = self.model(input_ids=ids, use_cache=False)
        return output.logits[0, len(prefix) - 1 :].float().cpu().tolist()

    def features(self, prefix):
        raise NotImplementedError("DFlash feature extraction belongs in the model-specific adapter")

    def restore(self, prefix):
        pass  # No persistent state: score() recomputes from the actual prefix.


class HuggingFaceRuntime(Runtime):
    def encode(self, prompt, thinking):
        return tuple(
            self.target.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        )

    def decode(self, tokens):
        return self.target.tokenizer.decode(tokens, skip_special_tokens=True)

    def synchronize(self):
        self.target.torch.cuda.synchronize(self.target.model.device)

    def reset_peak_memory(self):
        self.target.torch.cuda.reset_peak_memory_stats(self.target.model.device)

    def peak_memory_bytes(self):
        return self.target.torch.cuda.max_memory_allocated(self.target.model.device)

    def close(self):
        import gc

        torch = self.target.torch
        self.target = None
        gc.collect()
        torch.cuda.empty_cache()


def huggingface_runtime(experiment, study):
    if experiment.mode != "bf16_ar":
        raise NotImplementedError(
            "The Hugging Face reference adapter only supports bf16_ar. "
            "Implement a DFlash/quantization adapter using models.py."
        )
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("The BF16 reference adapter requires a CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected CUDA GPU does not support BF16")
    spec = study["models"][experiment.model]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        spec["target"], revision=spec["revision"]
    )
    model_class = transformers.AutoModelForCausalLM
    if experiment.model == "qwen35_9b":
        model_class = transformers.Qwen3_5ForCausalLM
    model = model_class.from_pretrained(
        spec["target"],
        revision=spec["revision"],
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    ).eval()
    return HuggingFaceRuntime(
        target=HuggingFaceVerifier(model, tokenizer, torch),
        metadata={
            "backend": "huggingface_reference",
            "synthetic": False,
            "speedup_eligible": False,
            "reason": "Uncached full-prefix recomputation; correctness reference only.",
            "target_checkpoint": spec["target"],
            "requested_revision": spec["revision"],
            "resolved_revision": getattr(model.config, "_commit_hash", None),
            "activation_dtype": "bfloat16",
            "cache_dtype": "none",
            "kernels": "transformers",
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
        },
    )


def load_models(experiment, study, backend):
    """Add the real DFlash/low-bit implementations here as they become available."""
    if backend == "toy":
        return toy_runtime(experiment, study)
    if backend == "huggingface":
        return huggingface_runtime(experiment, study)
    if backend == "torch":
        from torch_backend import torch_runtime

        return torch_runtime(experiment, study)
    if backend == "sglang":
        from sglang_engine.runtime import sglang_runtime

        return sglang_runtime(experiment, study)
    raise ValueError(f"Unknown backend: {backend}")
