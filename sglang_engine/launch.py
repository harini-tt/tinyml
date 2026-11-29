"""Server settings for the four roles, as one argv per server (batch one, one B200).

    target          BF16 P, no drafter      outer verification passes and the BF16 AR baseline
    replica         quantized Q, no drafter Q-only AR, Q -> P, replica width profile
    inner           Q + DFlash drafter      the inner engine D -> Q (hierarchical, D -> Q)
    target_drafted  P + DFlash drafter      the direct baseline D -> P

A single argv is the source of truth: `sglang serve <argv>` starts the HTTP server and
`sglang.srt.server_args.prepare_server_args(argv)` feeds the in-process engine
(sglang @ a3f0bff5, srt/server_args.py:758-800, srt/entrypoints/engine.py:296-312), so
the two transports cannot drift apart.

Every flag below was read in that commit's argument definitions (file:line beside it);
none has been exercised on hardware. Two launch commands found on model cards are
stale at this commit and are deliberately not copied: `--cuda-graph-backend-prefill
tc_piecewise` is rejected (srt/model_executor/cuda_graph_config.py:183-188) and
`--mamba-scheduler-strategy` no longer exists (it is `--mamba-radix-cache-strategy`,
srt/arg_groups/fields/exec_.py:624-631).
"""

import os
import shlex
from dataclasses import dataclass, field

ROLES = ("target", "replica", "inner", "target_drafted")

# Defaults for the optional [sglang] table of the study file.
DEFAULTS = {
    "transport": "engine",  # "engine": one host process per server; "http": existing URLs.
    "checkpoint_root": "checkpoints/sglang",
    "nvfp4_activations": "fp4",  # "fp4" = W4A4 (calibrated), "bf16" = W4A16 (data-free).
    "replica_kv_cache_dtype": "bf16",  # fp8_e4m3 is the only lossy option DFLASH accepts.
    "max_total_tokens": 32768,  # KV pool per server; prompt + 2,048 new tokens fit many times.
    "context_length": None,  # Set from the study's total max_seq_len when present.
    "mem_fraction_static": 0.5,
    "mamba_track_interval": 64,
    "live_servers_per_role": 3,  # Drafted servers kept alive, one per block size.
    "max_block_size": 16,  # Trained block size of both DFlash checkpoints (config.json).
    "trust_remote_code": False,
    "top_k": 3,
    "strict_ties": False,
    # When set, outer modes size each buffer from the request's own acceptance so far,
    # between this many tokens and the schedule's buffer_cap (cycle.adaptive_cap).
    "adaptive_buffer_min": None,
    "log_level": "warning",
    "gpu": "0",
    "extra_args": {},  # role -> list of extra CLI tokens, appended verbatim.
    "extra_env": {},
    "urls": {},  # role -> http://host:port, for transport = "http".
    "checkpoints": {},  # "<model>/<role>/<precision>" -> path or {path, quantization}.
}

CONTEXT_HEADROOM = 64  # Tokens of context every server gets beyond the study's max_seq_len.

# Model types whose layers keep recurrent/convolutional state (Qwen3.5 gated delta net).
HYBRID_MODEL_KEYS = ("qwen35", "qwen3_5", "qwen3.5")


@dataclass(frozen=True)
class ServerSpec:
    role: str
    model_path: str
    revision: str | None = None
    quantization: str | None = None  # --quantization for a quantized target.
    drafter_path: str | None = None
    drafter_revision: str | None = None
    drafter_quantization: str | None = None  # None = BF16 drafter ("unquant").
    block_size: int | None = None
    hybrid: bool = False
    kv_cache_dtype: str = "bf16"
    options: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def key(self) -> tuple:
        return (
            self.role,
            self.model_path,
            self.quantization,
            self.drafter_path,
            self.drafter_quantization,
            self.block_size,
            self.kv_cache_dtype,
        )


def settings(study: dict) -> dict:
    merged = {**DEFAULTS, **study.get("sglang", {})}
    if study.get("max_seq_len") is not None:
        merged["context_length"] = study["max_seq_len"]
    unknown = set(merged) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown [sglang] settings: {sorted(unknown)}")
    return merged


def is_hybrid(model: str, spec: dict) -> bool:
    text = f"{model} {spec.get('target', '')}".lower()
    return bool(spec.get("hybrid", any(key in text for key in HYBRID_MODEL_KEYS)))


def argv(spec: ServerSpec) -> list[str]:
    if spec.role not in ROLES:
        raise ValueError(f"Unknown server role: {spec.role}")
    drafted = spec.role in {"inner", "target_drafted"}
    if drafted != (spec.drafter_path is not None) or drafted != (spec.block_size is not None):
        raise ValueError("Drafted roles need a drafter and a block size; others take neither")
    options = {**DEFAULTS, **spec.options}
    args = ["--model-path", spec.model_path]
    if spec.revision:
        args += ["--revision", spec.revision]
    args += [
        "--dtype", "bfloat16",  # fields/model.py:166-181
        # Explicit: "auto" follows the checkpoint, and ModelOpt NVFP4 exports can carry an
        # FP8 kv_cache_scheme (modelopt_quant.py:1643-1662). The study fixes the cache.
        "--kv-cache-dtype", spec.kv_cache_dtype,  # fields/model.py:203-220
        # One request at a time. DFLASH would otherwise default this to 48
        # (speculative_hook.py:439-447); it also clamps the decode CUDA graphs to bs 1.
        "--max-running-requests", "1",  # fields/schedule.py:32-35
        # Token IDs in and out: the scheduler answers the tokenizer manager directly
        # and the detokenizer hop is skipped (scheduler_components/output_streamer.py:111-117).
        "--skip-tokenizer-init",  # fields/serving.py:58-60
        "--max-total-tokens", str(options["max_total_tokens"]),  # fields/schedule.py:46-58
        # Fraction of the memory that is free when this process starts
        # (mem_cache/kv_cache_configurator.py:3302-3318), so servers can share the GPU.
        "--mem-fraction-static", str(options["mem_fraction_static"]),
        "--log-level", options["log_level"],
    ]  # fmt: skip
    if spec.quantization:
        args += ["--quantization", spec.quantization]
    if options["context_length"] is not None:
        # A server refuses an input within a few tokens of its context length (1,017 of
        # 1,024 measured), so a request that runs to the study's limit ends in an error,
        # and on a DFLASH server takes the server down. The study's own limit is enforced
        # by the caller (config.generation_budget); the server only needs room.
        args += ["--context-length", str(options["context_length"] + CONTEXT_HEADROOM)]
    if options["trust_remote_code"]:
        args += ["--trust-remote-code"]
    if drafted:
        if spec.block_size < 1:
            raise ValueError("Block size must be positive")
        args += [
            "--speculative-algorithm", "DFLASH",  # speculative_hook.py:298-447
            "--speculative-draft-model-path", spec.drafter_path,
            # The verify/draft window. Any positive value is accepted; a value other
            # than the trained block size only logs a warning (dflash_worker_v2.py:660-676).
            "--speculative-num-draft-tokens", str(spec.block_size),
            # Without this the drafter inherits the target's --quantization
            # (arg_groups/serving_hook.py:587-602); "unquant" opts a BF16 drafter out.
            "--speculative-draft-model-quantization", spec.drafter_quantization or "unquant",
        ]  # fmt: skip
        if spec.drafter_revision:
            args += ["--speculative-draft-model-revision", spec.drafter_revision]
    if spec.hybrid:
        interval = int(options["mamba_track_interval"])
        if drafted and interval < spec.block_size:
            raise ValueError(
                "mamba_track_interval must be >= the block size (arg_groups/mamba_hook.py:135-140)"
            )
        args += [
            # Keeps a spare state slot so a rejected draft never corrupts the committed
            # recurrent/conv state; works with DFLASH and the radix cache
            # (arg_groups/mamba_hook.py:124-140, overrides.py:478-504).
            "--mamba-radix-cache-strategy", "extra_buffer",  # fields/exec_.py:624-631
            # A prefix hit can only resume from a tracked state, i.e. rounded down to
            # this grid (mem_cache/unified_cache/components/mamba.py:184-227); 256 is
            # the default, far wider than a buffer. Must be a multiple of the page size.
            "--mamba-track-interval", str(interval),  # fields/exec_.py:651-654
        ]  # fmt: skip
    return args + [str(token) for token in options["extra_args"].get(spec.role, [])]


def environment(spec: ServerSpec) -> dict[str, str]:
    options = {**DEFAULTS, **spec.options}
    env = {
        "CUDA_VISIBLE_DEVICES": str(options["gpu"]),
        # Non-streaming requests otherwise flush partial output every 50 tokens
        # (srt/environ.py:753, scheduler_components/output_streamer.py:580-617).
        "SGLANG_FORCE_STREAM_INTERVAL": "1000000",
        # Logprobs before temperature; already the greedy behaviour (layers/sampler.py:181),
        # pinned so a non-greedy request can never change what a logprob gap means.
        "SGLANG_RETURN_ORIGINAL_LOGPROB": "1",
    }
    if spec.role in {"inner", "target_drafted"}:
        # Next-step prep kernels on a separate stream (srt/environ.py:1807); off by
        # default, used by the published B200 DFlash numbers for Qwen3.5-9B.
        env["SGLANG_ENABLE_OVERLAP_PLAN_STREAM"] = "1"
    env.update({key: str(value) for key, value in options["extra_env"].items()})
    env["TINYML_HIER_SERVER_ROLE"] = spec.role
    if "SLURM_JOB_ID" in os.environ and "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    return env


def command(spec: ServerSpec, port: int = 30000) -> str:
    """The equivalent shell command, for the README and for transport = "http"."""
    env = " ".join(f"{key}={shlex.quote(value)}" for key, value in environment(spec).items())
    return f"{env} sglang serve {shlex.join(argv(spec))} --host 127.0.0.1 --port {port}"
