"""`sglang_runtime(experiment, study) -> models.Runtime` for `--backend sglang`.

The runtime owns up to four SGLang servers (launch.py) and overrides `Runtime.generate`
with the device-resident cycle (cycle.py). Servers start lazily, before any clock is
read. The DFlash block size is a server launch flag, so a drafted server exists per
block size in use (a few are kept alive; see `live_servers_per_role`).

Optional study table (all keys optional; defaults in launch.DEFAULTS):

    [sglang]
    transport = "engine"            # or "http" with [sglang.urls] target = "http://..."
    checkpoint_root = "checkpoints/sglang"
    nvfp4_activations = "fp4"       # W4A4; "bf16" serves the NVFP4A16 export
    [sglang.checkpoints]            # use a published export instead of prepare.py output
    "qwen3_8b/replica/nvfp4" = { path = "nvidia/Qwen3-8B-NVFP4", quantization = "modelopt_fp4" }

Print what would be launched, without a GPU:
    python -m sglang_engine.runtime --model qwen3_8b --mode hierarchical \
        --head int4 --replica nvfp4 --block-size 16

UNTESTED on hardware: everything that reaches a real server. The wiring (which server
serves which mode, relaunch, counters) is unit-tested with a fake launcher.
"""

import argparse
import json
import os
from typing import Callable

from steve.config import HEAD_MODES, REPLICA_MODES, Experiment, Schedule, generation_budget
from steve.models import Runtime
from steve.utils import Tokens

from . import SOURCES, cycle, launch, support
from .client import HttpTransport, SGLangClient
from .prepare import checkpoint_dir

# What has not been observed on a GPU, most consequential first. Printed by the CLI.
UNTESTED = (
    "Exact modes: BF16 one-pass verification (prefill kernels, CUDA-graph padding to "
    "token buckets) must pick the same argmax as BF16 AR decoding (decode kernels). "
    "Near-ties on the BF16 logit grid can differ between the two paths; benchmarks.evaluate's "
    "exact-match check is the test, counters['bf16_tie_ambiguous_rows'] the symptom.",
    "Quantized DFlash drafter: compressed-tensors layers inside SGLang's DFlashDraftModel "
    "(prefix-less layers, BF16 fc, fused q/k/v and gate/up shards) are read from source, "
    "never loaded; SGLang reads with compressed-tensors 0.18.0 what llm-compressor main "
    "wrote.",
    "Quantized target + DFLASH in one server (NVFP4/INT4 replica with aux hidden-state "
    "capture and a BF16 lm_head), and which GEMM backend SGLang actually resolves.",
    "Qwen3.5 (hybrid): extra_buffer + mamba_track_interval=64 with DFLASH, and the "
    "rollback cost. A prefix hit resumes from the last tracked recurrent state, so a "
    "request may re-prefill up to track interval + K tokens; watch "
    "inner_recomputed_positions / bf16_forward_positions. Also the llm-compressor "
    "Qwen3.5 export (MTP head, gated-delta-net projections) loading in SGLang.",
    "Two to four SGLang servers sharing one GPU (mem_fraction_static + max_total_tokens).",
    "Input-logprob layout (logprob_start_len) under CUDA-graph prefill; the engine host "
    "pipe (Engine(server_args=...), picklable replies) and its per-request overhead.",
    "Whether the replica is memory bound at all at batch one: profile.py reports the "
    "roofline share; an 8B NVFP4 replica may be limited by per-step overhead.",
)

# Fields of Engine.get_server_info() (srt/entrypoints/engine.py:1638-1655) worth keeping
# with every record; absent keys are skipped.
RESOLVED_KEYS = (
    "version",
    "attention_backend",
    "prefill_attention_backend",
    "decode_attention_backend",
    "speculative_draft_attention_backend",
    "linear_attn_backend",
    "page_size",
    "kv_cache_dtype",
    "quantization",
    "speculative_draft_model_quantization",
    "fp4_gemm_runner_backend",
    "mamba_radix_cache_strategy",
    "mamba_ssm_dtype",
    "disable_overlap_schedule",
    "disable_radix_cache",
    "enable_deterministic_inference",
    "max_total_num_tokens",
    "device_name",
)

MODE_ENGINES = {
    # mode: (role that produces tokens, role that verifies the buffer or None)
    "bf16_ar": ("target", None),
    "replica_ar": ("replica", None),
    "head_to_replica": ("inner", None),
    "direct": ("target_drafted", None),
    "replica_to_target": ("replica", "target"),
    "hierarchical": ("inner", "target"),
}


class SparseRow:
    """A logits row known only at a few token ids; everything else sits far below.

    Lets the generic `Verifier.score` contract (and `steve.verification.greedy`, `benchmarks.evaluate`'s
    width profile, the reference loop) work without shipping vocabulary-sized rows.
    Indexing is exact for the known ids. Iteration yields the known values plus the
    floor once, which is all `max()` and the NaN check need.
    """

    __slots__ = ("values", "size", "floor")

    def __init__(self, values: dict[int, float], size: int):
        self.values, self.size = values, size
        self.floor = min(values.values()) - 1e30

    def __len__(self):
        return self.size

    def __getitem__(self, token):
        if not 0 <= token < self.size:
            raise IndexError(token)
        return self.values.get(token, self.floor)

    def __iter__(self):
        yield from self.values.values()
        yield self.floor


class ServerVerifier:
    """`models.Verifier` over a server role. State lives in the server's radix cache."""

    def __init__(self, runtime: "SGLangRuntime", role: str):
        self.runtime, self.role = runtime, role

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return self.runtime.eos_token_ids

    def score(self, prefix: Tokens, candidates: Tokens):
        scored = self.runtime.client(self.role).score(prefix, candidates, self.runtime.top_k)
        rows = []
        for position, row in enumerate(scored.rows):
            values = dict(row.top)
            if position < len(candidates):
                values.setdefault(candidates[position], row.candidate_logprob)
            # Lowest id first among ties, so greedy()'s first maximum is the argmax.
            rows.append(SparseRow(dict(sorted(values.items())), self.runtime.vocab_size))
        return rows

    def features(self, prefix: Tokens):
        raise NotImplementedError("Hidden features never leave the SGLang server")

    def restore(self, prefix: Tokens) -> None:
        pass  # Rollback is the radix-cache prefix match of the next request.


def _default_launcher(spec: launch.ServerSpec):
    from .host import EngineHost

    return EngineHost(launch.argv(spec), launch.environment(spec))


class SGLangRuntime(Runtime):
    def __init__(
        self,
        experiment: Experiment,
        study: dict,
        *,
        launcher: Callable | None = None,
        tokenizer=None,
        eos_token_ids: frozenset[int] | None = None,
        vocab_size: int | None = None,
        check_checkpoints: bool = True,
    ):
        self.experiment, self.study = experiment, study
        self._check_checkpoints = check_checkpoints
        self.options = launch.settings(study)
        self.spec = study["models"][experiment.model]
        self.hybrid = launch.is_hybrid(experiment.model, self.spec)
        self.top_k, self.strict_ties = int(self.options["top_k"]), self.options["strict_ties"]
        self._launcher = launcher or _default_launcher
        self._tokenizer, self._eos, self._vocab = tokenizer, eos_token_ids, vocab_size
        self._servers: dict[tuple, tuple[launch.ServerSpec, object, SGLangClient]] = {}
        self._launch_failures: dict[tuple, str] = {}
        self.kernels = self._resolve_kernels()
        super().__init__(
            target=ServerVerifier(self, "target"),
            replica=ServerVerifier(self, "replica") if experiment.replica_precision else None,
            head=None,  # The drafter lives inside the inner server.
            metadata=self._metadata(),
        )

    # --- Configuration ----------------------------------------------------------------

    def _resolve_kernels(self) -> dict:
        """Raises NotImplementedError (-> availability.jsonl) for unsupported setups."""
        experiment, kernels = self.experiment, {}
        if experiment.replica_precision:
            kernels["replica"] = support.kernel(
                experiment.replica_precision, self.options["nvfp4_activations"]
            )
            cache = self.study.get("replica_cache", {}).get(experiment.replica_precision)
            if cache not in (None, "bf16"):
                raise NotImplementedError(
                    f"Replica KV cache at {cache}: {support.KV_CACHE.get(cache, 'not available')}. "
                    "Set [sglang] replica_kv_cache_dtype = \"fp8_e4m3\" for the one lossy "
                    "cache SGLang runs together with DFLASH."
                )
        if experiment.head_precision:
            if "head" not in self.spec:
                raise NotImplementedError(f"No DFlash head configured for {experiment.model}")
            kernels["head"] = support.head_kernel(experiment.head_precision)
        kernels["target"] = support.kernel("bf16")
        for role in self._roles(experiment):
            self._server_spec(role, self.options["max_block_size"])  # Checks checkpoints.
        return kernels

    @staticmethod
    def _roles(experiment: Experiment) -> tuple[str, ...]:
        producer, verifier = MODE_ENGINES[experiment.mode]
        return tuple(role for role in (producer, verifier) if role)

    def _checkpoint(self, role: str, precision: str) -> tuple[str, str | None, str | None]:
        """(path, revision, quantization flag) for the target/replica/drafter weights."""
        if precision == "bf16":
            if role == "drafter":
                return self.spec["head"], self.spec.get("head_revision"), None
            return self.spec["target"], self.spec.get("revision"), None
        override = self.options["checkpoints"].get(f"{self.experiment.model}/{role}/{precision}")
        if override is not None:
            if isinstance(override, str):
                return override, None, "compressed-tensors"
            return (
                override["path"],
                override.get("revision"),
                override.get("quantization", "compressed-tensors"),
            )
        variant = ""
        if role == "replica" and precision == "nvfp4":
            variant = "a16" if self.options["nvfp4_activations"] == "bf16" else ""
        path = checkpoint_dir(
            self.options["checkpoint_root"], self.experiment.model, role, precision, variant
        )
        if self._check_checkpoints and not path.is_dir():
            flags = f"--model {self.experiment.model} --precision {precision}"
            if variant:
                flags += " --nvfp4-activations bf16"
            raise NotImplementedError(
                f"Missing {role} checkpoint {path}. Create it with: python -m "
                f"sglang_engine.prepare {role} {flags}"
                + (" --calibration <on-policy token ids>" if role == "replica" else "")
            )
        return str(path), None, "compressed-tensors"

    def _server_spec(self, role: str, block_size: int | None) -> launch.ServerSpec:
        experiment = self.experiment
        quantized = role in {"replica", "inner"}
        if quantized and not experiment.replica_precision:
            raise ValueError(f"Role {role} needs a replica precision")
        path, revision, quantization = self._checkpoint(
            "replica" if quantized else "target",
            experiment.replica_precision if quantized else "bf16",
        )
        drafter = (None, None, None)
        drafted = role in {"inner", "target_drafted"}
        if drafted:
            if not experiment.head_precision:
                raise ValueError(f"Role {role} needs a head precision")
            drafter = self._checkpoint("drafter", experiment.head_precision)
        return launch.ServerSpec(
            role=role,
            model_path=path,
            revision=revision,
            quantization=quantization,
            drafter_path=drafter[0],
            drafter_revision=drafter[1],
            drafter_quantization=drafter[2],
            block_size=block_size if drafted else None,
            hybrid=self.hybrid,
            kv_cache_dtype=self.options["replica_kv_cache_dtype"] if quantized else "bf16",
            options=self.options,
        )

    def _metadata(self) -> dict:
        kernels = {role: k.to_dict() for role, k in self.kernels.items()}
        replica = self.kernels.get("replica")
        env = self.options["extra_env"]
        return {
            "backend": "sglang",
            "configured_plugin": {k: v for k, v in env.items() if k.startswith("TINYML_HIER_")},
            "replica_checkpoint": self._checkpoint("replica", self.experiment.replica_precision)[0]
            if self.experiment.replica_precision else None,
            "warmup_policy": "separate_prompt" if self.study.get("warmup_prompt") else "per_prompt",
            "synthetic": False,
            # Real low-bit kernels only; unsupported precisions never get this far.
            "speedup_eligible": True,
            "reason": "SGLang servers on packed low-bit checkpoints; no emulation. Not yet "
            "validated on hardware: see sglang_engine.runtime.UNTESTED.",
            "sources": {name: commit for name, (_, commit) in SOURCES.items()},
            "transport": self.options["transport"],
            "target_checkpoint": self.spec["target"],
            "requested_revision": self.spec.get("revision"),
            "kernels": kernels,
            "activation_dtype": replica.activations if replica else "BF16",
            "cache_dtype": {
                "target": "bf16",
                "replica": self.options["replica_kv_cache_dtype"] if replica else None,
            },
            "hybrid_state": self.hybrid,
            "servers": {},
        }

    # --- Servers ----------------------------------------------------------------------

    def client(self, role: str, block_size: int | None = None) -> SGLangClient:
        """The live client for a role, launching its server on first use.

        Drafted servers are kept per block size (the block size is a launch flag), up
        to `live_servers_per_role`; beyond that the least recently used one is shut
        down. A shuffled tuning plan therefore does not reload weights on every trial.
        """
        spec = self._server_spec(role, block_size)
        if spec.key in self._servers:
            self._servers[spec.key] = self._servers.pop(spec.key)  # Most recently used.
            return self._servers[spec.key][2]
        if spec.key in self._launch_failures:
            # A launch loads the weights before it can fail. benchmarks.evaluate records an error per
            # row and carries on, so never repeat a failed launch for every prompt.
            raise RuntimeError(self._launch_failures[spec.key])
        same_role = [key for key, (other, _, _) in self._servers.items() if other.role == role]
        while len(same_role) >= max(1, int(self.options["live_servers_per_role"])):
            self._close(same_role.pop(0))
        if self.options["transport"] == "http":
            url = self.options["urls"].get(role)
            if not url:
                raise RuntimeError(
                    f'transport = "http" needs [sglang.urls] {role}; start it with:\n'
                    + launch.command(spec)
                )
            transport = HttpTransport(url)
        else:
            try:
                transport = self._launcher(spec)
            except Exception as error:
                self._launch_failures[spec.key] = (
                    f"The {role} server failed to start earlier in this run "
                    f"({type(error).__name__}: {error})"
                )
                raise
        self._servers[spec.key] = (spec, transport, SGLangClient(transport, role))
        info = getattr(transport, "server_info", None) or {}
        self.metadata["servers"][role] = {
            "argv": launch.argv(spec),
            "env": launch.environment(spec),
            # What SGLang resolved the unset flags to: the deployed kernels/backends.
            "resolved": {key: info[key] for key in RESOLVED_KEYS if key in info},
        }
        return self._servers[spec.key][2]

    def engine(self, experiment: Experiment, block_size: int | None = None) -> SGLangClient:
        """The token-producing engine for a mode (used by profile.py)."""
        return self.client(MODE_ENGINES[experiment.mode][0], block_size)

    def checkpoint(self, experiment: Experiment) -> str:
        return self._server_spec(MODE_ENGINES[experiment.mode][0], None).model_path

    def _close(self, key: tuple) -> None:
        _, transport, _ = self._servers.pop(key)
        close = getattr(transport, "close", None)
        if close is not None:
            close()

    def close(self) -> None:
        for key in list(self._servers):
            self._close(key)

    # --- Tokens -----------------------------------------------------------------------

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            import transformers

            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.spec["target"], revision=self.spec.get("revision")
            )
        return self._tokenizer

    @property
    def eos_token_ids(self) -> frozenset[int]:
        if self._eos is None:
            import transformers

            # Same source as the Hugging Face reference adapter: the generation config.
            try:
                eos = transformers.GenerationConfig.from_pretrained(
                    self.spec["target"], revision=self.spec.get("revision")
                ).eos_token_id
            except OSError:
                eos = None
            if eos is None:
                eos = self.tokenizer.eos_token_id
            if eos is None:
                raise ValueError("Checkpoint has no EOS token")
            self._eos = frozenset(eos if isinstance(eos, list) else [eos])
        return self._eos

    @property
    def vocab_size(self) -> int:
        if self._vocab is None:
            self._vocab = len(self.tokenizer)
        return self._vocab

    def encode(self, prompt: str, thinking: bool) -> Tokens:
        return tuple(
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        )

    def decode(self, tokens: Tokens) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    # --- Generation -------------------------------------------------------------------

    def generate(self, experiment, prefix, schedule: Schedule, max_new_tokens):
        max_new_tokens = generation_budget(self.study, len(prefix), max_new_tokens)
        if experiment.model != self.experiment.model:
            raise ValueError("This runtime serves a single model")
        for attribute in ("head_precision", "replica_precision"):
            wanted = getattr(experiment, attribute)
            if wanted is not None and wanted != getattr(self.experiment, attribute):
                raise ValueError(f"Runtime was loaded for another {attribute}")
        if os.environ.get("SGLANG_ENGINE_REFERENCE_LOOP") == "1":
            # Slow cross-check through decoding.generate (head-less modes only).
            return super().generate(experiment, prefix, schedule, max_new_tokens)
        producer, verifier = MODE_ENGINES[experiment.mode]
        drafted = experiment.mode in HEAD_MODES
        if drafted and schedule.block_size > self.options["max_block_size"]:
            raise NotImplementedError(
                f"Block size {schedule.block_size} exceeds the drafter's trained block "
                f"size {self.options['max_block_size']}"
            )
        # Launch (or relaunch for a new block size) before the clock starts.
        inner = self.client(producer, schedule.block_size if drafted else None)
        target = self.client(verifier) if verifier else None
        overrides = self.options["extra_env"]
        mode = overrides.get("TINYML_HIER_MODE", os.environ.get("TINYML_HIER_MODE", ""))
        verifier_path = overrides.get("TINYML_HIER_TARGET", os.environ.get("TINYML_HIER_TARGET", ""))
        replica_path = self.metadata.get("replica_checkpoint") or ""
        hierarchy_worker = (producer == "inner" and str(mode).strip().lower() == "hier"
                            and bool(verifier_path)
                            and str(replica_path).strip().rstrip("/") != str(verifier_path).strip().rstrip("/"))
        return cycle.generate(
            target,
            inner,
            experiment,
            tuple(prefix),
            schedule,
            max_new_tokens,
            self.eos_token_ids,
            top_k=self.top_k,
            strict_ties=self.strict_ties,
            max_seq_len=self.study.get("max_seq_len"),
            adaptive_min=self.options["adaptive_buffer_min"],
            hierarchy_worker=hierarchy_worker,
        )

    def synchronize(self) -> None:
        pass  # A reply only exists once its tokens were computed and copied to the host.

    def peak_memory_bytes(self) -> int | None:
        """Device memory in use. SGLang preallocates its pools, so this is the footprint
        of every live server, not a per-request peak."""
        try:
            import pynvml

            pynvml.nvmlInit()
            if "SLURM_JOB_ID" in os.environ:
                # The benchmark resolves the CUDA device UUID in an isolated preflight.
                # Numeric ordinals alone can refer to different GPUs in Slurm and NVML.
                uuid = os.environ.get("TINYML_GPU_UUID") or os.environ.get("CUDA_VISIBLE_DEVICES", "")
                if not uuid.startswith(("GPU-", "MIG-")) or "," in uuid:
                    return None
                handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
            else:
                handle = pynvml.nvmlDeviceGetHandleByIndex(int(str(self.options["gpu"]).split(",")[0]))
            return int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
        except Exception:
            return None


def sglang_runtime(experiment: Experiment, study: dict) -> SGLangRuntime:
    """Entry point for `models.load_models(..., backend="sglang")`.

    Raises NotImplementedError, with the reason, for precisions without a native kernel
    (int2, int1), unsupported cache settings and missing checkpoints, so `benchmarks.evaluate`
    records them in availability.jsonl instead of timing something emulated.
    """
    return SGLangRuntime(experiment, study)


def describe(experiment: Experiment, study: dict, block_size: int) -> dict:
    """Launch plan for one configuration; touches neither GPU nor network."""
    runtime = SGLangRuntime(experiment, study, check_checkpoints=False)
    drafted = {"inner", "target_drafted"}
    servers = {}
    for port, role in enumerate(runtime._roles(experiment), start=30000):
        spec = runtime._server_spec(role, block_size if role in drafted else None)
        servers[role] = launch.command(spec, port)
    return {
        "experiment": experiment.id,
        "servers": servers,
        "kernels": {role: k.to_dict() for role, k in runtime.kernels.items()},
        "untested": list(UNTESTED),
    }


def main(argv=None):
    from steve.config import load_study

    parser = argparse.ArgumentParser(description="Print the SGLang launch plan for one experiment")
    parser.add_argument("--study", default="configs/study.toml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", required=True, choices=sorted(MODE_ENGINES))
    parser.add_argument("--head")
    parser.add_argument("--replica")
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args(argv)
    experiment = Experiment(
        args.model,
        args.mode,
        args.head if args.mode in HEAD_MODES else None,
        args.replica if args.mode in REPLICA_MODES else None,
    )
    plan = describe(experiment, load_study(args.study), args.block_size)
    print(json.dumps(plan, indent=2))
    return plan


if __name__ == "__main__":
    main()
