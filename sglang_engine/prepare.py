"""Produce the quantized checkpoints SGLang loads. Run on the GPU machine.

    # BF16 greedy rollouts of the target as token IDs (one JSON object per line with
    # "token_ids", or "prompt_ids" + "completion_ids"). This is where on-policy
    # calibration data plugs in: the replica is calibrated on the sequences it will
    # actually be asked to reproduce. `rollouts` builds the file from any bf16_ar run:
    python -m sglang_engine.prepare rollouts --model qwen3_8b \
        --records runs/bf16/records.jsonl --manifest data/manifests/calibration.jsonl \
        --output runs/onpolicy/qwen3_8b.jsonl
    python -m sglang_engine.prepare replica --model qwen3_8b --precision nvfp4 \
        --calibration runs/onpolicy/qwen3_8b.jsonl
    python -m sglang_engine.prepare replica --model qwen3_8b --precision int4 \
        --calibration runs/onpolicy/qwen3_8b.jsonl
    python -m sglang_engine.prepare drafter --model qwen3_8b --precision int4

Toolchain: llm-compressor / compressed-tensors (pins in requirements-gpu.txt). The
output is the compressed-tensors layout that SGLang's `--quantization
compressed-tensors` reads, so the same script serves INT4/INT8 (pack-quantized, Marlin)
and NVFP4 (nvfp4-pack-quantized, FlashInfer FP4 GEMM).

VERIFIED against source (vllm-project/llm-compressor @ 18b10e2d, compressed-tensors @
7be5968f):
  * oneshot(model, dataset, recipe, processor/tokenizer, max_seq_length,
    num_calibration_samples) - src/llmcompressor/entrypoints/oneshot.py:409-470
  * a datasets.Dataset that already has an `input_ids` column is used as is -
    src/llmcompressor/datasets/utils.py:94-96
  * GPTQModifier / QuantizationModifier(targets, ignore, scheme) -
    src/llmcompressor/modifiers/gptq/base.py:135-141,
    src/llmcompressor/modifiers/quantization/quantization/mixin.py:139-152
  * W4A16 / W8A16 / NVFP4 / NVFP4A16 presets -
    compressed-tensors src/compressed_tensors/quantization/quant_scheme.py:466-503
  * weight-only schemes need no data; NVFP4 (static activation scale) does -
    mixin.py:353-375
  * model_free_ptq(model_stub, save_directory, scheme, ignore) quantizes safetensors
    without a model class - src/llmcompressor/entrypoints/model_free/__init__.py:26-87
  * the Qwen3.5 loading context and ignore lists mirror
    examples/quantization_w4a4_fp4/qwen3_5_9b_gptq_imatrix_example.py and
    examples/quantization_w4a16/qwen3_8_gptq_awq_example.py
UNTESTED: every code path that imports torch/llmcompressor (no CUDA where this was
written). `--dry-run` prints the plan without importing them and is unit-tested.

Alternative NVFP4 producer (NVIDIA Model-Optimizer @ 719cb39f), not wrapped here because
it wants text, not token IDs: `python examples/hf_ptq/hf_ptq.py --pyt_ckpt_path
Qwen/Qwen3-8B --qformat nvfp4 --kv_cache_qformat none --dataset calib.jsonl
--export_path out` (a local .jsonl with a "text" key is accepted,
modelopt/torch/utils/dataset_utils.py:467-531), served with `--quantization
modelopt_fp4`. For the drafter: `examples/speculative_decoding/scripts/quantize_drafter.py
--qformat w4a16_nvfp4 --exclude '*q_proj*' '*k_proj*' '*v_proj*' '*fc*'`, served with
`--speculative-draft-model-quantization modelopt_fp4` (Marlin FP4 kernel).
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .support import head_kernel, kernel

# compressed-tensors preset per (precision, nvfp4 activation mode).
REPLICA_SCHEMES = {
    ("fp8", None): "FP8_CHANNEL_W8A16",
    ("int4", None): "W4A16",
    ("int8", None): "W8A16",
    ("nvfp4", "fp4"): "NVFP4",
    ("nvfp4", "bf16"): "NVFP4A16",
}
DRAFTER_SCHEMES = {"int4": "W4A16", "int8": "W8A16", "nvfp4": "NVFP4A16"}

# Never quantized: the output head feeds the acceptance test directly and embeddings are
# a gather. The vision tower is unused. Qwen3.5's gated-delta-net input projections
# in_proj_a / in_proj_b are excluded by both toolchains' own Qwen3.5 recipes
# (llm-compressor example above; modelopt_recipes/configs/ptq/units/
# default_disabled_quantizers.yaml:26-35).
REPLICA_IGNORE = [
    "re:.*lm_head",
    "re:.*embed_tokens$",
    "re:.*visual.*",
    r"re:.*linear_attn\.in_proj_a$",
    r"re:.*linear_attn\.in_proj_b$",
]
# The linear layers of one Qwen3 decoder block, by module name (mixed replicas choose
# among them which keep BF16 input activations).
REPLICA_LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# SGLang serves these as one fused layer with one input, so its parts share a scheme, and
# its per-layer scheme lookup needs the fused name to match a target as well
# (layers/quantization/compressed_tensors/utils.py find_matched_target).
REPLICA_FUSED = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj")}
# `fc` is a plain nn.Linear in SGLang's DFlashDraftModel and cannot be packed. q/k/v are
# kept BF16 so SGLang's fused context-KV materialisation stays on its fast path.
DRAFTER_IGNORE = ["fc", "re:.*fc$"]
DRAFTER_QKV_IGNORE = ["re:.*(q|k|v)_proj$", "qkv_proj"]


@dataclass(frozen=True)
class Plan:
    role: str
    source: str
    revision: str | None
    output: str
    precision: str
    scheme: str
    algorithm: str  # gptq | rtn | model_free
    ignore: tuple[str, ...]
    calibration: str | None
    samples: int
    max_seq_length: int
    model_class: str | None
    serve_flag: str
    # Mixed NVFP4 replica: module-name suffixes whose input activations stay BF16
    # (NVFP4A16) while every other linear layer uses 4-bit activations (NVFP4).
    a16_modules: tuple[str, ...] = ()
    # GPTQ's Hessian dampening as a fraction of its mean diagonal; None = the library's
    # default (0.01).
    dampening: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def checkpoint_dir(
    root: str | Path, model: str, role: str, precision: str, variant: str = ""
) -> Path:
    """Where prepare writes and runtime reads: <root>/<model>-<role>-<precision>[-variant]."""
    suffix = f"-{variant}" if variant else ""
    return Path(root) / f"{model}-{role}-{precision}{suffix}"


def replica_plan(
    spec: dict,
    model: str,
    precision: str,
    root: str | Path,
    *,
    nvfp4_activations: str = "fp4",
    calibration: str | None = None,
    samples: int = 256,
    max_seq_length: int = 2048,
    algorithm: str | None = None,
    a16_modules: tuple[str, ...] = (),
    tag: str | None = None,
    dampening: float | None = None,
) -> Plan:
    kernel(precision, nvfp4_activations)  # Raises for precisions without a kernel.
    a16_modules = tuple(a16_modules)
    if a16_modules:
        unknown = sorted(set(a16_modules) - set(REPLICA_LINEARS))
        if unknown or len(set(a16_modules)) != len(a16_modules):
            raise ValueError(f"Mixed replica modules must be distinct names from {REPLICA_LINEARS}")
        if precision != "nvfp4" or nvfp4_activations != "fp4" or len(a16_modules) == len(REPLICA_LINEARS):
            raise ValueError(
                "A mixed replica is NVFP4 with 4-bit activations except in the named modules"
            )
        for fused, parts in REPLICA_FUSED.items():
            if len(set(parts) & set(a16_modules)) not in (0, len(parts)):
                raise ValueError(f"{parts} are served fused as {fused} and must share a scheme")
        if not tag:
            raise ValueError("A mixed replica needs an alphanumeric --tag for its directory")
    if tag is not None and not tag.replace("-", "").isalnum():
        raise ValueError("--tag must be alphanumeric (dashes allowed)")
    if precision == "bf16":
        raise ValueError("The BF16 target is served from its original checkpoint")
    mode = nvfp4_activations if precision == "nvfp4" else None
    scheme = REPLICA_SCHEMES[(precision, mode)]
    needs_data = scheme == "NVFP4"  # Static activation scales must be observed.
    algorithm = algorithm or ("gptq" if calibration else "rtn")
    if algorithm not in {"gptq", "rtn"}:
        raise ValueError("Replica algorithm must be gptq or rtn")
    if (needs_data or algorithm == "gptq") and not calibration:
        raise ValueError(
            f"{scheme} with {algorithm} needs calibration token IDs (--calibration); "
            "weight-only schemes can use --algorithm rtn without data"
        )
    if dampening is not None and (algorithm != "gptq" or not 0 < dampening < 1):
        raise ValueError("--dampening is a GPTQ setting between 0 and 1")
    variant = "a16" if scheme == "NVFP4A16" else ""
    if a16_modules:
        variant = f"mix-{tag}"
    elif tag:
        # Another build of the same replica (for example another calibration set) in
        # its own directory, so the default one is never overwritten.
        variant = f"{variant}-{tag}".lstrip("-")
    return Plan(
        "replica",
        spec["target"],
        spec.get("revision"),
        str(checkpoint_dir(root, model, "replica", precision, variant)),
        precision,
        scheme,
        algorithm,
        tuple(spec.get("quantization_ignore", REPLICA_IGNORE)),
        calibration,
        samples,
        max_seq_length,
        spec.get("model_class"),
        "--quantization compressed-tensors",
        a16_modules,
        dampening,
    )


def mixed_config_groups(a16_modules: tuple[str, ...]) -> dict:
    """Two disjoint compressed-tensors groups, by module-name regex.

    Disjoint on purpose: no reliance on how overlapping targets are prioritised by the
    quantizer or by SGLang's per-layer scheme lookup.
    """
    from compressed_tensors.quantization import preset_name_to_scheme

    a16, a4 = mixed_targets(a16_modules)
    return {
        "group_a16": preset_name_to_scheme("NVFP4A16", a16),
        "group_a4": preset_name_to_scheme("NVFP4", a4),
    }


def mixed_targets(a16_modules: tuple[str, ...]) -> tuple[list[str], list[str]]:
    """Name patterns for (BF16-activation modules, 4-bit-activation modules).

    Each also names the fused layer SGLang builds from its modules; the quantizer never
    sees those names, the server only sees those.
    """

    def pattern(names):
        names = list(names) + [fused for fused, parts in REPLICA_FUSED.items() if set(parts) <= set(names)]
        return [rf"re:.*\.({'|'.join(names)})$"]

    rest = [name for name in REPLICA_LINEARS if name not in a16_modules]
    return pattern(a16_modules), pattern(rest)


def drafter_plan(
    spec: dict, model: str, precision: str, root: str | Path, *, quantize_qkv: bool = False
) -> Plan:
    head_kernel(precision)
    if precision == "bf16":
        raise ValueError("The BF16 drafter is served from its original checkpoint")
    if "head" not in spec:
        raise ValueError(f"Model {model} has no DFlash head configured")
    ignore = DRAFTER_IGNORE + ([] if quantize_qkv else DRAFTER_QKV_IGNORE)
    return Plan(
        "drafter",
        spec["head"],
        spec.get("head_revision"),  # `revision` pins the target repo, not the head's.
        str(checkpoint_dir(root, model, "drafter", precision, "qkv" if quantize_qkv else "")),
        precision,
        DRAFTER_SCHEMES[precision],
        "model_free",
        tuple(ignore),
        None,
        0,
        0,
        None,
        "--speculative-draft-model-quantization compressed-tensors",
    )


def read_token_ids(path: str | Path, limit: int | None = None) -> list[list[int]]:
    """On-policy sequences: JSONL rows with token_ids, or prompt_ids + completion_ids."""
    rows = []
    with Path(path).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if "token_ids" in row and "prompt_ids" not in row:
                ids = row["token_ids"]
            elif "prompt_ids" in row:
                ids = list(row["prompt_ids"]) + list(
                    row.get("completion_ids", row.get("token_ids", []))
                )
            else:
                raise ValueError("Calibration rows need token_ids or prompt_ids")
            if not ids or any(not isinstance(t, int) or t < 0 for t in ids):
                raise ValueError("Calibration rows must be nonempty lists of token IDs")
            rows.append(ids)
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No calibration sequences in {path}")
    return rows


def rollouts_from_records(
    records: list[dict], prompts: list[dict], encode, model: str
) -> list[dict]:
    """On-policy calibration rows from a BF16 AR run of `run.py` (any backend).

    `records.jsonl` stores completion token IDs only; the prompt IDs are rebuilt with
    the same `encode(prompt_text)` the run used. One row per prompt (first repetition).
    """
    by_id = {prompt["prompt_id"]: prompt for prompt in prompts}
    rows, seen = [], set()
    for record in records:
        experiment = record.get("trial", {}).get("experiment", {})
        if (
            record.get("status") != "ok"
            or experiment.get("mode") != "bf16_ar"
            or experiment.get("model") != model
            or record["prompt_id"] in seen
            or not record.get("token_ids")
        ):
            continue
        seen.add(record["prompt_id"])
        rows.append(
            {
                "prompt_id": record["prompt_id"],
                "prompt_ids": list(encode(by_id[record["prompt_id"]])),
                "completion_ids": list(record["token_ids"]),
            }
        )
    if not rows:
        raise ValueError(f"No successful bf16_ar records for model {model}")
    return rows


def _write_provenance(plan: Plan, extra: dict) -> None:
    from . import SOURCES

    record = {"plan": plan.to_dict(), "toolchain_sources": SOURCES, **extra}
    Path(plan.output, "sglang_engine_prepare.json").write_text(json.dumps(record, indent=2))


def run_replica(plan: Plan) -> None:
    import datasets
    import llmcompressor
    import transformers
    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.utils import load_context

    from . import checkpoint_source

    source = checkpoint_source(plan.source, plan.revision)
    model_class = getattr(transformers, plan.model_class or "AutoModelForCausalLM")
    # load_mtp=False: Qwen3.5's MTP head is not calibrated and is copied unchanged.
    with load_context(model_class, load_mtp=False):
        model = model_class.from_pretrained(source, revision=plan.revision, dtype="auto")
    tokenizer = transformers.AutoTokenizer.from_pretrained(source, revision=plan.revision)
    modifier = GPTQModifier if plan.algorithm == "gptq" else QuantizationModifier
    options = {} if plan.dampening is None else {"dampening_frac": plan.dampening}
    if plan.scheme == "FP8_CHANNEL_W8A16":
        # The preset named FP8 also quantizes inputs. This ablation keeps them in BF16.
        recipe = modifier(
            config_groups={"middle": {
                "targets": ["Linear"],
                "weights": {"num_bits": 8, "type": "float", "strategy": "channel",
                            "symmetric": True, "dynamic": False},
            }},
            ignore=list(plan.ignore), **options,
        )
    elif plan.a16_modules:
        recipe = modifier(
            config_groups=mixed_config_groups(plan.a16_modules), ignore=list(plan.ignore), **options
        )
    else:
        recipe = modifier(targets="Linear", scheme=plan.scheme, ignore=list(plan.ignore), **options)
    arguments = {"model": model, "recipe": recipe, "tokenizer": tokenizer}
    used = 0
    if plan.calibration:
        rows = read_token_ids(plan.calibration, plan.samples)
        used = len(rows)
        arguments.update(
            dataset=datasets.Dataset.from_dict({"input_ids": rows}),
            num_calibration_samples=used,
            max_seq_length=plan.max_seq_length,
            shuffle_calibration_samples=False,
        )
    oneshot(**arguments)
    model.save_pretrained(plan.output, save_compressed=True)
    tokenizer.save_pretrained(plan.output)
    # The served EOS set must not depend on what the export kept.
    generation = getattr(model, "generation_config", None)
    if generation is not None:
        generation.save_pretrained(plan.output)
    provenance = {"calibration_sequences": used, "llmcompressor": llmcompressor.__version__}
    if source != plan.source:
        provenance["source_snapshot"] = source
    if plan.calibration:
        import hashlib
        from itertools import islice

        with open(plan.calibration) as stream:
            records = (json.loads(line) for line in stream if line.strip())
            provenance["calibration_prompt_ids"] = [
                row.get("prompt_id") if isinstance(row, dict) else None
                for row in islice(records, used)
            ]
        provenance["calibration_file_sha256"] = hashlib.sha256(Path(plan.calibration).read_bytes()).hexdigest()
    _write_provenance(plan, provenance)


def run_drafter(plan: Plan) -> None:  # UNTESTED: needs llmcompressor.
    import llmcompressor
    from llmcompressor import model_free_ptq

    source = plan.source
    if not Path(source).exists():
        from huggingface_hub import snapshot_download

        source = snapshot_download(plan.source, revision=plan.revision)
    model_free_ptq(
        model_stub=source,
        save_directory=plan.output,
        scheme=plan.scheme,
        ignore=list(plan.ignore),
    )
    config = json.loads(Path(plan.output, "config.json").read_text())
    quantization = config.get("quantization_config") or {}
    if quantization.get("quant_method") != "compressed-tensors":
        raise RuntimeError("model_free_ptq did not record a compressed-tensors config")
    _write_provenance(plan, {"llmcompressor": llmcompressor.__version__})


def main(argv=None):
    from config import load_study

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", default="study.toml")
    parser.add_argument("--root", default="checkpoints/sglang")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan only")
    commands = parser.add_subparsers(dest="command", required=True)
    replica = commands.add_parser("replica", help="Quantize the target into a replica")
    replica.add_argument("--model", required=True)
    replica.add_argument("--precision", required=True)
    replica.add_argument("--nvfp4-activations", choices=["fp4", "bf16"], default="fp4")
    replica.add_argument("--calibration", help="JSONL of on-policy token-ID sequences")
    replica.add_argument("--samples", type=int, default=256)
    replica.add_argument("--max-seq-length", type=int, help="Defaults to the study max_seq_len")
    replica.add_argument("--algorithm", choices=["gptq", "rtn"])
    replica.add_argument("--dampening", type=float, help="GPTQ Hessian dampening fraction (library default 0.01)")
    replica.add_argument(
        "--mixed-a16",
        help="Comma-separated module names (e.g. down_proj,o_proj) that keep BF16 input "
        "activations in an otherwise NVFP4 W4A4 replica; needs --tag",
    )
    replica.add_argument("--tag", help="Directory suffix: mix-<tag> for a mixed replica, -<tag> for another build of a plain one")
    drafter = commands.add_parser("drafter", help="Quantize a DFlash drafter (data-free)")
    drafter.add_argument("--model", required=True)
    drafter.add_argument("--precision", required=True)
    drafter.add_argument("--quantize-qkv", action="store_true")
    rollouts = commands.add_parser(
        "rollouts", help="Turn a BF16 AR run into on-policy calibration token IDs"
    )
    rollouts.add_argument("--model", required=True)
    rollouts.add_argument("--records", required=True, help="records.jsonl of a bf16_ar run")
    rollouts.add_argument("--manifest", required=True, help="The manifest that run used")
    rollouts.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    study = load_study(args.study)
    spec = study["models"][args.model]
    if args.command == "rollouts":  # UNTESTED end to end: needs the target tokenizer.
        import transformers

        from data import format_prompt, read_jsonl, write_jsonl

        tokenizer = transformers.AutoTokenizer.from_pretrained(
            spec["target"], revision=spec.get("revision")
        )

        def encode(prompt):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": format_prompt(prompt)}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=study["thinking"],
            )

        rows = rollouts_from_records(
            read_jsonl(args.records), read_jsonl(args.manifest), encode, args.model
        )
        write_jsonl(args.output, rows)
        print(f"Wrote {len(rows)} on-policy sequences to {args.output}")
        return rows
    if args.command == "replica":
        plan = replica_plan(
            spec,
            args.model,
            args.precision,
            args.root,
            nvfp4_activations=args.nvfp4_activations,
            calibration=args.calibration,
            samples=args.samples,
            max_seq_length=(
                args.max_seq_length
                if args.max_seq_length is not None
                else study.get("max_seq_len", 2048)
            ),
            algorithm=args.algorithm,
            a16_modules=tuple(filter(None, (args.mixed_a16 or "").split(","))),
            tag=args.tag,
            dampening=args.dampening,
        )
    else:
        plan = drafter_plan(
            spec, args.model, args.precision, args.root, quantize_qkv=args.quantize_qkv
        )
    print(json.dumps(plan.to_dict(), indent=2))
    if args.dry_run:
        return plan
    Path(plan.output).mkdir(parents=True, exist_ok=False)
    (run_replica if plan.role == "replica" else run_drafter)(plan)
    print(f"Wrote {plan.output}; serve with {plan.serve_flag}")
    return plan


if __name__ == "__main__":
    main()
