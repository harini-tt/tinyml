"""Rebuild q276 using a BF16 rollout smoke and a miniature packed GPTQ export first."""
import argparse
import hashlib
import json
import os
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from config import Experiment
from data import format_prompt, read_jsonl, write_json, write_jsonl
from run import run
from sglang_engine.prepare import replica_plan, rollouts_from_records, run_replica
from tools.engaging_bench import MAN, MODEL, TARGET, configuration, oracle_check, panel, check_records


def require_gpu():
    import torch
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise RuntimeError("Run this stage in a single-GPU Slurm allocation")


def rollouts(dest):
    from sglang_engine.runtime import sglang_runtime
    require_gpu()
    rows = read_jsonl(MAN / "quantcal.jsonl")
    smoke = panel("smoke")
    study, trial = configuration("bf16", "smoke", None, "Slurm calibration GPU", dest)
    counts = run([trial], smoke, study, "sglang", str(dest / "bf16-smoke"))
    if counts != {"ok": len(smoke), "error": 0, "unsupported": 0}:
        raise ValueError(f"BF16 rollout smoke failed: {counts}")
    results = read_jsonl(dest / "bf16-smoke/records.jsonl")
    check_records(results, [r["prompt_id"] for r in smoke])
    oracle = sglang_runtime(Experiment(MODEL, "bf16_ar"), study)
    try:
        checks = oracle_check({"bf16": results}, oracle, {r["prompt_id"]: r for r in smoke})
        encode = {r["prompt_id"]: oracle.encode(format_prompt(r), False) for r in rows}
    finally:
        oracle.close()
    if len(encode) != 276 or any(len(tokens) >= 1024 for tokens in encode.values()):
        raise ValueError("q276 rollout pool has duplicates or out-of-budget inputs")
    write_json(dest / "bf16-smoke-passed.json", checks)
    study.update(max_new_tokens=1024, per_prompt_budget=False)
    run([trial], rows, study, "sglang", str(dest / "bf16-q276"))
    export_rollouts(dest, encode)


def export_rollouts(dest, encode=None):
    """Export from saved BF16 rows, including recovery after generation has finished."""
    from sglang_engine import CHECKPOINTS
    from sglang_engine.runtime import SGLangRuntime

    rows = read_jsonl(MAN / "quantcal.jsonl")
    ids = [r["prompt_id"] for r in rows]
    meta = json.loads((dest / "bf16-q276/metadata.json").read_text())
    study = meta["study"]
    target = study["models"][MODEL]
    manifest_hash = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if (meta["backend"] != "sglang" or len(ids) != 276 or meta["prompt_ids"] != ids
            or meta["manifest_sha256"] != manifest_hash or target["revision"] != CHECKPOINTS[TARGET]
            or target["target"] != TARGET or study["thinking"]
            or study["max_seq_len"] != 1024 or study["max_new_tokens"] != 1024):
        raise ValueError("The saved BF16 run does not match the locked calibration pool and target")
    if not (dest / "bf16-smoke-passed.json").is_file():
        raise ValueError("Missing BF16 oracle proof")
    if encode is None:
        runtime = SGLangRuntime(Experiment(MODEL, "bf16_ar"), study)
        try:
            encode = {r["prompt_id"]: runtime.encode(format_prompt(r), False) for r in rows}
        finally:
            runtime.close()
    records = read_jsonl(dest / "bf16-q276/records.jsonl")
    check_records(records, ids)
    if any(len(encode[r["prompt_id"]]) != r["prompt_tokens"]
           or r["generation_budget"] != 1024 - r["prompt_tokens"] for r in records):
        raise ValueError("Saved rollout lengths do not match the pinned tokenizer and context")
    data = rollouts_from_records(records, rows, lambda row: encode[row["prompt_id"]], MODEL)
    if [r["prompt_id"] for r in data] != ids:
        raise ValueError("Calibration export lost or reordered prompts")
    write_jsonl(dest / "q276-tokens.jsonl", data)


def check_packed_weights(directory):
    """Verify that SGLang can fuse QKV and gate/up without changing their scales."""
    from safetensors import safe_open
    layers = json.loads((directory / "config.json").read_text())["num_hidden_layers"]
    pattern = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.weight_global_scale$")
    scales = {}
    packed = 0
    for file in directory.glob("*.safetensors"):
        with safe_open(file, "pt", device="cpu") as weights:
            for key in weights.keys():
                packed += key.endswith(".weight_packed")
                match = pattern.search(key)
                if match:
                    value = float(weights.get_tensor(key).item())
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError(f"Invalid global scale for {key}")
                    scales[int(match[1]), match[2]] = value
    if not packed:
        raise ValueError("No packed weights in replica export")
    for idx in range(layers):
        for modules in (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")):
            values = [scales.get((idx, name)) for name in modules]
            if None in values or len(set(values)) != 1:
                raise ValueError(f"SGLang requires shared global scales for layer {idx} {modules}, got {values}")
    return dict(packed_tensors=packed, layers=layers, verified_fused_groups=2*layers)


def quant_smoke(dest, nvfp4_activations="bf16", *, precision="nvfp4"):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    require_gpu()
    with TemporaryDirectory(prefix="quant-smoke-") as tmp:
        tmp = Path(tmp)
        src = tmp / "fixture"
        torch.manual_seed(42)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=256, hidden_size=128, intermediate_size=256,
                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32)).bfloat16()
        model.save_pretrained(src)
        vocabulary = {f"t{i}": i for i in range(256)}
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="t0")),
                                            unk_token="t0", pad_token="t0")
        tokenizer.save_pretrained(src)
        tiny_data = tmp / "tokens.jsonl"
        write_jsonl(tiny_data, [{"prompt_id": f"fixture/{i}", "token_ids":
                                torch.randint(0, 256, (48,)).tolist()} for i in range(4)])
        test = replica_plan({"target": str(src)}, "tiny", precision, tmp, calibration=str(tiny_data),
                            nvfp4_activations=nvfp4_activations, algorithm="gptq", samples=4, max_seq_length=64)
        Path(test.output).mkdir()
        run_replica(test)
        packed = Path(test.output)
        proof = json.loads((packed / "sglang_engine_prepare.json").read_text())
        if proof["calibration_sequences"] != 4:
            raise RuntimeError("Small GPTQ smoke lost calibration samples")
        if precision in {"int4", "int8"}:
            from tools.engaging.middle_precision import integer_layout
            proof["serving_layout"] = integer_layout(packed, int(precision[3:]))
        else:
            proof["serving_layout"] = check_packed_weights(packed)
        if nvfp4_activations == "fp4":
            from tools.engaging.blackwell_activations import activation_layout
            proof["activation_layout"] = activation_layout(packed)
        write_json(dest / "quant-smoke-passed.json", proof)


def pack(dest):
    from sglang_engine import CHECKPOINTS
    calibration = dest / "q276-tokens.jsonl"
    expected = [r["prompt_id"] for r in read_jsonl(MAN / "quantcal.jsonl")]
    if len(expected) != 276 or [r["prompt_id"] for r in read_jsonl(calibration)] != expected:
        raise ValueError("Expected all 276 BF16 calibration sequences")
    if not (dest / "bf16-smoke-passed.json").is_file():
        raise ValueError("Missing successful BF16 rollout smoke")
    quant_smoke(dest)
    source = TARGET
    spec = {"target": source, "revision": CHECKPOINTS[source]}
    plan = replica_plan(spec, MODEL, "nvfp4", dest, calibration=str(calibration), nvfp4_activations="bf16",
                        algorithm="gptq", tag="q276-rebuilt", samples=276, max_seq_length=1024)
    packed = Path(plan.output)
    packed.mkdir(exist_ok=False)
    run_replica(plan)
    provenance = json.loads((packed / "sglang_engine_prepare.json").read_text())
    if provenance["calibration_prompt_ids"] != expected or provenance["calibration_sequences"] != 276:
        raise ValueError("Packed checkpoint provenance does not match q276")
    write_json(dest / "packed-layout.json", check_packed_weights(packed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("rollouts", "export", "quant-smoke", "pack"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    {"rollouts": rollouts, "export": export_rollouts, "quant-smoke": quant_smoke, "pack": pack}[args.stage](dest)


if __name__ == "__main__":
    main()
