"""Rebuild q276 using a BF16 rollout smoke and a miniature packed GPTQ export first."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from config import Experiment
from data import format_prompt, read_jsonl, write_json, write_jsonl
from run import run
from sglang_engine.prepare import replica_plan, rollouts_from_records, run_replica
from tools.engaging_bench import MAN, MODEL, configuration, oracle_check, panel, check_records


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
    records = read_jsonl(dest / "bf16-q276/records.jsonl")
    check_records(records, list(encode))
    by_prompt = {format_prompt(r): encode[r["prompt_id"]] for r in rows}
    data = rollouts_from_records(records, rows, by_prompt.__getitem__, MODEL)
    if [r["prompt_id"] for r in data] != [r["prompt_id"] for r in rows]:
        raise ValueError("Calibration export lost or reordered prompts")
    write_jsonl(dest / "q276-tokens.jsonl", data)


def quant_smoke(dest):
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
        test = replica_plan({"target": str(src)}, "tiny", "nvfp4", tmp, calibration=str(tiny_data),
                            nvfp4_activations="bf16", algorithm="gptq", samples=4, max_seq_length=64)
        Path(test.output).mkdir()
        run_replica(test)
        packed = Path(test.output)
        from safetensors import safe_open
        weight_names = set()
        for file in packed.glob("*.safetensors"):
            with safe_open(file, "pt", device="cpu") as weights:
                weight_names.update(weights.keys())
        proof = json.loads((packed / "sglang_engine_prepare.json").read_text())
        if proof["calibration_sequences"] != 4 or not any("packed" in key for key in weight_names):
            raise RuntimeError("Small GPTQ smoke did not export packed weights")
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
    source = "Qwen/Qwen3-8B"
    spec = {"target": source, "revision": CHECKPOINTS[source]}
    plan = replica_plan(spec, MODEL, "nvfp4", dest, calibration=str(calibration), nvfp4_activations="bf16",
                        algorithm="gptq", tag="q276-rebuilt", samples=276, max_seq_length=1024)
    packed = Path(plan.output)
    packed.mkdir(exist_ok=False)
    run_replica(plan)
    provenance = json.loads((packed / "sglang_engine_prepare.json").read_text())
    if provenance["calibration_prompt_ids"] != expected or provenance["calibration_sequences"] != 276:
        raise ValueError("Packed checkpoint provenance does not match q276")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("rollouts", "quant-smoke", "pack"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    {"rollouts": rollouts, "quant-smoke": quant_smoke, "pack": pack}[args.stage](dest)


if __name__ == "__main__":
    main()
