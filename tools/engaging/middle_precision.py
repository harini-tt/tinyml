"""Export q276-matched, integer weight-only middle replicas for the precision ablation."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from data import read_jsonl, write_json
from sglang_engine import CHECKPOINTS
from sglang_engine.prepare import replica_plan, run_replica
from tools.engaging_bench import MAN, MODEL, TARGET, digest
from tools.engaging_replica import quant_smoke, require_gpu

CALIBRATION_SHA = "0350ee95298cd9b3f7118f1923e9a2cf52ba0729dd8f2fbe36e3dec5c463a170"


def integer_layout(directory, bits):
    import torch
    from safetensors import safe_open

    config = json.loads((directory / "config.json").read_text())
    quant = config["quantization_config"]
    (group,) = quant["config_groups"].values()
    w = group["weights"]
    if (
        w["num_bits"],
        w["type"],
        w["symmetric"],
        w["group_size"],
        group.get("input_activations"),
    ) != (bits, "int", True, 128, None):
        raise ValueError("Expected symmetric weight-only integer groups of size 128")
    expected = {
        f"model.layers.{i}.{proj}"
        for i in range(config["num_hidden_layers"])
        for proj in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.up_proj",
            "mlp.gate_proj",
            "mlp.down_proj",
        )
    }
    checked = set()
    for path in sorted(directory.glob("*.safetensors")):
        with safe_open(path, "pt", device="cpu") as tensors:
            for key in tensors.keys():
                if not key.endswith(".weight_packed"):
                    continue
                prefix = key.removesuffix(".weight_packed")
                rows, cols = tensors.get_tensor(prefix + ".weight_shape").tolist()
                packed = tensors.get_slice(key)
                scale = tensors.get_tensor(prefix + ".weight_scale")
                if (
                    prefix in checked
                    or packed.get_dtype() != "I32"
                    or packed.get_shape() != [rows, (cols * bits + 31) // 32]
                    or list(scale.shape) != [rows, (cols + 127) // 128]
                    or not torch.isfinite(scale).all()
                    or not (scale > 0).all()
                ):
                    raise ValueError(
                        f"Invalid packed weights or group scales for {prefix}"
                    )
                checked.add(prefix)
    if checked != expected:
        raise ValueError(
            f"Unexpected packed projections: missing={expected - checked} extra={checked - expected}"
        )
    return dict(
        bits=bits,
        projections=len(checked),
        layers=config["num_hidden_layers"],
        format=quant["format"],
    )


def pack(state, destination, precision):
    require_gpu()
    base = state / "q276-rebuild"
    corpus = base / "q276-tokens.jsonl"
    ids = [r["prompt_id"] for r in read_jsonl(MAN / "quantcal.jsonl")]
    if (
        len(set(ids)) != 276
        or digest(corpus) != CALIBRATION_SHA
        or ids != [r["prompt_id"] for r in read_jsonl(corpus)]
    ):
        raise ValueError(
            "Calibration IDs or tokens differ from the original q276 checkpoint"
        )
    bits = int(precision[3:])
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent, prefix=precision + "-") as staging:
        staging = Path(staging)
        quant_smoke(staging, precision=precision)
        plan = replica_plan(
            dict(target=TARGET, revision=CHECKPOINTS[TARGET]),
            MODEL,
            precision,
            staging,
            calibration=str(corpus),
            nvfp4_activations="bf16",
            algorithm="gptq",
            samples=len(ids),
            max_seq_length=1024,
        )
        packed = Path(plan.output)
        packed.mkdir()
        run_replica(plan)
        proof = json.loads((packed / "sglang_engine_prepare.json").read_text())
        if (
            proof["calibration_prompt_ids"] != ids
            or proof["calibration_file_sha256"] != CALIBRATION_SHA
        ):
            raise ValueError("Integer export did not use the matched trajectories")
        evidence = dict(
            job=os.environ["SLURM_JOB_ID"],
            layout=integer_layout(packed, bits),
            fixture=json.loads((staging / "quant-smoke-passed.json").read_text()),
            weights={p.name: digest(p) for p in sorted(packed.glob("*.safetensors"))},
        )
        write_json(packed / "middle-precision-layout.json", evidence)
        packed.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=["int4", "int8"])
    parser.add_argument("state", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack(args.state.resolve(), args.destination.resolve(), args.precision)
