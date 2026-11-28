"""Derive a W8A16 output-head variant of the Qwen3 q276 replica without changing its decoder layers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from data import write_json
from tools.engaging.head_kernel import pack_rows
from tools.engaging_bench import digest


def tensor_hash(tensor):
    return hashlib.sha256(memoryview(tensor.reshape(-1).view(torch.uint8).numpy())).hexdigest()


def convert(parent, out):
    parent, out = parent.resolve(), out.resolve()
    source = parent / "model.safetensors"
    if sorted(parent.glob("*.safetensors")) != [source]:
        raise ValueError("Expected the single-shard q276 export")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "checkpoint"
        staging.mkdir()
        for path in parent.iterdir():
            if path.is_file() and path.name not in (source.name, "config.json"):
                shutil.copyfile(path, staging / path.name)
        with safe_open(source, framework="pt", device="cpu") as f:
            tensors = {name: f.get_tensor(name) for name in f.keys()}
            w = tensors.pop("lm_head.weight")
            if w.ndim != 2 or w.dtype != torch.bfloat16:
                raise ValueError("Expected one BF16 output matrix")
            unchanged = {k: tensor_hash(v) for k, v in tensors.items()}
            packed, scales = pack_rows(w)
            tensors.update(
                {
                    "lm_head.weight_packed": packed,
                    "lm_head.weight_scale": scales[:, None],
                    "lm_head.weight_shape": torch.tensor(w.shape, dtype=torch.int64),
                }
            )
            if not torch.isfinite(scales).all():
                raise ValueError("Non-finite channel scale")
            # Validate all columns of evenly spaced rows against independent BF16 dequantization.
            ids = torch.linspace(0, len(w) - 1, min(256, len(w))).round().long()
            signed = (
                torch.stack([(packed[ids] >> k) & 255 for k in (0, 8, 16, 24)], dim=-1).reshape(
                    len(ids), -1
                )
                - 128
            )
            expected = (
                (w[ids].float() / scales[ids, None].float().clamp_min(1e-30)).round().clamp(-127, 127)
            )
            if not torch.equal(signed, expected):
                raise ValueError("Packed head disagrees with independent roundtrip")
            save_file(tensors, staging / source.name, metadata=f.metadata())
        config_path = staging / "config.json"
        cfg = json.loads((parent / config_path.name).read_text())
        q = cfg["quantization_config"]
        if "lm_head" not in q["ignore"] or q["format"] != "nvfp4-pack-quantized":
            raise ValueError("Expected q276 with a dense head")
        q["ignore"].remove("lm_head")
        q["config_groups"]["output_head_int8"] = dict(
            targets=["lm_head"],
            format="pack-quantized",
            input_activations=None,
            output_activations=None,
            weights=dict(type="int", num_bits=8, strategy="channel", symmetric=True, dynamic=False),
        )
        write_json(config_path, cfg)
        with safe_open(staging / source.name, framework="pt", device="cpu") as f:
            if set(f.keys()) != set(tensors):
                raise ValueError("Variant tensor name mismatch")
            for key in unchanged:
                if tensor_hash(f.get_tensor(key)) != unchanged[key]:
                    raise ValueError(f"Untouched tensor changed: {key}")
            for key in ("lm_head.weight_scale", "lm_head.weight_packed", "lm_head.weight_shape"):
                if not torch.equal(f.get_tensor(key), tensors[key]):
                    raise ValueError(f"Written output head changed: {key}")
        write_json(
            staging / "head_variant.json",
            dict(
                method="INT8 symmetric row scales, BF16 activation, RTN",
                weight_shape=list(w.shape),
                parent_sha256=digest(source),
                variant_sha256=digest(staging / source.name),
                unchanged_tensors=len(unchanged),
                unchanged_tensor_sha256=unchanged,
                rows_checked=len(ids),
                script_sha256=digest(Path(__file__)),
                packer_sha256=digest(Path(__file__).with_name("head_kernel.py")),
            ),
        )
        staging.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    convert(args.parent, args.out)


if __name__ == "__main__":
    main()
