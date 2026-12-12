"""Pack and independently inspect the five-layer DFlash drafter's MLP and output weights."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from steve.utils import write_json
from sglang_engine import CHECKPOINTS
from sglang_engine.prepare import drafter_plan
from tools.engaging_bench import digest
from tools.engaging.head_variant import tensor_hash

HEAD = "z-lab/Qwen3-8B-DFlash-b16"
TARGETS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "self_attn.o_proj")


def inspect_weights(source, packed, bits, layers):
    src = source / "model.safetensors"
    files = sorted(packed.glob("*.safetensors"))
    if not files:
        raise ValueError("No output shards")
    keys = {}
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in keys:
                    raise ValueError("Repeated output tensor")
                keys[k] = path

    def get(name):
        with safe_open(keys[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    cfg = json.loads((packed / "config.json").read_text())["quantization_config"]
    groups = list(cfg["config_groups"].values())
    if (
        len(groups) != 1
        or groups[0]["weights"]["num_bits"] != bits
        or groups[0].get("input_activations") is not None
    ):
        raise ValueError("Unexpected weight or activation scheme")
    weights = groups[0]["weights"]
    group = weights.get("group_size") or 0
    modules = {
        f"layers.{layer}.{module}" for layer in range(layers) for module in TARGETS
    }
    unchanged = {}
    checked = {}
    consumed = set()
    with safe_open(src, framework="pt", device="cpu") as f:
        for k in f.keys():
            w = f.get_tensor(k)
            name = k.removesuffix(".weight")
            if name not in modules:
                actual = get(k)
                if actual.dtype != w.dtype or not torch.equal(actual, w):
                    raise ValueError("Unexpectedly changed " + k)
                unchanged[k] = tensor_hash(w)
                consumed.add(k)
                continue
            packed_key = name + ".weight_packed"
            raw = get(packed_key)
            sk = name + ".weight_scale"
            scale = get(sk)
            hk = name + ".weight_shape"
            if tuple(get(hk).tolist()) != tuple(w.shape) or raw.dtype != torch.int32:
                raise ValueError("Wrong packed shape or dtype for " + name)
            ids = torch.linspace(0, len(w) - 1, 13).round().long().unique()
            sub = raw[ids].to(torch.int64)
            n = 32 // bits
            values = (
                (sub[:, :, None] >> (torch.arange(n) * bits)) & (2**bits - 1)
            ).reshape(len(ids), -1)
            values = values[:, : w.shape[1]].float() - (2 ** (bits - 1))
            scales = scale[ids].float().reshape(len(ids), -1)
            repeat = group if group > 0 else w.shape[1]
            decoded = values * scales.repeat_interleave(repeat, -1)[:, : w.shape[1]]
            reference = w[ids].float()
            rms = float((decoded - reference).norm() / reference.norm())
            if not rms < (0.025 if bits == 8 else 0.19):
                raise ValueError(
                    f"Independent row reconstruction failed for {name}: {rms}"
                )
            checked[name] = dict(
                rows=ids.tolist(), shape=list(w.shape), relative_rms=rms
            )
            consumed.update((packed_key, sk, hk))
    if set(checked) != modules or set(keys) != consumed:
        raise ValueError(
            f"Coverage mismatch: {set(keys) - consumed}, {modules - set(checked)}"
        )
    return dict(
        source_sha256=digest(src),
        shards={f.name: digest(f) for f in files},
        unchanged=unchanged,
        packed=checked,
        packed_bytes=sum(f.stat().st_size for f in files),
        source_bytes=src.stat().st_size,
        scheme=weights,
        script_sha256=digest(Path(__file__)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    args = p.parse_args()
    from llmcompressor import model_free_ptq

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    out, source = args.out.resolve(), args.source.resolve()
    if source.name != CHECKPOINTS[HEAD]:
        raise ValueError("Wrong source snapshot")
    out.mkdir(parents=True)
    torch.manual_seed(829)

    def export(src, loc, precision, layers):
        plan = drafter_plan(
            dict(head=HEAD, head_revision=CHECKPOINTS[HEAD]),
            "qwen3_8b",
            precision,
            str(out),
        )
        model_free_ptq(
            model_stub=str(src),
            save_directory=str(loc),
            scheme=plan.scheme,
            ignore=list(plan.ignore),
            device="cpu",
            max_workers=1,
        )
        return inspect_weights(src, loc, int(precision[3:]), layers)

    with TemporaryDirectory(dir=out) as tmp:
        base = Path(tmp) / "fixture"
        base.mkdir()
        cfg = json.loads((source / "config.json").read_text())
        cfg.update(num_hidden_layers=1, hidden_size=128, intermediate_size=256)
        (base / "config.json").write_text(json.dumps(cfg))
        sample = {"fc.weight": torch.randn(128, 256, dtype=torch.bfloat16)}
        for sub in (
            *TARGETS,
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
        ):
            sample["layers.0." + sub + ".weight"] = torch.randn(
                128, 256, dtype=torch.bfloat16
            )
        sample["layers.0.input_layernorm.weight"] = torch.ones(
            128, dtype=torch.bfloat16
        )
        save_file(sample, str(base / "model.safetensors"), metadata={"format": "pt"})
        fixtures = {
            precision: export(base, Path(tmp) / precision, precision, 1)
            for precision in ("int8", "int4")
        }
        write_json(out / "fixture-passed.json", fixtures)
    full = {}
    for precision in ("int8", "int4"):
        full[precision] = export(source, out / precision, precision, 5)
    write_json(
        out / "body-packed.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            source=HEAD,
            revision=CHECKPOINTS[HEAD],
            variants=full,
        ),
    )


if __name__ == "__main__":
    main()
