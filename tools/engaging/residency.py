"""Audit exactly shared on-disk vocabulary tensors and the theoretical BF16 KV row payload."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

from steve.utils import write_json
from sglang_engine import CHECKPOINTS


def headers(folder):
    result = {}
    for file in sorted(folder.glob("*.safetensors")):
        with file.open("rb") as stream:
            raw = stream.read(8)
            header = json.loads(stream.read(struct.unpack("<Q", raw)[0]))
            start = stream.tell()
        for key, item in header.items():
            if key == "__metadata__":
                continue
            if key in result:
                raise ValueError("Duplicate parameter")
            lo, hi = item["data_offsets"]
            if not (0 <= lo < hi and start + hi <= file.stat().st_size):
                raise ValueError("Invalid tensor payload offsets")
            result[key] = (file, start + lo, hi - lo, item["dtype"], item["shape"])
    if not result:
        raise ValueError("Missing checkpoint")
    return result


def hash_tensor(item):
    filename, offset, size, dtype, shape = item
    h = hashlib.sha256()
    with filename.open("rb") as stream:
        stream.seek(offset)
        remaining = size
        while remaining:
            block = stream.read(min(remaining, 8 * 1024 * 1024))
            if not block:
                raise ValueError("Truncated tensor")
            remaining -= len(block)
            h.update(block)
    return dict(sha256=h.hexdigest(), size=size, dtype=dtype, shape=shape)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = {}
    for size in ("4B", "8B"):
        target = "Qwen/Qwen3-" + size
        draft = "z-lab/Qwen3-" + size + "-DFlash-b16"

        def model(key):
            return (
                a.state
                / "hf/hub"
                / ("models--" + key.replace("/", "--"))
                / "snapshots"
                / CHECKPOINTS[key]
            )

        tag = "qwen3_" + size.lower()
        root = a.state / ("q276-rebuild" if size == "8B" else "model-scale/" + tag)
        base = root / (tag + "-replica-nvfp4-a16-q276-rebuilt")
        w8 = (a.state / "variants" if size == "8B" else root) / "q276-lmhead-w8"
        paths = dict(bf16=model(target), drafter=model(draft), replica=base, w8=w8)
        indexes = {k: headers(f) for k, f in paths.items()}
        totals = {k: sum(q[2] for q in idx.values()) for k, idx in indexes.items()}
        vocabulary = {}
        shared = {}
        for key in ("model.embed_tokens.weight", "lm_head.weight"):
            vocabulary[key] = {
                arm: hash_tensor(idx[key]) for arm, idx in indexes.items() if key in idx
            }
        for variant in ("replica", "w8"):
            shared[variant] = sum(
                h["bf16"]["size"]
                for h in vocabulary.values()
                if h.get("bf16") and h.get(variant) == h["bf16"]
            )
        config = json.loads((paths["bf16"] / "config.json").read_text())
        if config.get("tie_word_embeddings") != (size == "4B"):
            raise ValueError("Unexpected model tying")
        row = (
            2
            * 2
            * config["num_hidden_layers"]
            * config["num_key_value_heads"]
            * config["head_dim"]
        )
        result[tag] = dict(
            payload_bytes=totals,
            weights=vocabulary,
            deduplicable_vocab_bytes=shared,
            bf16_kv_bytes_per_token_per_target=row,
            target_revision=CHECKPOINTS[target],
            drafter_revision=CHECKPOINTS[draft],
            config={
                k: config[k]
                for k in (
                    "num_hidden_layers",
                    "num_key_value_heads",
                    "head_dim",
                    "tie_word_embeddings",
                )
            },
        )
    write_json(a.output, dict(job=os.environ["SLURM_JOB_ID"], checkpoints=result))


if __name__ == "__main__":
    main()
