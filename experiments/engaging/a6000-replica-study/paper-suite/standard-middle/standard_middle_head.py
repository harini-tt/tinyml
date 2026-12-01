"""Add the paper's identical W8 vocabulary projection to three locked q276 middle replicas."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tools.engaging.head_variant import tensor_hash

SOURCE_SHA = {
    "int4": "33008c1c6e2475caf48f6f3255cf4d0d1fb8f3c42943bf89133b64391b81d85f",
    "int8": "00f449753d01573c14809d82f53e2ba5f24cbfac1451c34ba6f001cab95eb475",
    "fp8": "55ef693461e79a51eb2e16920da99c125d41cceec8d664dda796174c781db788",
}
HEAD = {"lm_head.weight_packed", "lm_head.weight_scale", "lm_head.weight_shape"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def add_head(source, target, precision, head, group, dense_hash):
    weights = source / "model.safetensors"
    sha = digest(weights)
    if sha != SOURCE_SHA[precision]:
        raise ValueError(f"Unrecognized decoder checkpoint for {precision}")
    head_hashes = {k: tensor_hash(v) for k,v in head.items()}
    if target.exists():
        record = json.loads((target / "assembly.json").read_text())
        if (record["source_sha256"] != sha or record["head_tensors"] != head_hashes
                or digest(target / weights.name) != record["sha256"]
                or digest(target / "config.json") != record["config_sha256"]):
            raise ValueError(f"Existing {precision} artifact differs")
        return
    with TemporaryDirectory(dir=target.parent) as tmp:
        dest = Path(tmp) / "checkpoint"
        dest.mkdir()
        cfg = json.loads((source/"config.json").read_text())
        q = cfg["quantization_config"]
        if cfg["tie_word_embeddings"] or q["ignore"] != ["lm_head"] or set(q["config_groups"]) != {"group_0"}:
            raise ValueError("Expected a dense, untied output head")
        q["ignore"].remove("lm_head")
        q["config_groups"]["output_head_int8"] = group
        (dest/"config.json").write_text(json.dumps(cfg, indent=2)+"\n")
        with safe_open(weights,framework="pt",device="cpu") as f:
            if tensor_hash(f.get_tensor("lm_head.weight")) != dense_hash:
                raise ValueError("The dense vocabulary weights differ from the paper parent")
            body = {k:f.get_tensor(k) for k in f.keys() if k != "lm_head.weight"}
            if HEAD.intersection(body):
                raise ValueError("Duplicate output-head weights")
            save_file({**body, **head}, dest/weights.name, metadata=f.metadata())
            with safe_open(dest/weights.name,framework="pt",device="cpu") as saved:
                if set(saved.keys()) != set(body) | HEAD:
                    raise ValueError("Tensor names changed")
                for key, value in body.items():
                    if tensor_hash(value) != tensor_hash(saved.get_tensor(key)):
                        raise ValueError(f"Changed decoder tensor {key}")
                for key, expected in head_hashes.items():
                    if tensor_hash(saved.get_tensor(key)) != expected:
                        raise ValueError(f"Changed head tensor {key}")
        for path in source.iterdir():
            if path.name not in (weights.name,"config.json") and path.is_file():
                shutil.copyfile(path,dest/path.name)
        receipt = dict(precision=precision, source_sha256=sha, head_tensors=head_hashes,
                       unchanged_decoder_tensors=len(body), sha256=digest(dest/weights.name),
                       config_sha256=digest(dest/"config.json"))
        (dest/"assembly.json").write_text(json.dumps(receipt,indent=2)+"\n")
        dest.rename(target)
        print(precision,receipt["sha256"],flush=True)


def prepare(state, out):
    out.mkdir(parents=True,exist_ok=True)
    donor = state/"variants/q276-lmhead-w8"
    donor_proof = json.loads((donor/"head_variant.json").read_text())
    if digest(donor/"model.safetensors") != donor_proof["variant_sha256"]:
        raise ValueError("Original W8 artifact differs from its production receipt")
    cfg = json.loads((donor/"config.json").read_text())
    group = cfg["quantization_config"]["config_groups"]["output_head_int8"]
    if group["targets"] != ["lm_head"] or group["weights"]["num_bits"] != 8:
        raise ValueError("Unexpected W8 group")
    parent = state/"q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt/model.safetensors"
    with safe_open(parent,framework="pt") as src:
        dense_hash = tensor_hash(src.get_tensor("lm_head.weight"))
    with safe_open(donor/"model.safetensors",framework="pt") as f:
        head = {k:f.get_tensor(k) for k in HEAD}
        for precision in SOURCE_SHA:
            add_head(state/"nov29-middle"/precision,out/precision,precision,head,group,dense_hash)
    (out/"complete.json").write_text(json.dumps({"donor_sha256":donor_proof["variant_sha256"],"dense_head_sha256":dense_hash})+"\n")


if __name__ == "__main__":
    import sys
    torch.set_num_threads(2)
    prepare(*map(Path,sys.argv[1:]))
