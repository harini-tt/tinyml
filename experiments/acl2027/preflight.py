"""Fail closed on the GPU model, public BF16 weights or calibrated replica/draft mismatch."""

from pathlib import Path
import argparse
import hashlib
from importlib import metadata
import json
import time
import sys

TARGET = "b968826d9c46dd6066d109eabc6255188de91218"
MODEL = "Qwen/Qwen3-8B"
SGLANG = "a3f0bff5babfe18d3862e134449cd8fd11fcb84a"
CHIPS = {
    "qwen3_8b-drafter-int4": "0debad145797a08be7b0558142d248903c919321f60b71b1f61ea2d45633eb86",
    "qwen3_8b-drafter-int8": "26a6ebaed1827f7f943820b038dc0a8c684fb915559af88186d5349db4b207c3",
    "qwen3_8b-replica-nvfp4-a16-q276-lmhead-w8": "101ad62db7f49bf48ab559d3bee25b1adc8bc8408795239949c7c1ca6d205240",
}
LLAMA_CHIPS = {
    "llama31_8b-drafter-int4": "8434e6d922128057994428851fe780c530a7cd08c1f6dd9c3d4a506bebb7e7cd",
    "llama31_8b-drafter-int8": "362cf5a39c794b0d93714b97e9d267e066f0da6c82f684517eda7fd2e3230477",
    "llama31_8b-replica-tuned-transfer-w8": "46dcb12b7cb330f7160435f159dae9f97a3e05bc137f46db26d2f9292d10a74d"
}
LLAMA_SHARDS = {
    "model-00002-of-00004.safetensors": "09d433f650646834a83c580877bd60c6d1f88f7755305c12576b5c7058f9af15",
    "model-00003-of-00004.safetensors": "fc1cdddd6bfa91128d6e94ee73d0ce62bfcdb7af29e978ddcab30c66ae9ea7fa",
    "model-00001-of-00004.safetensors": "2b1879f356aed350030bb40eb45ad362c89d9891096f79a3ab323d3ba5607668",
    "model-00004-of-00004.safetensors": "92ecfe1a2414458b4821ac8c13cf8cb70aed66b5eea8dc5ad9eeb4ff309d6d7b"
}
PIN = {
    "torch": "2.14.1",
    "sglang-kernel": "0.4.11",
    "transformers": "5.19.0",
    "flashinfer-python": "0.7.4",
    "compressed-tensors": "0.18.0",
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download():
    from huggingface_hub import snapshot_download

    for attempt in range(4):
        try:
            path = Path(
                snapshot_download(
                    MODEL,
                    revision=TARGET,
                    # A complete snapshot includes the license and model card for offline checks.
                    max_workers=4,
                )
            )
            break
        except Exception as e:
            print("HF staging retry", attempt, type(e).__name__, flush=True)
            if attempt == 3:
                raise
            time.sleep(4)
    target_shards = json.loads(
        Path(__file__).with_name("target_shards.json").read_text()
    )
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    assert set(index.values()) == set(target_shards)
    for name, expected in target_shards.items():
        assert sha(path / name) == expected, name
        print("verified", name, flush=True)
    print("TARGET READY", path, flush=True)


def local_weights(root, chips=None):
    from safetensors import safe_open

    rows = {}
    for name, expected in (chips or CHIPS).items():
        file = root / name / "model.safetensors"
        actual = sha(file)
        assert actual == expected, (file, actual, expected)
        with safe_open(str(file), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            assert len(keys) >= 40
            ix = file.parent / "model.safetensors.index.json"
            if ix.exists():
                mapping = json.loads(ix.read_text())["weight_map"]
                assert set(mapping.values()) == {file.name}
                assert set(mapping) == keys
        desc = json.loads((file.parent / "sglang_engine_prepare.json").read_text())
        if "drafter" in name:
            assert desc["plan"]["precision"] == name.split("-")[-1]
        else:
            variant = json.loads((file.parent / "head_variant.json").read_text())
            assert variant["variant_sha256"] == expected
        rows[name] = dict(sha256=actual, tensors=len(keys), size=file.stat().st_size)
        print("verified", name, actual, flush=True)
    return rows


def verify_package():
    """Validate every code file and input against the staged package digest."""
    manifest = Path("package-manifest.json")
    code = Path("build.sha256").read_text().strip()
    assert sha(manifest) == code
    entries = json.loads(manifest.read_text())
    assert "experiments/acl2027/run_arm.py" in entries
    assert "tools/engaging/head_kernel.py" in entries
    assert "sglang_plugin/tinyml_sglang/sampling.py" in entries
    for rel, h in entries.items():
        src = Path(rel)
        assert not src.is_absolute() and ".." not in src.parts and not src.is_symlink()
        assert sha(src) == h, rel
    print("Verified", len(entries), "source and data files", code, flush=True)
    return code


def check():
    import torch
    from huggingface_hub import snapshot_download
    from .panels import read
    from .run_arm import gpu_info

    assert __debug__ and sys.version_info[:2] == (3, 12)
    code = verify_package()
    # The W8 worker imports its Marlin path lazily inside the scheduler.
    from tools.engaging.head_kernel import error, projection, reference

    assert all(callable(x) for x in (error, projection, reference))
    packages = {name: metadata.version(name).split("+")[0] for name in PIN}
    assert packages == PIN, packages
    version = json.loads(
        metadata.distribution("sglang").read_text("direct_url.json") or "{}"
    )
    assert version.get("vcs_info", {}).get("commit_id") == SGLANG, version
    plugin = metadata.entry_points(group="sglang.srt.plugins", name="tinyml_hier")
    assert len(plugin) == 1
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    g = gpu_info()
    assert torch.cuda.get_device_capability(0) == ((8, 9) if "L40S" in g else (8, 6))
    print(g)
    from .llama_panels import MODEL as LMODEL, SHA
    lock = json.loads(Path("acl-inputs/inputs.json").read_text())
    llama = lock["model"] == LMODEL
    name, revision = (LMODEL,SHA) if llama else (MODEL,TARGET)
    assert lock["revision"] == revision and name == lock["model"]
    root = Path(snapshot_download(name, revision=revision, local_files_only=True))
    assert root.name == revision
    if llama:
        mapping = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
        assert set(mapping.values()) == set(LLAMA_SHARDS)
        for file, expected in LLAMA_SHARDS.items():
            assert sha(root/file) == expected, file
            print("verified",file,flush=True)
    for file, h in lock["hashes"].items():
        assert sha(Path("acl-inputs") / file) == h
    assert len(read(Path("acl-inputs/standard.jsonl"))) == 464
    if not llama:
        assert len(read(Path("acl-inputs/math500.jsonl"))) == 500
    weights = local_weights(Path("checkpoints/sglang"), LLAMA_CHIPS if llama else CHIPS)
    record = dict(
        code=code,
        gpu=g,
        packages=packages,
        sglang=SGLANG,
        weights=weights,
        model=revision,
        inputs=lock,
    )
    Path("runs").mkdir(exist_ok=True)
    Path("runs/preflight.json").write_text(json.dumps(record, indent=2) + "\n")
    print("PREFLIGHT PASSED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--local-weights", type=Path)
    args = parser.parse_args()
    if args.download:
        download()
    elif args.local_weights:
        local_weights(args.local_weights)
    else:
        check()
