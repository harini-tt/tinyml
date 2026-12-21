"""Read-only download from the team's experiment volume. No GPU allocation."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path

DELTA_RUNS = {"a": ("0", "ties", "01"), "b": ("025", "05", "075"), "c": ("1", "15", "2", "3")}
WIDTHS = (16, 32, 48, 64, 96, 128)
ARMS = (
    "bf16",
    "direct_d0",
    "direct_d05",
    "direct_d1",
    "replica_dflash",
    "hier_d0",
    "hier_d05",
    "hier_d1",
)


def names():
    for suffix, ds in DELTA_RUNS.items():
        for d in ds:
            yield from traced(f"exp3_delta_{suffix}", f"hier_k64_d{d}")
    for d in (0, 1):
        for k in WIDTHS:
            yield from traced(f"exp4_k_d{d}", f"hier_k{k}_d{d}")
    for arm in ARMS:
        for file in ("meta.json", "records.jsonl"):
            yield f"exp2_std_table1/{arm}/{file}"
        if arm.startswith("hier"):
            yield f"exp2_std_table1/traces/{arm}/trace.jsonl"
    for file in ("summary.json", "divergence.json"):
        yield f"exp2_std_table1/{file}"
    for model in ("qwen3-4b", "llama31-8b", "gemma4-12b"):
        for arm in ("direct_d0", "direct_d1", "hier_d0", "hier_d1"):
            yield f"fourmodel-tuned-v1-{model}/{arm}/records.jsonl"


def traced(study, arm):
    for name in ("trace.jsonl", "records.jsonl", "meta.json"):
        yield f"{study}/traces/{arm}/{name}"
    yield f"{study}/{arm}/records.jsonl"


def main():
    import modal

    ap = argparse.ArgumentParser()
    ap.add_argument("dest", type=Path)
    ap.add_argument("--weights", type=Path, help="optional repository root for calibrated weights")
    args = ap.parse_args()
    v = modal.Volume.from_name("tinyml-experiments", environment_name="main")

    def pull(path):
        dst = args.dest / path
        if path.startswith("fourmodel-tuned-v1-"):
            model, arm, _ = path.removeprefix("fourmodel-tuned-v1-").split("/")
            dst = args.dest / "transfer" / model / (arm + ".jsonl")
        if not dst.exists():
            dst.parent.mkdir(exist_ok=True, parents=True)
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            with tmp.open("wb") as fp:
                for block in v.read_file("/runs/" + path):
                    fp.write(block)
            tmp.replace(dst)
        data = dst.read_bytes()
        if path.endswith(".json"):
            json.loads(data)
        else:
            assert data.strip() and all(isinstance(json.loads(l), dict) for l in data.splitlines())
        return str(dst.relative_to(args.dest)), hashlib.sha256(data).hexdigest()

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        receipts = dict(pool.map(pull, names()))
    (args.dest / "sha256.json").write_text(json.dumps(receipts, sort_keys=True, indent=2) + "\n")
    print("Checked", len(receipts), "files")
    pinned = Path(__file__).with_name("archive_sha256.json")
    assert receipts == json.loads(pinned.read_text()), "The archived input measurements changed"
    if args.weights:
        if __package__:
            from .preflight import CHIPS, local_weights
        else:
            from preflight import CHIPS, local_weights
        root = args.weights / "checkpoints/sglang"
        for model in CHIPS:
            directory = root / model
            directory.mkdir(parents=True, exist_ok=True)
            for obj in v.listdir("/checkpoints/sglang/" + model):
                p = Path(obj.path)
                if p.suffix not in (".py", ".safetensors", ".json", ".jinja", ".yaml"):
                    continue
                target = directory / p.name
                if target.exists() and target.stat().st_size == obj.size:
                    continue
                tmp = directory / (p.name + ".partial")
                with tmp.open("wb") as fp:
                    for chunk in v.read_file("/checkpoints/sglang/" + model + "/" + p.name):
                        fp.write(chunk)
                assert tmp.stat().st_size == obj.size
                tmp.replace(target)
        local_weights(root)


if __name__ == "__main__":
    main()
