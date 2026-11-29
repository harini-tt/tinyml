"""Rebuild the two public instruction panels from their pinned JSONL sources."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
SOURCES = {
    "spec_bench": (
        "https://raw.githubusercontent.com/hemingkx/Spec-Bench/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl",
        "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04",
    ),
    "ifeval": (
        "https://huggingface.co/datasets/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl",
        "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
    ),
}


def main():
    raw = ROOT / "data/raw"
    dest = ROOT / "data/manifests"
    raw.mkdir(exist_ok=True, parents=True)
    dest.mkdir(exist_ok=True, parents=True)
    for name, (url, expected) in SOURCES.items():
        target = raw / (name + ".jsonl")
        if not target.is_file():
            with urlopen(url, timeout=45) as response:
                data = response.read()
        else:
            data = target.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Source hash mismatch for {name}")
        if not target.is_file():
            target.write_bytes(data)
    with TemporaryDirectory() as temp:
        subprocess.run(
            [
                sys.executable,
                ROOT / "tools/build_regime.py",
                raw / "spec_bench.jsonl",
                temp,
                "40",
            ],
            check=True,
        )
        rows = [
            dict(r, split="evaluation")
            for r in map(
                json.loads, (Path(temp) / "regime.jsonl").read_text().splitlines()
            )
            if r["dataset"] == "chat"
        ]
    docs = map(json.loads, (raw / "ifeval.jsonl").read_text().splitlines())
    instr = [
        dict(
            prompt_id="ifeval/" + str(r["key"]),
            dataset="ifeval",
            split="evaluation",
            prompt=r["prompt"],
        )
        for r in docs
    ]
    for name, records, want in (
        (
            "team-chat40",
            rows,
            "0604c86040ca56c5c5dbf6886f837f858198ea6ed5483757d8b0086d1c036c89",
        ),
        (
            "team-ifeval",
            instr,
            "d23f93f9894435efa535859dc232c3191afe8337a4322dc840fc14345904c031",
        ),
    ):
        data = "".join(json.dumps(r) + "\n" for r in records).encode()
        assert hashlib.sha256(data).hexdigest() == want
        (dest / (name + ".jsonl")).write_bytes(data)


if __name__ == "__main__":
    main()
