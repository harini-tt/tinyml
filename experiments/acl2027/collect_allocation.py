"""Reduce an equal-retention replay against a completed target run."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .panels import digest, read
from .request_analysis import write_csv
from .transfer_panel import COUNTS, SEED
from .validate import validate


def pair(row, target, blocks, original):
    """Check every target token and local score before summing a response."""
    for key in ("prompt_id", "dataset", "token_ids", "n"):
        assert target[key] == row[key]
    assert row["n"] == len(row["token_ids"]) > 0
    pos, maximum, scores = 0, 0., []
    for block in blocks:
        assert block["start"] == pos and block["n"] > 0
        old = original.pop((row["rid"], pos))
        assert old["n"] == block["n"]
        pos += block["n"]
        if block["start"] == 0:
            assert block["prefill"] and pos == 1 and "minimum_kl" not in block
            continue
        oracle = old["sums"]["s1.0"][:2]
        base = block["sums"]["s1.0"][:2]
        assert np.allclose(base, oracle, atol=1e-8, rtol=0)
        test = block["minimum_kl"]
        error = test["max_retention_error"]
        assert 0 <= error < 2e-12
        maximum = max(maximum, error)
        x = np.asarray(test["costs"], dtype=np.float64)
        assert x.shape == (block["n"], 4) and np.isfinite(x).all()
        assert x.min() >= -2e-12 and (x[:, 2:] - x[:, :2]).max() < 2e-12
        assert np.allclose(x[:, :2].sum(0), base, atol=1e-11, rtol=0)
        scores.extend(x)
    assert pos == row["n"] == len(scores) + 1
    z = np.asarray(scores).reshape(-1, 4)
    f0, r0, f1, r1 = z.sum(0)
    return dict(model="qwen", seed=SEED, task=row["dataset"], prompt_id=row["prompt_id"],
                positions=len(z), base=f0, minimum=f1, base_reverse_on_target=r0,
                minimum_reverse_on_target=r1, base_after=int((z[:, 0].cumsum() > 2.).sum()),
                minimum_after=int((z[:, 2].cumsum() > 2.).sum()), max_retention_error=maximum)


def collect(root, source, pilot):
    def obj(path):
        return json.loads(path.read_text())

    assert __debug__, "Enable assertions"
    stage = "waterpilot" if pilot else "water"
    current = root / stage
    data = current / "compare"
    shared = source / ("hpilot" if pilot else "hkl") / "shared"
    reference = source / ("hpilot" if pilot else "htime") / "bf16" / "records.jsonl"
    build, prior = (obj(folder / "preflight.json") for folder in (root, source))
    for key in ("gpu", "model", "weights", "inputs", "sglang", "packages"):
        assert build[key] == prior[key]
    for path in (reference, shared / "records.jsonl"):
        assert digest(path) == obj(path.parent / "complete.json")["records_sha256"]
    meta = obj(current / "validated.json")
    cfg = obj(data / "configuration.json")
    assert meta["complete"] and meta["stage"] == stage
    assert meta["gpu"] == cfg["gpu"] == build["gpu"]
    assert meta["code"] == cfg["git"] == build["code"]
    assert cfg["inputs"] == prior["inputs"]
    assert cfg["args"]["model"] == "qwen3_8b" and cfg["args"]["arm"] == "hier_d1"
    assert cfg["args"]["minimum_kl"] and cfg["args"]["seed"] == SEED
    assert cfg["env"]["STEVE_MINIMUM_KL"] == "1"
    assert cfg["teacher_sha256"] == digest(reference)
    assert meta["results"] == [dict(name="compare", **validate(data, current / "logs/compare.txt"))]
    old = read(shared / "diagnostics.jsonl")
    by_start = {(block["rid"], block["start"]): block for block in old}
    assert len(by_start) == len(old)
    blocks = defaultdict(list)
    for block in read(data / "diagnostics.jsonl"):
        blocks[block["rid"]].append(block)
    records = read(data / "records.jsonl")
    targets = read(reference)
    assert len(records) == len(targets) == len(set(x["prompt_id"] for x in records))
    rows = [pair(x, y, blocks.pop(x["rid"]), by_start) for x, y in zip(records, targets)]
    assert not blocks and not by_start
    assert Counter(r["task"] for r in rows) == ({k: 1 for k in COUNTS} if pilot else COUNTS)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="New run directory")
    parser.add_argument("--source", type=Path, required=True, help="Frozen earlier run directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    rows = collect(args.root, args.source, args.pilot)
    filename = "pilot.csv" if args.pilot else "allocation.csv"
    write_csv(args.out / filename, rows)
    print(len(rows), "matched prompts,", sum(r["positions"] for r in rows), "post-prefill positions")
