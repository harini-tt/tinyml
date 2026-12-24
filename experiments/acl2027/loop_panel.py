"""Build the linear DLoop timing calibration panel without accessing any grades."""
from pathlib import Path
import argparse
from collections import Counter
import json
from .panels import digest, read, write, balanced_order
from .transfer_panel import normalize, encoded, EVAL, EXCLUDE, STD, HELD


def build(source, transfer, tokenizer, out):
    from transformers import AutoTokenizer
    assert digest(source / "standard_v1.jsonl") == STD
    assert digest(transfer / "alpaca_eval.json") == EVAL
    assert digest(transfer / "heldout.jsonl") == HELD
    assert digest(source / "calibration.jsonl") == EXCLUDE["calibration"]
    model = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    std = read(source / "standard_v1.jsonl")
    locked = read(out / "standard.jsonl")
    assert len(std) == len(locked) == 464
    assert {r["prompt_id"]:encoded(model, "qwen", r) for r in std} == {r["prompt_id"]:r for r in locked}
    rows = read(source / "calibration.jsonl")
    ext = read(transfer / "heldout.jsonl")
    for task, n in (("mbpp", 16), ("alpaca", 10)):
        rows.extend([r for r in ext if r["dataset"] == task][:n])
    assert Counter(r["dataset"] for r in rows) == dict(gsm8k=16, humaneval=16, mbpp=16, alpaca=10)
    for key in (lambda r: r["prompt_id"], lambda r: normalize(r["prompt"])):
        assert len({key(r) for r in rows}) == len(rows)
        assert {key(r) for r in rows}.isdisjoint(key(r) for r in std)
    chosen = [encoded(model, "qwen", r) for r in balanced_order(rows, "dataset", 20261224)]
    assert {tuple(r["input_ids"]) for r in chosen}.isdisjoint(tuple(r["input_ids"]) for r in locked)
    assert all(r["cap"] > 0 for r in chosen)
    write(out / "loopcal.jsonl", chosen)
    path = out / "inputs.json"
    meta = json.loads(path.read_text())
    meta["hashes"]["loopcal.jsonl"] = digest(out / "loopcal.jsonl")
    path.write_text(json.dumps(meta, indent=2) + "\n")
    print(len(chosen), meta["hashes"]["loopcal.jsonl"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for flag in ("source", "transfer", "tokenizer", "out"):
        ap.add_argument("--"+flag, type=Path, required=True)
    build(**vars(ap.parse_args()))
