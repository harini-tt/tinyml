"""Cross-check the cohort, software, device and conditional replay before reporting.

Each explicit argument is a single, fully copied suite directory. No connection
to a provider or access to model-generated programs is required.
"""

import argparse
import hashlib
import json
from pathlib import Path

from .inference import entries, outcsv
from .panels import digest, read
from .paper_tables import LONG, SAMPLE

STAGES = {
    "sample": SAMPLE,
    "width": ["hier_d0"],
    "long": LONG,
    "reason": LONG,
    "kl": ["direct", "shared", "native"],
    "greedy-replay": LONG,
    "screen": ["hier_d1", "hier_d0"],
}


def verify(root, inputs, sampled=None):
    report = json.loads((root / "validated.json").read_text())
    stage = report["stage"]
    group = entries(root)
    assert set(group) == set(STAGES[stage]), (root, group.keys())
    lock = json.loads((inputs / "inputs.json").read_text())
    args = report["args"]
    assert args["stage"] == stage and not args["custom"]
    assert "L40S" in report["gpu"]
    assert len(report["code"]) == 64
    card = hashlib.sha256(report["gpu"].split(",")[1].encode()).hexdigest()[:10]
    seed = args["seed"]
    panel = "math500" if stage in ("long", "reason") else "standard"
    manifest = inputs / (panel + ".jsonl")
    assert digest(manifest) == lock["hashes"][manifest.name]
    items = read(manifest)
    assert len(items) == (500 if panel == "math500" else 464)
    if stage == "reason":
        items = items[:128]
    if panel == "math500":
        part, total = map(int, args["parts"].split("/"))
        assert total == (9 if stage == "long" else 4) and 0 <= part < total
        items = items[part::total]
        assert seed == 17
    elif stage in ("sample", "kl"):
        assert seed in lock["sampling_seeds"]
    expected_temperature = {"sample": 1, "width": 1, "reason": 0.6}.get(stage, 0)
    if stage == "width":
        assert seed in (43, 109)
    ledger = []
    for arm, (summary, config, records) in group.items():
        cfg = config["args"]
        assert config["inputs"] == lock and config["git"] == report["code"]
        assert bool(cfg.get("short_buffer")) == (stage == "width")
        assert cfg["panel"] == panel and cfg["seed"] == seed and cfg["temp"] == expected_temperature
        assert len(records) == len(items) == config["expected"] == summary["records"]
        expected_teacher = None
        if stage == "kl":
            assert sampled is not None
            expected_teacher = sampled / "bf16" / "records.jsonl"
            c = json.loads((sampled / "bf16" / "configuration.json").read_text())
            assert (
                c["gpu"] == config["gpu"] and c["args"]["seed"] == seed and c["args"]["temp"] == 1
            )
        if stage == "greedy-replay":
            expected_teacher = inputs / f"greedy-{arm}.jsonl"
        if expected_teacher:
            assert config["teacher_sha256"] == digest(expected_teacher)
            teacher = {x["prompt_id"]: x["token_ids"] for x in read(expected_teacher)}
        else:
            assert config["teacher_sha256"] is None
        for r, item in zip(records, items, strict=True):
            pid = item["prompt_id"]
            assert (r["prompt_id"], r["dataset"], r["prompt_tokens"]) == (
                pid,
                item["dataset"],
                len(item["input_ids"]),
            )
            if expected_teacher:
                assert r["token_ids"] == teacher[pid]
            else:
                assert r["cap"] == item["cap"]
            if panel == "math500":
                assert r["level"] == item["level"]
        assert summary["sha"] == digest(root / arm / "records.jsonl")
        ledger.append(
            dict(
                group=root.name,
                stage=stage,
                seed=seed,
                partition=args["parts"] or "all",
                arm=arm,
                prompts=len(items),
                generated_tokens=sum(r["n"] for r in records),
                device=card,
                build=report["code"],
                sha256=summary["sha"],
                source_replay=config["teacher_sha256"] or "",
            )
        )
    return ledger


def audit(roots, inputs, out):
    groups = {}
    for path in roots:
        info = json.loads((path / "validated.json").read_text())
        args = info["args"]
        key = (info["stage"], args["seed"], args["parts"])
        assert key not in groups, key
        groups[key] = path
    required = {(k, s, None) for k in ("sample", "kl") for s in (17, 43, 109)}
    required.update((k, 17, None) for k in ("screen", "greedy-replay"))
    required.update(("width", s, None) for s in (43, 109))
    for study, denominator in [("long", 9), ("reason", 4)]:
        required.update((study, 17, f"{i}/{denominator}") for i in range(denominator))
    assert set(groups) == required, (required - set(groups), set(groups) - required)
    rows = []
    for key, path in sorted(groups.items()):
        rows.extend(verify(path, inputs, groups.get(("sample", key[1], None))))
    for arm in SAMPLE:
        panels = []
        for seed in (17, 43, 109):
            records = read(groups["sample", seed, None] / arm / "records.jsonl")
            panels.append([row["token_ids"] for row in records])
        for i, j in ((0, 1), (0, 2), (1, 2)):
            assert panels[i] != panels[j], ("unchanged across seeds", arm, i, j)
    timed = [r for r in rows if r["stage"] in ("sample", "width", "long", "reason")]
    assert len(timed) == 78 and sum(r["prompts"] for r in timed) == 464 * 26 + 500 * 4 + 128 * 4
    assert len({r["device"] for r in timed if r["stage"] in ("sample", "width")}) == 1
    outcsv(out, "run_audit", rows)
    print(
        f"Checked {len(groups)} groups, {len(rows)} raw files and {sum(r['prompts'] for r in timed)} timed outputs."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    audit(a.runs, a.inputs, a.out)
