"""Release per-request numeric data without prompts, outputs, server logs or credentials.

Run after audit_study and both grading pipelines. Paths are explicit, so an
earlier failed attempt or smoke test can never enter the release implicitly.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from .inference import outcsv, token_hash
from .panels import digest, read


def scores(stage, seed, arm, source, analysis, grading):
    if stage in ("sample", "width"):
        prefix = "gradeW" if stage == "width" else "grade"
        g = json.loads(
            (analysis / f"{prefix}{seed}" / f"qwen3-8b-{arm}.json").read_text()
        )
        assert g["source"] == source
        rows = g["samples"]
        assert len(set(x["prompt_id"] for x in rows)) == len(rows) == 384
    else:
        name = "math" if stage == "long" else "reason"
        rows = read(grading / name / "grades" / f"{arm}.jsonl")
        assert (
            len(set(x["prompt_id"] for x in rows))
            == len(rows)
            == (500 if name == "math" else 128)
        )
    return {r["prompt_id"]: r for r in rows}


def observations(root, item, panel, analysis, grading):
    arm, stage, seed = item["arm"], item["stage"], int(item["seed"])
    source = root / arm / "records.jsonl"
    assert item["group"] == root.name and digest(source) == item["sha256"]
    grades = scores(stage, seed, arm, item["sha256"], analysis, grading)
    records = read(source)
    assert len(records) == int(item["prompts"])
    for row in records:
        assert row["arm"] == arm and row["seed"] == seed
        x = row["prompt_id"]
        assert (x in grades) == (row["dataset"] != "chat")
        g = grades.get(x)
        correct = closed = boxed = None
        if g is not None:
            if stage in ("sample", "width"):
                assert row["dataset"] == g["dataset"]
                correct = int(g["pass"])
            else:
                assert token_hash(row["token_ids"]) == g["token_sha256"]
                assert all(g[k] == row[k] for k in ("level", "n", "cap_hit"))
                correct = int(g["correct"])
                closed, boxed = int(g["closed"]), int(g["boxed"])
        yield dict(
            study=stage,
            prompt=panel[x],
            task=row["dataset"],
            level=row["level"],
            arm=arm,
            seed=seed,
            group=root.name,
            device=item["device"],
            temp=row["temperature"],
            prompt_tokens=row["prompt_tokens"],
            cap=row["cap"],
            generated=row["n"],
            cap_hit=int(row["cap_hit"]),
            seconds=row["seconds"],
            checks=row["checks"],
            correct=correct,
            closed_think=closed,
            boxed=boxed,
        )


def export(args):
    groups = {p.name: p for p in args.runs}
    assert len(groups) == len(args.runs)
    with (args.analysis / "run_audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    panel = {
        k: {r["prompt_id"]: i for i, r in enumerate(read(args.inputs / (k + ".jsonl")))}
        for k in ("standard", "math500")
    }
    cases = []
    seen = set()
    for item in audit:
        stage = item["stage"]
        if stage not in {"sample", "long", "reason", "width"}:
            continue
        name = item["group"]
        source = groups[name]
        seen.add(name)
        data = panel["standard" if stage in ("sample", "width") else "math500"]
        cases.extend(observations(source, item, data, args.analysis, args.grading))
    assert set(groups) == seen
    assert Counter(r["study"] for r in cases) == {
        "sample": 11136,
        "width": 928,
        "long": 2000,
        "reason": 512,
    }
    assert len(
        set((r["study"], r["arm"], r["seed"], r["prompt"]) for r in cases)
    ) == len(cases)
    outcsv(args.analysis, "requests", cases)
    print(
        f"Verified and exported {len(cases)} request measurements in {len(seen)} groups"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("inputs", "grading", "analysis"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    export(p.parse_args())
