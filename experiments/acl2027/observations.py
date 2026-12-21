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
from .paper_tables import LK, SAMPLE, rows


def by_seed(cases, kl, seeds):
    """Report variability across sampling runs separately from prompt CIs."""
    results = []
    for seed in seeds:
        data = [r for r in cases if r["study"] == "sample" and r["seed"] == seed]
        total = {a: sum(r["seconds"] for r in data if r["arm"] == a) for a in SAMPLE}
        reference_length = sum(r["generated"] for r in data if r["arm"] == "bf16")
        for arm in SAMPLE:
            requests = [r for r in data if r["arm"] == arm]
            assert len({r["prompt"] for r in requests}) == len(requests) == 464
            outputs = sum(r["generated"] for r in requests)
            correct = [r["correct"] for r in requests if r["correct"] is not None]
            assert len(correct) == 384
            score = 0.0
            if arm != "bf16":
                scores = [
                    r for r in kl if int(r["seed"]) == seed and r["method"] == LK[arm]
                ]
                assert (
                    len(scores)
                    == len({r["prompt_id"] for r in scores})
                    == len(requests)
                )
                assert sum(int(r["n"]) for r in scores) == reference_length
                score = sum(float(r["forward_kl"]) for r in scores) / len(scores)
            direct = arm.replace("hier_", "direct_")
            results.append(
                dict(
                    seed=seed,
                    arm=arm,
                    tokens_per_s=outputs / total[arm],
                    speed_vs_bf16=total["bf16"] / total[arm],
                    speed_vs_direct=total[direct] / total[arm]
                    if arm.startswith("hier")
                    else None,
                    passed=sum(correct),
                    graded=len(correct),
                    forward_kl_per_sequence=score,
                )
            )
    return results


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
    outcsv(
        args.analysis,
        "sample_seeds",
        by_seed(
            cases, rows(args.analysis / "diagnostics" / "kl_prompts.csv"), (17, 43, 109)
        ),
    )
    print(
        f"Verified and exported {len(cases)} request measurements in {len(seen)} groups"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("inputs", "grading", "analysis"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    export(p.parse_args())
