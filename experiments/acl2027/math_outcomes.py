"""Decompose GSM8K errors while preserving the original final-number rule.

The cap and a parse failure are different events.  In particular a truncated
answer can still pass.  Keep all failures in the main denominator, and give
the complete cross-tab on each seed as a descriptive sensitivity check.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.datasets import grade, numeric_answer
from .panels import read, digest, STD
from .transfer_panel import HELD


def outcome(problem, text, capped):
    assert problem["dataset"] == "gsm8k"
    score = grade(problem, text)
    parsed = numeric_answer(text) is not None
    if score:
        assert parsed
    label = "pass" if score else ("numeric_error" if parsed else "unparsed")
    return ("cap_" if capped else "stop_") + label


def collect(runs, problems, measurements, tokenizers):
    from transformers import AutoTokenizer
    inputs = {r["prompt_id"]:r for r in read(problems) if r["dataset"]=="gsm8k"}
    assert digest(problems) in {STD,HELD} and len(inputs)==128
    token = {}
    with measurements.open(newline="") as f:
        group = defaultdict(dict)
        for row in csv.DictReader(f):
            if row["task"]!="gsm8k" or not row["accuracy"]:
                continue
            key = row["model"],int(row["seed"]),row["method"]
            pid = row["prompt_id"]
            assert pid not in group[key]
            group[key][pid] = row
    seen = set()
    for config in runs:
        model = config["model"]
        if model not in token:
            token[model] = AutoTokenizer.from_pretrained(tokenizers[model],local_files_only=True)
        seed = int(config["seed"])
        for method, path in config["arms"].items():
            path = Path(path)
            assert digest(path)==json.loads((path.parent/"complete.json").read_text())["records_sha256"]
            key = model,seed,method
            expected = group[key]
            assert key not in seen and set(expected)==set(inputs)
            seen.add(key)
            done = set()
            for row in read(path):
                if row["dataset"]!="gsm8k":
                    continue
                pid = row["prompt_id"]
                assert pid not in done and int(row["seed"])==seed
                done.add(pid)
                scored = expected[pid]
                assert row["cap_hit"] != row["ended"]
                n = len(row["token_ids"])
                assert int(float(scored["tokens"]))==n==row["n"]
                assert bool(float(scored["cap"]))==row["cap_hit"]
                assert not row["cap_hit"] or n==row["cap"]
                text = token[model].decode(row["token_ids"],skip_special_tokens=True)
                label = outcome(inputs[pid],text,row["cap_hit"])
                assert int(label.endswith("_pass"))==float(scored["accuracy"])
                yield dict(model=model,seed=seed,prompt_id=pid,method=method,outcome=label)
            assert done==set(inputs)


def summary(data):
    strata = defaultdict(dict)
    for row in data:
        key = row["model"],str(row["seed"]),row["prompt_id"]
        assert row["method"] not in strata[key]
        strata[key][row["method"]] = row["outcome"]
    cells = defaultdict(Counter)
    for (model,seed,pid),arms in sorted(strata.items()):
        for label in arms:
            if label=="s1":
                continue
            for g in (seed,"all"):
                key = model,g,label
                cells[key][arms["s1"],arms[label]]+=1
    for (m,s,ref),table in sorted(cells.items()):
        def count(test):
            return sum(v for (a,b),v in table.items() if test(a,b))
        def acc(v):
            return v.endswith("_pass")
        n = sum(table.values())
        for subset in ("all","cap_both","cap_s1","cap_ref","stop_both"):
            def include(a,b):
                region = {(0,0):"stop_both",(1,0):"cap_s1",(0,1):"cap_ref",(1,1):"cap_both"}
                return subset=="all" or subset==region[a.startswith("cap_"),b.startswith("cap_")]
            total = count(include)
            out = dict(model=m,seed=s,ref=ref,subset=subset,n=total,denominator=n)
            for j,prefix in enumerate(("s1","ref")):
                for k in ("pass","numeric_error","unparsed"):
                    out[prefix+"_"+k] = count(lambda a,b:include(a,b) and (a,b)[j].endswith("_"+k))
                assert sum(out[prefix+"_"+k] for k in ("pass","numeric_error","unparsed"))==total
            out["gain"] = count(lambda a,b:include(a,b) and acc(a) and not acc(b))
            out["loss"] = count(lambda a,b:include(a,b) and not acc(a) and acc(b))
            out["net"] = out["gain"]-out["loss"]
            assert out["s1_pass"]-out["ref_pass"]==out["net"]
            yield out


def write(path, rows):
    rows = list(rows)
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for name in ("cases","problems","out","llama","qwen"):
        ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args()
    rows=list(collect(json.loads(a.cases.read_text()),a.problems,a.out/"per_prompt.csv",
                      dict(llama=a.llama,qwen=a.qwen)))
    write(a.out/"math_labels.csv",rows)
    write(a.out/"math_pairs.csv",summary(rows))
