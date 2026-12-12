"""Derive paired math/code calibration additions with identical token exposure per sequence."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from steve.utils import read_jsonl, write_json, write_jsonl
from tools.engaging_bench import digest


def order_key(*parts):
    return hashlib.sha256(("/".join(["tinyml-calibration-length-v1", *parts])).encode()).digest()


def build(source, output):
    original = json.loads((source/"corpora-ready.json").read_text())
    inputs, by_length = {}, {}
    for domain, prefix in (("math","gsm8k/"),("code","mbpp/")):
        name = "q531-" + domain
        file = source / (name + ".jsonl")
        if digest(file) != original[name]["sha256"]:
            raise ValueError("Source generations changed")
        rows = read_jsonl(file)
        inputs[domain] = rows
        bucket = defaultdict(list)
        for row in rows[276:]:
            if not row["prompt_id"].startswith(prefix) or not row["completion_ids"]:
                raise ValueError("Unexpected addition or empty continuation")
            bucket[len(row["prompt_ids"])].append(row)
        by_length[domain] = bucket
    parent = inputs["math"][:276]
    if inputs["code"][:276] != parent or len({r["prompt_id"] for r in parent})!=276:
        raise ValueError("Shared q276 corpus differs")
    pairs = []
    for n in sorted(by_length["math"].keys() & by_length["code"].keys()):
        ordered = [sorted(by_length[d][n],key=lambda r:order_key("within",r["prompt_id"])) for d in ("math","code")]
        pairs.extend(zip(*ordered))
    pairs.sort(key=lambda pair:order_key("order",pair[0]["prompt_id"],pair[1]["prompt_id"]))
    if len(pairs)!=151:
        raise ValueError("The verified 255/255 input cohorts should yield 151 exact-length pairs")
    corpora = {k:list(parent) for k in ("q427-math-matched","q427-code-matched","q427-math-full")}
    sample = []
    for m,c in pairs:
        limit=min(len(r["completion_ids"]) for r in (m,c))
        if len(m["prompt_ids"])!=len(c["prompt_ids"]) or limit<1:
            raise ValueError("Unmatched calibration exposure")
        sample.append(dict(math=m["prompt_id"],code=c["prompt_id"],prompt_tokens=len(m["prompt_ids"]),
                           retained_completion_tokens=limit,math_original=len(m["completion_ids"]),code_original=len(c["completion_ids"])))
        for label,row,n in (("q427-math-matched",m,limit),("q427-code-matched",c,limit),("q427-math-full",m,len(m["completion_ids"]))):
            corpora[label].append(dict(row,completion_ids=row["completion_ids"][:n]))
    output.mkdir(parents=True)
    data=output/"calibration-mix"
    data.mkdir()
    reports={}
    for name,rows in corpora.items():
        file=data/(name+".jsonl")
        write_jsonl(file,rows)
        reports[name]=dict(sequences=len(rows),input_tokens=sum(len(r["prompt_ids"]) for r in rows),
            completion_tokens=sum(len(r["completion_ids"]) for r in rows),sha256=digest(file))
    write_json(data/"corpora-ready.json",reports)
    lock=dict(parent=[r["prompt_id"] for r in parent],factors={k:[r["prompt_id"] for r in rows] for k,rows in corpora.items()},
              input_sha256={k:original[k]["sha256"] for k in ("q531-math","q531-code")},pairs=sample,
              script_sha256=digest(Path(__file__)),
              comparison="Matched math vs matched code changes content at equal prompt and continuation length for every pair. "
                         "Matched math vs full math uses exactly the same prompts and changes only how much of each real rollout is retained.")
    write_json(output/"calibration-mix-lock.json",lock)
    return reports


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--pack", choices=("q427-math-matched","q427-code-matched","q427-math-full"))
    args=p.parse_args()
    if args.pack:
        from tools.engaging.calibration_mix import pack
        pack(args.output/"calibration-mix",args.pack,args.output/"calibration-mix-lock.json")
    else:
        print(json.dumps(build(args.source,args.output),indent=2))
