"""Lock a draft-only vocabulary from the q276 corpus and measure out-of-fold coverage."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from steve.utils import read_jsonl, write_json
from tools.engaging_bench import digest

WIDTHS = (2048, 4096, 8192, 16384)
STOPS = (151643, 151645)
VOCAB = 151936


def make_ids(rows, width):
    counts = Counter(t for r in rows for t in r["completion_ids"])
    inputs = Counter(t for r in rows for t in r["prompt_ids"])
    if any(not 0 <= t < VOCAB for t in counts.keys() | inputs.keys()):
        raise ValueError("Corpus contains a token outside the target vocabulary")
    ranking = sorted(counts.keys() | inputs.keys(), key=lambda t: (-counts[t], -inputs[t], t))
    # For tied scores prefer their original vocabulary index. Fill unused rows the same way.
    selected = set(STOPS)
    for token in ranking:
        if len(selected) == width: break
        selected.add(token)
    for token in range(VOCAB):
        if len(selected) == width: break
        selected.add(token)
    if len(selected) != width: raise ValueError("Invalid shortlist width")
    return sorted(selected)


def select(file, expected_rows=276):
    rows = read_jsonl(file)
    if len(rows) != expected_rows or len({r["prompt_id"] for r in rows}) != len(rows):
        raise ValueError("Incorrect calibration corpus size or duplicate IDs")
    label = lambda r: r["prompt_id"].split("/")[0]
    folds = {}
    for domain in sorted({label(r) for r in rows}):
        ds = sorted((r for r in rows if label(r)==domain),
                    key=lambda r: hashlib.sha256(("tinyml-draft-vocab-v1/"+r["prompt_id"]).encode()).digest())
        for i,r in enumerate(ds): folds[r["prompt_id"]] = i%5
    scores = {}
    chosen = None
    for width in WIDTHS:
        stats = {}
        for i in range(5):
            ids = set(make_ids([r for r in rows if folds[r["prompt_id"]]!=i],width))
            for r in rows:
                if folds[r["prompt_id"]]!=i: continue
                v = stats.setdefault(label(r),[0,0])
                v[0] += sum(t in ids for t in r["completion_ids"])
                v[1] += len(r["completion_ids"])
        scores[str(width)] = stats
        if chosen is None and all(h/n>=.985 for h,n in stats.values()): chosen=width
    if chosen is None and all(h/n>=.975 for h,n in stats.values()): chosen=width
    return dict(sequences=expected_rows,corpus_sha256=digest(file),folds=folds,scores=scores,selection=chosen,
                tokens=make_ids(rows,chosen) if chosen else [],eos=STOPS,
                rule="smallest width at least 98.5% on each held-out domain; accept largest at 97.5% on each")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--sequences",type=int,choices=(276,1043),default=276)
    args=parser.parse_args()
    result=select(args.corpus,args.sequences)
    write_json(args.output,result)
    print(json.dumps({"selected":result["selection"],"scores":result["scores"]}))
