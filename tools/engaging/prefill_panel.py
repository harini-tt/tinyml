"""Confirm shared BF16 prompt KV on real short tasks, with matched quality and verifier controls."""
import argparse
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from tools.engaging.development import invoke
from tools.engaging_bench import check_records, digest, identity, panel
from tools.engaging_stats import comparison

METHODS = {"seeded": "hier-exact", "dflash": "dflash", "ordinary": "hier-exact", "bf16": "bf16"}
PAIRS = (("seeded","ordinary"), ("seeded","dflash"), ("ordinary","dflash"), ("seeded","bf16"),
         ("ordinary","bf16"), ("dflash","bf16"))


def qualifies(pilot):
    if set(pilot) != {"forward", "reverse"}:
        raise ValueError("Both counterbalanced prefill runs must be present")
    for order in pilot.values():
        for key, minimum in (("4096-cold",1.10), ("natural-cold",.95), ("natural-primed",.95)):
            if order[key]["seeded_vs_ordinary"]["completion"]["all"]["completion_time_speedup"]["estimate"] < minimum:
                return False
    return True


def analyze(tables):
    ids = [p["prompt_id"] for p in panel("confirmation")]
    for rows in tables.values():
        check_records(rows, ids)
        if [r["prompt_id"] for r in rows] != ids:
            raise ValueError("Mismatched task order")
    results = {}
    for a,b in PAIRS:
        x,y=tables[a],tables[b]
        results[a+"_vs_"+b] = dict(pairs=comparison(y,x),
            same_sequences=sum(r["token_ids"] == s["token_ids"] for r,s in zip(x,y,strict=True)),
            first_token_speedup=sum(r["ttft_s"] for r in y)/sum(r["ttft_s"] for r in x))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replica",type=Path)
    p.add_argument("--pilot",type=Path)
    p.add_argument("--grade",type=Path)
    args=p.parse_args()
    out=args.out.resolve()
    files={label:out/label/"records.jsonl" for label in METHODS}
    if args.grade:
        from tools.engaging_grade import publish_grades
        publish_grades(args.grade.resolve(strict=True),out,"confirmation",files,analyze)
        return
    if not qualifies(json.loads(args.pilot.read_text())):
        raise ValueError("Shared prefill development gate did not pass")
    out.mkdir(parents=True)
    write_json(out/"design.json",dict(pilot_sha256=digest(args.pilot),methods=METHODS,order=list(METHODS),
        manifest_ids=[r["prompt_id"] for r in panel("confirmation")],script_sha256=digest(Path(__file__))))
    os.environ.pop("TINYML_PREFILL_STUDY_ARM", None)
    initial=identity(args.replica)
    for arm in ("ordinary","seeded"):
        os.environ["TINYML_PREFILL_STUDY_ARM"]="seeded-checked" if arm=="seeded" else arm
        dest=out/("smoke-"+arm)
        dest.mkdir()
        invoke(["tools.engaging_bench","smoke","--replica",str(args.replica),"--out",str(dest)],dest/"gate.log")
        proof=json.loads((dest/"gpu-smoke-passed.json").read_text())
        if proof["identity"]!=dict(initial,prefill_study_arm=os.environ["TINYML_PREFILL_STUDY_ARM"]) or not proof["trace"]["hier-exact"]["continued_after_rejection"]:
            raise ValueError("Decoder provenance or rollback guard failed")
        log=(dest/"smoke/hier-exact.log").read_text()
        if ("verified copies=True" in log)!=(arm=="seeded"):
            raise ValueError("Checked BF16 prompt KV path differs")
    write_json(out/"identity.json",initial)
    for label,method in METHODS.items():
        arm="seeded" if label=="seeded" else "ordinary"
        os.environ["TINYML_PREFILL_STUDY_ARM"]=arm
        dest=out/("launch-"+label)
        dest.mkdir()
        invoke(["tools.engaging_bench","one","--stage","confirmation","--method",method,"--replica",
                str(args.replica),"--gpu",initial["gpu"],"--out",str(dest)],dest/"run.log")
        folder=dest/method
        folder.rename(out/label)
        log=(dest/"run.log").read_text()
        if ("verified copies=False" in log)!=(arm=="seeded") or "verified copies=True" in log:
            raise ValueError("Timed prefill path differs")
        rows=read_jsonl(files[label])
        for r in rows:
            if r["ttft_source"]!="server_first_token_latency" or not 0<r["ttft_s"]<=r["latency_s"]+.01:
                raise ValueError("Missing native first-token measurement")
            if method=="hier-exact":
                env=r["backend"]["servers"]["inner"]["env"]
                if env.get("TINYML_HIER_SHARED_PREFILL")!=str(int(arm=="seeded")) or env.get("TINYML_HIER_CHECK_PREFILL_KV")!="0":
                    raise ValueError("Wrong recorded prefill settings")
    write_json(out/"paired.json",analyze({k:read_jsonl(f) for k,f in files.items()}))


if __name__=="__main__":
    main()
