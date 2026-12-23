"""Isolated paired timing of greedy versus sampled proposals inside STEVE.

A fixed replica and the same target verifier are used at each slack.
"""
import argparse
import json
import random
from pathlib import Path

from .panels import read


CONFIG = {
    "routeS": ("hier_d1","--route"),
    "routeD": ("direct_d1","--route"),
    "routeF": ("direct_d1","--route","--full-draft"),
    "point0": ("hier_d0","--short-buffer"),
    "inner0": ("hier_d0","--short-buffer","--full-draft"),
    "point1": ("hier_d1",),
    "inner1": ("hier_d1","--full-draft"),
}
PROBES = ("inner0","inner1","routeS","routeD","routeF")
STAGES = ("ismoke","ipilot","pairedinner")


def plan(args):
    if not args.dry and args.stage!="ismoke":
        pf=json.loads(Path("runs/preflight.json").read_text())
        for previous in STAGES[:STAGES.index(args.stage)]:
            v=json.loads(Path("runs",previous,"validated.json").read_text())
            assert v["code"]==pf["code"] and v["complete"] and v["stage"]==previous
            assert v["gpu"]==pf["gpu"] and v["args"]["model"]==args.model
            assert {x["name"] for x in v["results"]}==set(PROBES)
    smoke=args.stage=="ismoke"
    pilot=args.stage=="ipilot"
    names=list(PROBES) if (smoke or pilot) else list(CONFIG)
    random.Random(230019+args.seed).shuffle(names)
    if pilot and not args.dry:
        pool=read(args.inputs/"standard.jsonl")
        ids=[next(r["prompt_id"] for r in pool if r["dataset"]==ds)
             for ds in ("gsm8k","humaneval","mbpp","chat")]
        args.root.mkdir(parents=True,exist_ok=True)
        (args.root/"pilot.json").write_text(json.dumps(ids))
    out=[]
    for label in names:
        arm,*opts=CONFIG[label]
        cmd=["--out",str(args.root/label),"--arm",arm,"--inputs",str(args.inputs),
             "--panel","smoke" if smoke else "standard","--seed",str(args.seed),
             "--model",args.model,"--temp","1",*opts]
        if pilot:
            cmd+=["--ids",str(args.root/"pilot.json")]
        out.append((label,cmd))
    return out


def parse(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=STAGES)
    p.add_argument("--model",choices=("llama31_8b","qwen3_8b"),required=True)
    p.add_argument("--seed",type=int,choices=(17,43,109),default=43)
    p.add_argument("--inputs",type=Path,default=Path("acl-inputs"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry",action="store_true")
    p.set_defaults(only=None,gate=None)
    return p.parse_args(argv)


if __name__=="__main__":
    from .suite import main
    main(parse(),planner=plan)
