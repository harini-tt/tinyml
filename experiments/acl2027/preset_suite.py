"""Robustness to lower-temperature sampling with model-specific truncation."""
from pathlib import Path
import argparse
import json
import random
from .panels import read
from .request_suite import SPECS
from tinyml_sglang.presets import PROFILES


ARMS = ("s1","direct1","direct0","replica","bf16")


def preset_plan(a):
    smoke = a.stage=="nsmoke"
    pilot = a.stage=="npilot"
    assert a.seed == (17 if (smoke or pilot) else 43)
    if not smoke and not a.dry:
        pf=json.loads(Path("runs/preflight.json").read_text())
        for phase in ("nsmoke",) if pilot else ("nsmoke","npilot"):
            evidence=json.loads((a.root.parent/phase/"validated.json").read_text())
            assert evidence["complete"] and evidence["stage"]==phase and evidence["args"]["model"]==a.model
            assert evidence["code"]==pf["code"] and evidence["gpu"]==pf["gpu"]
            assert {r["name"] for r in evidence["results"]}==set(ARMS)
            assert all(r["records"]==(12 if phase=="nsmoke" else 4) for r in evidence["results"])
    if pilot and not a.dry:
        pool=read(a.inputs/"standard.jsonl")
        ids=[next(r["prompt_id"] for r in pool if r["dataset"]==d) for d in ("gsm8k","humaneval","mbpp","chat")]
        a.root.mkdir(exist_ok=True,parents=True)
        (a.root/"pilot.json").write_text(json.dumps(ids))
    names=list(ARMS)
    if a.stage=="preset":
        random.Random(a.seed+80).shuffle(names)
    plans=[]
    for name in names:
        arm,*args=SPECS[name]
        cmd=["--model",a.model,"--panel","smoke" if smoke else "standard","--inputs",str(a.inputs),
             "--out",str(a.root/name),"--arm",arm,"--temp",str(PROFILES[a.model][0]),
             "--standard-filter","--seed",str(a.seed),*args]
        if pilot:cmd+=["--ids",str(a.root/"pilot.json")]
        plans.append((name,cmd))
    return plans


def parse(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("nsmoke","npilot","preset"))
    ap.add_argument("--inputs",type=Path,default=Path("acl-inputs"))
    ap.add_argument("--model",choices=tuple(PROFILES),required=True)
    ap.add_argument("--seed",type=int,required=True,choices=(17,43))
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--dry",action="store_true")
    ap.set_defaults(only=None,gate=None)
    return ap.parse_args(argv)


if __name__=="__main__":
    from .suite import main
    main(parse(),planner=preset_plan)
