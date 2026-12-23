"""One-reference-token-at-a-time replay of the full-distribution direct proposal."""
from pathlib import Path
import argparse
import json
from .panels import read


def plan(a):
    smoke=a.stage=="msmoke"
    pilot=a.stage=="mpilot"
    if not smoke and not a.dry:
        pf=json.loads(Path("runs/preflight.json").read_text())
        for phase in ("msmoke",) if pilot else ("msmoke","mpilot"):
            v=json.loads((a.root.parent/phase/"validated.json").read_text())
            assert v["complete"] and v["stage"]==phase and v["args"]["model"]==a.model
            assert v["code"]==pf["code"] and v["gpu"]==pf["gpu"]
            assert [r["name"] for r in v["results"]]==["marginal"]
            assert v["results"][0]["records"]==(12 if phase=="msmoke" else 4)
    if pilot and not a.dry:
        pool=read(a.inputs/"standard.jsonl")
        ids=[next(r["prompt_id"] for r in pool if r["dataset"]==d) for d in ("gsm8k","humaneval","mbpp","chat")]
        a.root.mkdir(exist_ok=True,parents=True)
        (a.root/"pilot.json").write_text(json.dumps(ids))
    cmd=["--model",a.model,"--panel","smoke" if smoke else "standard","--inputs",str(a.inputs),
         "--out",str(a.root/"marginal"),"--arm","direct_d1","--temp","0","--marginal",
         "--kl","--teacher",str(a.teacher),"--seed",str(a.seed)]
    if pilot:cmd+=["--ids",str(a.root/"pilot.json")]
    return [("marginal",cmd)]


def parse(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("msmoke","mpilot","marginal"))
    ap.add_argument("--inputs",type=Path,default=Path("acl-inputs"))
    ap.add_argument("--teacher",type=Path,required=True)
    ap.add_argument("--model",choices=("qwen3_8b","llama31_8b"),required=True)
    ap.add_argument("--seed",type=int,required=True,choices=(17,43,109))
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--dry",action="store_true")
    ap.set_defaults(only=None,gate=None)
    return ap.parse_args(argv)


if __name__=="__main__":
    from .suite import main
    main(parse(),planner=plan)
