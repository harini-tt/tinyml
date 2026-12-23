"""Teacher-force the actual decoder outputs before reporting reverse KL."""
from pathlib import Path
import argparse
import json
from .panels import read

TAGS={"rp":("hier_d1","bf16",True),"rr":("hier_d1","replica",True),
      "ss":("hier_d1","s1",False),"dd":("direct_d1","direct1",False)}


def plan(a):
    smoke=a.stage=="rsmoke"
    pilot=a.stage=="rpilot"
    if not smoke and not a.dry:
        pf=json.loads(Path("runs/preflight.json").read_text())
        for phase in ("rsmoke",) if pilot else ("rsmoke","rpilot"):
            v=json.loads((a.root.parent/phase/"validated.json").read_text())
            assert v["complete"] and v["stage"]==phase and v["args"]["model"]==a.model
            assert v["code"]==pf["code"] and v["gpu"]==pf["gpu"]
            assert [r["name"] for r in v["results"]]==(["rr","ss","dd"] if phase=="rsmoke" else list(TAGS))
            assert all(r["records"]==(12 if phase=="rsmoke" else 4) for r in v["results"])
    if pilot and not a.dry:
        pool=read(a.inputs/"standard.jsonl")
        ids=[next(r["prompt_id"] for r in pool if r["dataset"]==d) for d in ("gsm8k","humaneval","mbpp","chat")]
        a.root.mkdir(exist_ok=True,parents=True)
        (a.root/"pilot.json").write_text(json.dumps(ids))
    jobs=[]
    for tag,(arm,source,native) in TAGS.items():
        if smoke and tag=="rp":continue
        teacher=a.teacher if smoke or tag=="rp" else a.timed/source/"records.jsonl"
        cmd=["--model",a.model,"--panel","smoke" if smoke else "standard","--inputs",str(a.inputs),
             "--out",str(a.root/tag),"--arm",arm,"--temp","0","--duplex","--kl",
             "--teacher",str(teacher),"--seed",str(a.seed)]
        if native:cmd.append("--native")
        if pilot:cmd+=["--ids",str(a.root/"pilot.json")]
        jobs.append((tag,cmd))
    return jobs


def parse(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("rsmoke","rpilot","duplex"))
    ap.add_argument("--inputs",type=Path,default=Path("acl-inputs"))
    ap.add_argument("--teacher",type=Path,required=True)
    ap.add_argument("--timed",type=Path,required=True)
    ap.add_argument("--model",choices=("qwen3_8b","llama31_8b"),required=True)
    ap.add_argument("--seed",type=int,required=True,choices=(17,43,109))
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--dry",action="store_true")
    ap.set_defaults(only=None,gate=None)
    return ap.parse_args(argv)


if __name__=="__main__":
    from .suite import main
    main(parse(),planner=plan)
