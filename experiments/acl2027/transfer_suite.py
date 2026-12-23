"""Independent 336-prompt test. Pilot, timing and scoring use separate servers."""
import argparse
import json
from pathlib import Path
import random
from .transfer_panel import SEED, HELD
from .request_suite import SPECS
from .challenge_suite import CONFIG
from .inner_suite import CONFIG as INNER
from .panels import digest


TIMED=("bf16","replica","direct0","direct1","fd0","fd1","s1","inner1")
REPLAY=("shared","directkl","native")
CONTROLS=("adapt","fdb","dbfast","sg","dg")
SUPPORT=(*TIMED,*REPLAY,"marginal",*CONTROLS)
ARMS={**SPECS,**CONFIG,**INNER,"marginal":("direct_d1","--kl","--marginal")}
STAGES=("hsmoke","hpilot","htime","hkl","hmarginal","hcontrol")


def names(stage):
    if stage=="hsmoke":
        return ("s1","direct1","fd1","inner1","replica")
    if stage=="hpilot":
        return SUPPORT
    if stage=="hkl":
        return REPLAY
    if stage=="hmarginal":
        return ("marginal",)
    if stage in ("htime","hcontrol"):
        trials=list(TIMED if stage=="htime" else CONTROLS)
        random.Random(20261223+SEED).shuffle(trials)
        return tuple(trials)
    raise ValueError(stage)


def panel(stage):
    return {"hsmoke":"smoke","hpilot":"hpilot"}.get(stage,"heldout")


def plan(a):
    stage=a.stage
    if not a.dry:
        pf=json.loads(Path("runs/preflight.json").read_text())
        assert pf["inputs"]["heldout"]==HELD and a.seed==SEED
        for prior in STAGES[:STAGES.index(stage)]:
            if prior in ("hmarginal","hcontrol"):continue
            v=json.loads(Path("runs",prior,"validated.json").read_text())
            assert v["complete"] and v["code"]==pf["code"] and v["gpu"]==pf["gpu"]
            assert v["stage"]==prior and v["args"]["model"]==a.model and v["args"]["seed"]==SEED
            assert tuple(x["name"] for x in v["results"])==names(prior)
    jobs=[]
    for tag in names(stage):
        arm,*opts=ARMS[tag]
        diag=tag in (*REPLAY,"marginal")
        cmd=["--out",str(a.root/tag),"--arm",arm,"--inputs",str(a.inputs),
             "--panel",panel(stage),"--seed",str(SEED),"--model",a.model,
             "--temp","0" if diag else "1",*opts]
        if diag:
            ref=(a.root if stage=="hpilot" else Path("runs/htime"))/"bf16/records.jsonl"
            if not a.dry and stage!="hpilot":
                assert digest(ref)==json.loads((ref.parent/"complete.json").read_text())["records_sha256"]
            cmd+=["--teacher",str(ref)]
        jobs.append((tag,cmd))
    return jobs


def parse(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=STAGES)
    p.add_argument("--model",choices=("llama31_8b","qwen3_8b"),required=True)
    p.add_argument("--inputs",type=Path,default=Path("acl-inputs"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry",action="store_true")
    p.set_defaults(only=None,gate=None,seed=SEED)
    return p.parse_args(argv)


if __name__=="__main__":
    from .suite import main
    main(parse(),planner=plan)
