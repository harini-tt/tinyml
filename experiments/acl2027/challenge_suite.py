"""Follow-up controls. One GPU, one frozen build, explicit release after each gate."""
from pathlib import Path
import argparse
import json
import random

from .panels import read

CAP = ("--budget","2","--shortcut")
TEST = ("--budget","0.0001","--shortcut")
CONFIG = {
    "sg": ("hier_d1","--adaptive","--prefix-bound","2"),
    "dg": ("direct_d1","--prefix-bound","2"),
    "sgt": ("hier_d1","--adaptive","--prefix-bound","1.0001"),
    "dgt": ("direct_d1","--prefix-bound","1.0001"),
    "slog": ("hier_d1","--kl","--score-replay"),
    "dlog": ("direct_d1","--kl","--score-replay"),
    "s0": ("hier_d0","--short-buffer"),
    "fd0": ("direct_d0","--full-draft"),
    "fd1": ("direct_d1","--full-draft"),
    "fdb": ("direct_d1","--full-draft",*CAP),
    "dbfast": ("direct_d1",*CAP),
    "s64": ("hier_d1",*CAP),
    "s32": ("hier_d1","--short-buffer",*CAP),
    "adapt": ("hier_d1","--adaptive",*CAP),
    "fdt": ("direct_d1","--full-draft",*TEST),
    "dbt": ("direct_d1",*TEST),
    "at": ("hier_d1","--adaptive",*TEST),
    "st": ("hier_d1","--short-buffer",*TEST),
    "screen0": ("hier_d0","--screen"),
    "screen1": ("hier_d1","--screen"),
}
RUN = ("fd0","fd1","fdb","dbfast","s64","s32","adapt","sg","dg")
PROBE = ("screen0","screen1")
LOG = ("slog","dlog")


def expected(group, model):
    screen = PROBE if model=="llama31_8b" else ()
    exact = ("s0",) if model=="qwen3_8b" else ()
    if group=="xsmoke":
        return ("fd0","fdt","at","dbt","st","fd1","sgt","dgt",*LOG,*screen,*exact)
    if group=="xpilot":
        return ("fdb","adapt","s64","dbfast","sg","dg",*LOG,*screen,*exact)
    if group=="pathkl":
        return LOG
    if group=="challenge":
        return (*RUN,*exact)
    if group=="paired":
        if not screen:
            raise ValueError("Use the earlier Qwen screen data")
        return screen
    raise ValueError(group)


def gate(args):
    if args.stage=="xsmoke" or args.dry:
        return
    pf=json.loads(Path("runs/preflight.json").read_text())
    for previous in ("xsmoke","xpilot"):
        if previous==args.stage:
            return
        st = json.loads(Path("runs",previous,"validated.json").read_text())
        assert st["gpu"]==pf["gpu"] and st["code"]==pf["code"]
        assert st["stage"]==previous and st["complete"] and st["args"]["model"]==args.model
        assert [row["name"] for row in st["results"]]==list(expected(previous,args.model))


def plan(args):
    gate(args)
    seq=list(expected(args.stage,args.model))
    if args.stage=="challenge":
        if args.include:
            requested=args.include.split(",")
            assert len(set(requested))==len(requested) and set(requested)<=set(seq)
            seq=requested
        random.Random(args.seed+23122026).shuffle(seq)
    else:
        assert args.include is None
    if args.stage=="xpilot" and not args.dry:
        pool=read(args.inputs/"standard.jsonl")
        ids=[next(r["prompt_id"] for r in pool if r["dataset"]==ds)
             for ds in ("gsm8k","humaneval","mbpp","chat")]
        args.root.mkdir(parents=True,exist_ok=True)
        (args.root/"pilot.json").write_text(json.dumps(ids))
    jobs=[]
    for label in seq:
        arm,*opt=CONFIG[label]
        cmd=["--out",str(args.root/label),"--arm",arm,"--inputs",str(args.inputs),
             "--panel","smoke" if args.stage=="xsmoke" else "standard",
             "--seed",str(args.seed),"--model",args.model,
             "--temp","0" if label in PROBE+LOG else "1",*opt]
        if label in LOG:
            if not (args.teacher or args.dry):
                raise ValueError("missing reference samples")
            cmd+=["--teacher",str(args.teacher or "test_ref.jsonl")]
        if args.stage=="xpilot":
            cmd+=["--ids",str(args.root/"pilot.json")]
        jobs.append((label,cmd))
    return jobs


def parse(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("xsmoke","xpilot","challenge","paired","pathkl"))
    p.add_argument("--model",choices=("llama31_8b","qwen3_8b"),required=True)
    p.add_argument("--seed",type=int,choices=(17,43,109),default=17)
    p.add_argument("--include")
    p.add_argument("--teacher",type=Path)
    p.add_argument("--inputs",type=Path,default=Path("acl-inputs"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry",action="store_true")
    p.set_defaults(only=None,gate=None)
    return p.parse_args(argv)


if __name__=="__main__":
    from .suite import main
    main(parse(),planner=plan)
