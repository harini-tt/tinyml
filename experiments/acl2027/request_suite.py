"""Seed-paired budget study. The GPU runs a finite, fail-closed list of arms."""
from pathlib import Path
import argparse, json, random
from .panels import read, write, digest

SPECS = {
    "bf16": ("bf16",),
    "direct0": ("direct_d0", "--stock"),
    "direct1": ("direct_d1",),
    "d4": ("direct_d1","--draft4"),
    "db": ("direct_d1","--budget","2"),
    "d4b": ("direct_d1","--budget","2","--draft4"),
    "s1": ("hier_d1",),
    "s0": ("hier_d0","--short-buffer"),
    "sb": ("hier_d1","--budget","2"),
    "sb05": ("hier_d1","--budget","0.5"),
    "sb5": ("hier_d1","--budget","5"),
    "replica": ("replica_dflash","--stock"),
    "shared": ("hier_d1","--kl"),
    "native": ("hier_d1","--kl","--native"),
    "directkl": ("direct_d1","--kl"),
    "d4kl": ("direct_d1","--kl","--draft4"),
    "screen0": ("hier_d0","--screen"),
    "screen1": ("hier_d1","--screen"),
    "dtest": ("direct_d1","--budget","0.0001","--draft4"),
    "stest": ("hier_d1","--budget","0.0001"),
}
KL = ("shared", "native", "directkl", "d4kl")


def request_plan(args):
    smoke = args.stage == "smoke"
    model = args.model
    assert args.stage in ("smoke","pilot","main","diagnostic","screen","sensitivity")
    if smoke:
        seq = ["bf16","stest","dtest","direct1","s1","replica","shared","d4kl","native"]
    elif args.stage == "pilot":
        seq = ["sb","db","d4"]
    elif args.stage == "main":
        seq = ["sb","s1","db","d4","direct1","direct0","replica"]
        if model == "llama31_8b":
            seq.extend(["bf16","s0"])
        random.Random(args.seed + 1223).shuffle(seq)
    elif args.stage == "diagnostic":
        seq = list(KL)
    elif args.stage == "sensitivity":
        seq = ["sb05", "sb5", "d4b"]
    else:
        seq = ["screen0","screen1"]
    if args.include:
        assert set(args.include.split(",")) <= set(seq)
        seq = args.include.split(",")
    if not smoke and not args.dry:
        gate = json.loads((args.smoke / "validated.json").read_text())
        preflight = json.loads(Path("runs/preflight.json").read_text())
        assert gate["gpu"] == preflight["gpu"] and gate["code"] == preflight["code"]
        assert gate["stage"] == "smoke" and gate["complete"]
        assert gate["args"]["model"] == model
        names = {r["name"] for r in gate["results"]}
        assert {"stest","dtest","bf16","shared","d4kl"} <= names
        if args.stage != "pilot":
            test = json.loads((args.pilot / "validated.json").read_text())
            assert test["stage"] == "pilot" and test["complete"]
            assert test["gpu"] == gate["gpu"] and test["code"] == gate["code"]
            assert {"sb","db","d4"} <= {r["name"] for r in test["results"]}

    pilot = args.stage == "pilot"
    if pilot and not args.dry:
        pool = read(args.inputs/"standard.jsonl")
        ids = [next(x["prompt_id"] for x in pool if x["dataset"]==k)
               for k in ("gsm8k","humaneval","mbpp","chat")]
        args.root.mkdir(parents=True,exist_ok=True)
        (args.root/"pilot.json").write_text(json.dumps(ids))
    plans = []
    for key in seq:
        arm, *opts = SPECS[key]
        cmd = ["--out", str(args.root/key), "--arm", arm, "--inputs",str(args.inputs),
               "--panel", "smoke" if smoke else "standard","--seed",str(args.seed),
               "--model",model,"--temp","0" if key in KL or key.startswith("screen") else "1", *opts]
        if key in KL:
            source = (args.root/"bf16/records.jsonl" if smoke else args.teacher)
            assert source
            cmd += ["--teacher",str(source)]
        if pilot:
            cmd += ["--ids",str(args.root/"pilot.json")]
        plans.append((key,cmd))
    return plans


def parse(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("smoke","pilot","main","diagnostic","sensitivity","screen"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--model",choices=("qwen3_8b","llama31_8b"),required=True)
    p.add_argument("--inputs",type=Path,default=Path("acl-inputs"))
    p.add_argument("--smoke",type=Path,default=Path("runs/smoke"))
    p.add_argument("--pilot",type=Path,default=Path("runs/pilot"))
    p.add_argument("--include")
    p.add_argument("--teacher",type=Path)
    p.add_argument("--seed",type=int,default=17,choices=(17,43,109))
    p.add_argument("--dry",action="store_true")
    p.set_defaults(only=None,gate=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    from .suite import main
    main(parse(), planner=request_plan)
