"""Finite matched DLoop study. Run from the staged repository, one phase per invocation."""
import argparse
import json
from pathlib import Path

from . import suite
from .panels import digest, read

GATES = {"g050": -0.5, "g200": -2., "g025": -0.25, "g400": -4., "g075": -0.75, "g100": -1.}
SILENT = set(GATES)
DEFAULT = "g050"
CAL_SHA = "cbf1215722752f23bb3cbcbab10f289ce7df4ecd18fcc0d39fe7ddbb8045f88d"
STD_SHA = "c6c453380356a2e3af56af6f93577f77fd4fd6110744dec106cc061d3a74404a"


def names(stage, card, chosen):
    if stage == "dsmoke17":
        return ["forced", "closed", "one", "exact", "g050", "logged"]
    if stage == "dpilot17":
        return ["dloop", "g050", "loose", "g400", "exact"]
    if stage == "calibration":
        plan = list(GATES)
    elif stage == "evaluation":
        assert chosen in GATES
        plan = ["g050", "logged", "exact", "one"]
        if chosen != DEFAULT:
            plan.insert(2, chosen)
    else:
        raise ValueError(stage)
    return plan if card == "a" else plan[::-1]


def plan(a):
    panel = {"dsmoke17":"smoke", "calibration":"loopcal"}.get(a.stage, "standard")
    arms = []
    for name in names(a.stage, a.card, a.chosen):
        cmd = ["--out", str(a.root/name), "--panel", panel, "--arm",
               "hier_d0" if name == "exact" else "direct_d0", "--temp", "0", "--seed", "17"]
        if name != "exact":
            gate = dict(GATES, forced=-1000., closed=0., one=1., dloop=-.5, logged=-.5, loose=-4.)[name]
            cmd += ["--loop-gate", str(gate)]
            if name in SILENT:
                cmd += ["--no-loop-log"]
        if a.stage == "dpilot17":
            cmd += ["--ids", "experiments/acl2027/compare_ids.json"]
        arms.append((name, cmd))
    return arms


def load(f):
    return json.loads(Path(f).read_text())


def check_stage(root, card):
    report = load(root / "validated.json")
    flight = load("runs/preflight.json")
    assert report["stage"] == root.name and report["complete"]
    assert report["args"]["card"] == card
    assert report["code"] == flight["code"] and report["gpu"] == flight["gpu"]
    for result in report["results"]:
        assert result["sha"] == digest(root / result["name"] / "records.jsonl")
    return report


def paired(root, left, right):
    def decoded(arm):
        return [(r["prompt_id"], r["token_ids"], r["checks"]) for r in read(root/arm/"records.jsonl")]
    a, b = decoded(left), decoded(right)
    assert a and a == b, (left, right, sum(x != y for x, y in zip(a,b)))
    print("Matched tokens and checks", left, right, len(a), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("dsmoke17", "dpilot17", "calibration", "evaluation"))
    ap.add_argument("--card", choices=("a","b"), required=True)
    ap.add_argument("--chosen", choices=GATES)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    assert __debug__ and (a.chosen is None) == (a.stage != "evaluation")
    a.root = Path("runs") / a.stage
    a.only = None
    std, cal = [Path("acl-inputs") / (p+".jsonl") for p in ("standard", "loopcal")]
    assert digest(cal) == CAL_SHA and digest(std) == STD_SHA
    assert len(read(cal)) == 58 and len(read(std)) == 464
    for key in ("prompt_id", "input_ids"):
        assert {str(x[key]) for x in read(cal)}.isdisjoint(str(x[key]) for x in read(std))
    if not a.dry:
        assert load("runs/loop.json")["code"] == load("runs/preflight.json")["code"]
        for stage in ("dsmoke17", "dpilot17", "calibration", "evaluation"):
            if stage == a.stage:
                break
            prev = Path("runs") / stage
            check_stage(prev, a.card)
            if stage == "dsmoke17":
                paired(prev, "closed", "one")
                paired(prev, "logged", DEFAULT)
                assert load("runs/reference-ok.json")["code"] == load("runs/loop.json")["code"]
            elif stage == "dpilot17":
                paired(prev, "dloop", DEFAULT)
                paired(prev, "loose", "g400")
                ref = load("runs/reference-pilot-summary.json")
                assert ref["rounds"] > 0 and ref["equal"] == ref["gates"]
                assert ref["same_length"] == ref["rounds"] and ref["matches"] >= .93*ref["proposed"]
    suite.main(a, planner=plan)
    if not a.dry:
        check_stage(a.root, a.card)
        if a.stage == "dsmoke17":
            paired(a.root,"closed","one")
            paired(a.root,"logged", DEFAULT)
        if a.stage == "dpilot17":
            paired(a.root,"dloop",DEFAULT)
            paired(a.root,"loose","g400")
        if a.stage == "evaluation":
            paired(a.root,"logged",DEFAULT)


if __name__ == "__main__":
    main()
