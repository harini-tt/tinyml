"""Select the linear DLoop gate from two disjoint calibration runs only."""
import argparse
import math
from pathlib import Path

from .loop_analysis import select, write
from .loop_sweep import GATES, CAL_SHA, load, names
from .panels import digest, read


def panel(runs, card):
    root = runs / "calibration"
    info = load(root / "validated.json")
    flight = load(runs / "preflight.json")
    assert info["complete"] and info["stage"] == "calibration"
    assert info["args"]["card"] == card
    assert info["code"] == flight["code"] and info["gpu"] == flight["gpu"]
    assert [r["name"] for r in info["results"]] == names("calibration", card, None)
    data = {}
    for r in info["results"]:
        arm = root / r["name"]
        args = load(arm / "configuration.json")
        assert args["inputs"]["hashes"]["loopcal.jsonl"] == CAL_SHA
        assert args["args"]["panel"] == "loopcal" and args["args"]["no_loop_log"]
        assert args["args"]["loop_gate"] == GATES[r["name"]]
        assert not (arm / "loop.jsonl").exists()
        assert r["sha"] == digest(arm / "records.jsonl") == load(arm / "complete.json")["records_sha256"]
        records = read(arm / "records.jsonl")
        assert len(records) == r["records"] == 58
        assert all(0 < x["seconds"] < math.inf for x in records)
        data[r["name"]] = records
    return info, data


def combine(runs_a, runs_b):
    first, a = panel(runs_a, "a")
    second, b = panel(runs_b, "b")
    assert first["gpu"].split(",")[1] != second["gpu"].split(",")[1]
    assert first["code"] == second["code"]
    ids = [x["prompt_id"] for x in a["g050"]]
    assert len(set(ids)) == 58
    rows = []
    for k, gate in sorted(GATES.items(), key=lambda p: -p[1]):
        for records in (a[k], b[k]):
            assert [x["prompt_id"] for x in records] == ids
        ta, tb = (sum(x["seconds"] for x in records) for records in (a[k], b[k]))
        rows.append(dict(name=k, gate=gate, seconds_a=ta, seconds_b=tb, score=math.sqrt(ta*tb),
                         checks_a=sum(x["checks"] for x in a[k]), checks_b=sum(x["checks"] for x in b[k]),
                         tokens_a=sum(x["n"] for x in a[k]), tokens_b=sum(x["n"] for x in b[k])))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs_a", type=Path)
    ap.add_argument("runs_b", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not __debug__ or args.out.exists():
        raise RuntimeError("Use assertions and a fresh output file")
    rows = combine(args.runs_a, args.runs_b)
    choice = select(rows)
    write(args.out, rows)
    print(choice)
