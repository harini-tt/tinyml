"""Qwen diagnostic only. Reuse the complete token IDs from the frozen additional panel."""
from pathlib import Path
import argparse
import json
from .panels import digest, read
from .transfer_panel import HELD, SEED


def plan(a):
    pilot = a.stage == "waterpilot"
    assert pilot or a.stage == "water"
    block = a.source / ("hpilot" if pilot else "htime")
    teacher = block / "bf16" / "records.jsonl"
    shared = (block if pilot else a.source / "hkl") / "shared"
    assert digest(teacher) == json.loads((teacher.parent/"complete.json").read_text())["records_sha256"]
    assert len(read(teacher)) == (3 if pilot else 336)
    assert digest(shared/"records.jsonl") == json.loads((shared/"complete.json").read_text())["records_sha256"]
    if not a.dry:
        pf = json.loads(Path("runs/preflight.json").read_text())
        orig = json.loads((a.source/"preflight.json").read_text())
        assert pf["inputs"]["heldout"] == HELD
        for key in ("gpu","inputs","packages","weights","model","sglang"):
            assert pf[key] == orig[key]
        if not pilot:
            gate = json.loads(Path("runs/waterpilot/validated.json").read_text())
            assert gate["code"] == pf["code"] and gate["gpu"] == pf["gpu"] and gate["complete"]
            assert gate["stage"] == "waterpilot" and gate["results"][0]["records"] == 3
    return [("compare",["--arm","hier_d1","--model","qwen3_8b","--temp","0","--kl",
                        "--minimum-kl","--teacher",str(teacher),"--seed",str(SEED),
                        "--panel","hpilot" if pilot else "heldout","--inputs",str(a.inputs),
                        "--out",str(a.root/"compare")])]


if __name__ == "__main__":
    from .suite import main
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["waterpilot","water"])
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--inputs", default=Path("acl-inputs"), type=Path)
    ap.add_argument("--dry", action="store_true")
    ap.set_defaults(only=None, gate=None)
    a = ap.parse_args()
    a.root = Path("runs") / a.stage
    main(a, plan)
