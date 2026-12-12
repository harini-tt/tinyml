"""Replay previously generated exact and relaxed direct DFlash smoke records."""

import os
from pathlib import Path
import sys
from steve.utils import read_jsonl, write_json
from tools.engaging_bench import panel, check_records, configuration, oracle_check
from sglang_engine.runtime import sglang_runtime


def main():
    dest = Path(sys.argv[1])
    ps = {r["prompt_id"]: r for r in panel("smoke")}
    rows = {}
    for method in ("dflash", "dflash-relaxed"):
        rows[method] = read_jsonl(dest / method / "records.jsonl")
        check_records(rows[method], list(ps))
        assert sum(r["counters"].get("bf16_verification_proposed", 0) for r in rows[method]) > 0
        activation = [
            line
            for line in (dest / (method + ".log")).read_text().splitlines()
            if " constructed over " in line and "tinyml_sglang:" in line
        ]
        assert (
            not activation
            if method == "dflash"
            else any("(mode=relaxed)" in line for line in activation)
        )
    study, trial = configuration("bf16", "smoke", None, "L40S", dest)
    rt = sglang_runtime(trial.experiment, study)
    try:
        proof = oracle_check(rows, rt, ps)
    finally:
        rt.close()
    write_json(
        dest / "passed.json",
        dict(replay_job=os.environ["SLURM_JOB_ID"], generation_directory=dest.name, bf16_replay=proof),
    )
    print(proof)


if __name__ == "__main__":
    main()
