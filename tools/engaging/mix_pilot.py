"""Compare q276 with equal-count math and code additions on one L40S before selecting a candidate."""

import argparse
import json
import os
from pathlib import Path
import sys

from steve.utils import read_jsonl, write_json
from tools.engaging.development import invoke, timed_case
from tools.engaging_bench import digest, identity
from tools.engaging_trace import collect
from tools.engaging_stats import comparison


def choose(comparisons, sizes):
    eligible = {}
    for label, out in comparisons.items():
        p = out["hier-exact"]
        speed = p["all"]["completion_time_speedup"]["estimate"]
        if speed >= 1.03 and all(
            p[g]["completion_time_speedup"]["estimate"] >= 0.95 for g in ("gsm8k", "humaneval")
        ):
            eligible[label] = speed
    if not eligible:
        return None
    top = max(eligible.values())
    near = [label for label, speed in eligible.items() if speed >= top / 1.01]
    return min(near, key=lambda k: (sizes[k], -eligible[k], k))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", nargs=2, metavar=("MODEL", "METHOD"))
    args = p.parse_args()
    state, out = args.state.resolve(), args.out.resolve()
    mix = state / "calibration-mix"
    lock = json.loads((state / "calibration-mix-lock.json").read_text())
    corpora = json.loads((mix / "corpora-ready.json").read_text())
    base = state / "q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt"
    replicas = {"q276": base, **{k: mix / "checkpoints" / k for k in lock["factors"]}}
    if args.worker:
        label, method = args.worker
        proof = json.loads((out / label / "gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"] != os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Allocation changed after smoke")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        dest = out / label / method
        if method == "trace":
            collect(replicas[label], dest, proof["gpu"])
        else:
            timed_case(replicas[label], dest, method, 0, proof["gpu"])
        return
    out.mkdir(parents=True)
    expected = {"q276": lock["parent"], **lock["factors"]}
    for label, replica in replicas.items():
        meta = json.loads((replica / "sglang_engine_prepare.json").read_text())
        if meta["calibration_prompt_ids"] != expected[label]:
            raise ValueError(f"Incorrect calibration material for {label}")
        if label != "q276" and meta["calibration_file_sha256"] != corpora[label]["sha256"]:
            raise ValueError(f"Corpus changed for {label}")
    labels = list(replicas)
    methods = ("hier-exact", "replica-dflash", "hier-relaxed", "trace")
    orders = {m: (labels[:: (-1 if i % 2 else 1)]) for i, m in enumerate(methods)}
    write_json(
        out / "design.json",
        dict(
            conditions=orders,
            input_lock=digest(state / "calibration-mix-lock.json"),
            script_sha256=digest(Path(__file__)),
            criterion="exact completion-time speedup >=1.03 overall and >=0.95 in each dataset; prefer smaller corpus within 1% of fastest",
        ),
    )
    for label, replica in replicas.items():
        folder = out / label
        folder.mkdir()
        invoke(
            ["tools.engaging_bench", "smoke", "--replica", str(replica), "--out", str(folder)],
            folder / "smoke.log",
        )
        proof = json.loads((folder / "gpu-smoke-passed.json").read_text())["identity"]
        if proof != identity(replica):
            raise ValueError(f"Allocation or checkpoint changed at {label}")
    records = {label: {} for label in labels}
    for method, order in orders.items():
        for label in order:
            dest = out / label / method
            dest.mkdir()
            invoke(
                [
                    "tools.engaging.mix_pilot",
                    "--state",
                    str(state),
                    "--out",
                    str(out),
                    "--worker",
                    label,
                    method,
                ],
                dest / "run.log",
            )
            active = any(
                " constructed over " in s and "(mode=hier)" in s
                for s in (dest / "run.log").read_text().splitlines()
            )
            if active != (method != "replica-dflash"):
                raise ValueError(f"Unexpected hierarchy activation for {label}/{method}")
            if method != "trace":
                records[label][method] = read_jsonl(dest / "method/records.jsonl")
    pairs = {
        l: {m: comparison(records["q276"][m], records[l][m]) for m in methods if m != "trace"}
        for l in labels
        if l != "q276"
    }
    sizes = {label: len(ids) for label, ids in expected.items()}
    write_json(
        out / "paired.json",
        dict(versus_q276=pairs, chosen_for_confirmation=choose(pairs, sizes), corpus_sizes=sizes),
    )


if __name__ == "__main__":
    main()
