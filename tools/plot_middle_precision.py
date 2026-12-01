"""Build the item 8 poster table from the verified L40S precision measurement."""
import csv
import json
import math
from pathlib import Path

from poster.middle_precision.plot import draw


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/engaging/a6000-replica-study/measurements/l40s-8b-middle-fp8.json"
DEST = ROOT / "poster/middle_precision"
FORMATS = {"int4": "INT4", "nvfp4": "NVFP4", "int8": "INT8", "fp8": "FP8"}


def extract(result):
    if (result["job"] != "31002730" or result["gpu"] != "NVIDIA L40S"
            or result["model"] != "qwen3_8b" or result["suite"] != "middle-fp8"
            or result["rejected_arms"]):
        raise ValueError("Expected the complete four-format L40S allocation")
    arms = result["arms"]
    for key, label in FORMATS.items():
        for delta, width in [(0, 48), (1, 64)]:
            name = f"{key}-{delta}"
            arm = arms[name]
            direct_name = f"direct-{delta}"
            direct = arms[direct_name]
            p = arm["policy"]
            if (p["mode"] != "hier" or p["width"] != width or p["delta"] != delta
                    or p["precision"] != {"replica": key, "head": "bf16", "target": "bf16"}
                    or direct["policy"]["delta"] != delta
                    or direct["policy"]["precision"] != {"head": "bf16", "target": "bf16"}):
                raise ValueError(f"Precision or direct control differs for {name}")
            s = arm["stats"]["gsm8k"]
            baseline = direct["stats"]["gsm8k"]
            profile = arm["trace"]["precision_profile"]
            checks = arm["trace"]["metrics"]["gsm8k"]
            pair = result["paired"][f"{name}_vs_{direct_name}"]["gsm8k"]
            if (s != arm["stats"]["all"] or baseline != direct["stats"]["all"]
                    or {s["prompts"], baseline["prompts"], checks["identical_to_timed"], pair["pairs"]} != {128}
                    or checks["proposed"] != profile["proposed"]):
                raise ValueError(f"Incomplete GSM8K timing or trace coverage for {name}")
            speed = pair["completion_time_speedup"]
            lo, hi = speed["paired_95pct"]
            rate = s["tokens_per_s"]
            agreement = profile["bf16_argmax_agreement"]
            if (not lo <= speed["estimate"] <= hi
                    or not math.isclose(speed["estimate"], baseline["seconds"] / s["seconds"])
                    or not math.isclose(rate, s["tokens"] / s["seconds"])
                    or not math.isclose(agreement, profile["matches"] / profile["proposed"])):
                raise ValueError(f"Inconsistent derived quantities in {name}")
            yield dict(middle_format=label, policy="Relaxed" if delta else "Exact", delta=delta,
                       buffer_tokens=width, benchmark="GSM8K", prompts=s["prompts"],
                       job=result["job"], arm=name, direct_arm=direct_name, direct_tps=baseline["tokens_per_s"],
                       throughput_tps=rate, speedup_matched_direct=speed["estimate"],
                       speedup_lo=lo, speedup_hi=hi, inner_round_ms=profile["replica_round"]["mean_ms"],
                       bf16_argmax_agreement_pct=100 * agreement, argmax_matches=profile["matches"],
                       proposed_tokens=profile["proposed"], traced_matches=checks["identical_to_timed"])


if __name__ == "__main__":
    rows = list(extract(json.loads(SOURCE.read_text())))
    table = DEST / "data/table_middle_precision.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Job {rows[0]['job']}, {len(rows)} hierarchy configurations -> {table}")
    draw(table.parent, DEST)
