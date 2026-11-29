"""Reconstruct the matched batch-size figure from native groups and lane traces."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from data import read_jsonl
from tools.engaging.batched_hierarchy import replay_lanes
from tools.engaging_bench import check_records, digest


def read(file):
    return json.loads(file.read_text())


def analyze(folder):
    design = read(folder / "design.json")
    ids = design["confirmation_ids"]
    receipt = read(folder / "lanes-smoke.json")
    identity = read(folder / "gpu-smoke-passed.json")["identity"]
    result = read(folder / "summary.json")
    sizes = result["sizes"]
    common = max(sizes)
    if (
        identity["gpu"] != "NVIDIA RTX A6000"
        or sizes != [1, 2, 4, 8]
        or len(ids) != len(set(ids))
        or len(ids) % common
    ):
        raise ValueError("Unexpected batch grid, workload or hardware")
    outputs = {}
    for size in sizes:
        candidate = f"r3-hier-{size}"
        traced = folder / "guard-traced" / candidate
        guard = replay_lanes(
            read_jsonl(traced / "records.jsonl"),
            read_jsonl(traced / "cycles.jsonl"),
            size,
        )
        if guard != receipt["traces"][candidate]:
            raise ValueError("Native lane count or state did not reproduce")
        times, hashes, orders, counts, paired_grades = {}, {}, {}, {}, {}
        for order in ("confirm-forward", "confirm-reverse"):
            order_scores = {}
            for method in (f"w8-direct-{size}", candidate):
                p = folder / order / method
                groups = read(p / "groups.json")
                rows = read_jsonl(p / "records.jsonl")
                check_records(rows, ids)
                if [r["prompt_id"] for r in rows] != ids or [
                    g["ids"] for g in groups
                ] != [ids[i : i + size] for i in range(0, len(ids), size)]:
                    raise ValueError("Native engine changed the request grouping")
                times[order, method] = (
                    np.asarray([g["elapsed_s"] for g in groups])
                    .reshape(-1, common // size)
                    .sum(axis=1)
                )
                stat = result["timing"][order][method]
                if (
                    not np.isclose(times[order, method].sum(), stat["seconds"])
                    or sum(r["completion_tokens"] for r in rows) != stat["tokens"]
                ):
                    raise ValueError(
                        "Timing or generated tokens differ from the scheduler receipt"
                    )
                hashes[order + "-" + method] = {
                    n: digest(p / n) for n in ("groups.json", "records.jsonl")
                }
                grade = folder / "graded" / (order + "-" + method + ".jsonl")
                if grade.is_file():
                    scores = read_jsonl(grade)
                    if any(
                        any(
                            r[k] != g[k]
                            for k in ("request_ids", "token_ids", "prompt_id", "dataset")
                        )
                        or type(g["correct"]) is not bool
                        for r, g in zip(rows, scores, strict=True)
                    ):
                        raise ValueError("Grades do not match the timed requests")
                    counts[order + "-" + method] = sum(r["correct"] for r in scores)
                    hashes[order + "-" + method]["grades"] = digest(grade)
                    order_scores[method] = scores
            if len(order_scores) == 2:
                direct_scores = order_scores[f"w8-direct-{size}"]
                hierarchy_scores = order_scores[candidate]
                paired_grades[order] = {}
                for domain in sorted({r["dataset"] for r in direct_scores}):
                    items = [(a["correct"], b["correct"]) for a, b in zip(direct_scores, hierarchy_scores, strict=True)
                             if a["dataset"] == domain]
                    paired_grades[order][domain] = dict(
                        prompts=len(items), direct=sum(a for a, _ in items), hierarchy=sum(b for _, b in items),
                        hierarchy_gains=sum(b and not a for a, b in items),
                        hierarchy_losses=sum(a and not b for a, b in items),
                    )
            times_direct = times[order, f"w8-direct-{size}"].sum()
            times_hier = times[order, candidate].sum()
            direct_tokens = result["timing"][order][f"w8-direct-{size}"]["tokens"]
            hierarchy_tokens = result["timing"][order][candidate]["tokens"]
            orders[order] = dict(
                direct_s=times_direct,
                hierarchy_s=times_hier,
                direct_tokens=direct_tokens,
                hierarchy_tokens=hierarchy_tokens,
                speedup=times_direct / times_hier,
                token_rate_speedup=(hierarchy_tokens / times_hier) / (direct_tokens / times_direct),
            )
        direct, hierarchy = [
            sum(times[o, m] for o in orders) / len(orders)
            for m in (f"w8-direct-{size}", candidate)
        ]
        draws = np.random.default_rng(8804).integers(
            0, len(direct), size=(10000, len(direct))
        )
        outputs[size] = dict(
            primary=float(direct.sum() / hierarchy.sum()),
            matched_95=np.quantile(
                direct[draws].sum(axis=1) / hierarchy[draws].sum(axis=1), [0.025, 0.975]
            ).tolist(),
            requests=len(ids),
            common_blocks=len(direct),
            orders=orders,
            grades=counts,
            paired_grades=paired_grades,
            source_sha256=hashes,
            guard=guard,
        )
    return dict(
        job=identity["job"],
        gpu=identity["gpu"],
        sizes=outputs,
        policy=result["policy"],
        model_revisions=identity["model_revisions"],
        baseline="W8 direct DFlash at the same physical occupancy",
        interval="Paired resampling of fixed groups of eight requests, averaged over the two launch orders",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("allocation", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze(args.allocation), indent=2) + "\n")
