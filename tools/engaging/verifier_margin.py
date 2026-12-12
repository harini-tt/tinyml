"""Test whether native BF16 near-ties locate divergences from the single-token decoder."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean

from benchmarks.datasets import format_prompt
from steve.utils import read_jsonl, write_json, write_jsonl
from benchmarks.evaluate import run, validate_manifest
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging_bench import check_records, check_trace, configuration, digest, identity, oracle_check, panel
from tools.engaging_pilot import POLICIES

THRESHOLDS = (0., .125, .25, .5, 1.)
ARMS = ("plain", "fast", "traced")


def first_diff(a, b):
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return i
    if len(a) != len(b):
        raise ValueError("One sequence is a strict prefix at the same stopping policy")
    return len(a)


def bucket(margin):
    return next((t for t in THRESHOLDS if margin <= t), None)


def rank(tag, item):
    return hashlib.sha256(f"tinyml-bf16-gap/{tag}/{item[0]}/{item[1]}".encode()).digest()


def plan_interventions(tables, trace):
    """Keep first native discrepancies and sample unconditioned timing and concordant controls."""
    for name, rows in tables.items():
        check_records(rows, [r["prompt_id"] for r in tables["plain"]])
    trace_check = check_trace(tables["traced"], trace, 48)
    cycles = defaultdict(list)
    for c in trace:
        margins = c.get("bf16_margins", [])
        if len(margins) != c["committed"] or any(m < 0 or not math.isfinite(m) for m in margins):
            raise ValueError("Missing, invalid or noncommitted verifier margins")
        cycles[c["request"]].extend(margins)
    by = {arm: {r["prompt_id"]: r for r in rs} for arm, rs in tables.items()}
    flips, costs, stable = {}, defaultdict(list), defaultdict(list)
    populations = Counter()
    agree = visible = 0
    for pid, base in by["plain"].items():
        fast, traced = [by[arm][pid] for arm in ("fast", "traced")]
        ids, untraced, traced_ids = [r["token_ids"] for r in (base, fast, traced)]
        diff = first_diff(ids, untraced)
        hdiff = first_diff(traced_ids, untraced)
        agree += traced_ids == untraced
        margins = [None, *cycles[traced["request_ids"][0]]]
        if len(margins) != len(traced_ids):
            raise ValueError("Incorrect gap-to-token alignment")
        ds = base["dataset"]
        if diff < len(ids):
            reached = hdiff > diff
            flips[pid, diff] = dict(dataset=ds, plain=ids[diff], fast=untraced[diff], traced_reproduces=reached,
                                    margin=margins[diff] if reached else None)
        visible += len(traced_ids)
        for i in range(1, len(margins)):
            b = bucket(margins[i])
            if b is None:
                continue
            group = ds, b
            populations[group] += 1
            costs[group].append((pid, i))
            if i < min(diff, hdiff):
                stable[group].append((pid, i))

    probes = {}
    def add(key, role):
        pid, pos = key
        rec = by["traced"][pid]
        source = "plain" if role == "first_difference" else "traced"
        info = probes.setdefault((pid, pos, source), dict(prompt_id=pid, position=pos, dataset=rec["dataset"], roles=[],
                                           traced=rec["token_ids"][pos] if pos < len(rec["token_ids"]) else None))
        if role not in info["roles"]:
            info["roles"].append(role)
        return info
    for pos, flip in flips.items():
        add(pos, "first_difference").update(flip)
    for group in sorted(costs):
        for key in sorted(costs[group], key=lambda x: rank("cost", x))[:16]:
            add(key, "cost")["bin"] = group[1]
        for key in sorted(stable[group], key=lambda x: rank("stable", x))[:24]:
            item = add(key, "concordant")
            item.update(bin=group[1], plain=by["plain"][key[0]]["token_ids"][key[1]])
    ordered = sorted(probes, key=lambda x: rank("order", x))
    return dict(trace=trace_check, visible=visible, traced_equals_fast=agree, prompts=len(by["plain"]),
                fast_seconds=sum(r["latency_s"] for r in tables["fast"]),
                populations=[dict(dataset=g[0], bin=g[1], n=n) for g, n in sorted(populations.items())],
                probes=[probes[k] for k in ordered])


def describe(plan, observations):
    selected = {(p["prompt_id"], p["position"], tuple(p["roles"])): p for p in plan["probes"]}
    if len(selected) != len(observations):
        raise ValueError("Incomplete intervention table")
    cold = {}
    for row in observations:
        key = row["prompt_id"], row["position"], tuple(row["roles"])
        if key not in selected or key in cold or row["cached_tokens"] != 0 or row["seconds"] <= 0:
            raise ValueError("Wrong or reused intervention")
        cold[key] = {**selected[key], **row}
    all_flips = [r for r in cold.values() if "first_difference" in r["roles"]]
    outcomes = []
    for cut in THRESHOLDS:
        detected = [f for f in all_flips if f["margin"] is not None and f["margin"] <= cut]
        recovered = sum(r["cold_token"] == r["plain"] for r in detected)
        controls = [r for r in cold.values() if "concordant" in r["roles"] and r["bin"] <= cut]
        changed = sum(r["cold_token"] != r["plain"] for r in controls)
        selected_positions = 0
        cost_seconds = 0.
        for g in plan["populations"]:
            if g["bin"] <= cut:
                times = [r["seconds"] for r in cold.values() if "cost" in r["roles"]
                         and r["dataset"] == g["dataset"] and r["bin"] == g["bin"]]
                cost_seconds += g["n"] * mean(times)
                selected_positions += g["n"]
        eligible = (bool(all_flips) and len(detected) >= .9 * len(all_flips) and bool(detected)
                    and selected_positions <= .05 * plan["visible"] and recovered >= .95 * len(detected)
                    and len(controls) >= 20 and changed <= .02 * len(controls)
                    and cost_seconds <= .12 * plan["fast_seconds"])
        outcomes.append(dict(cutoff=cut, first_differences=len(all_flips), caught=len(detected), recovered=recovered,
                             control_changes=changed, controls=len(controls), trigger_positions=selected_positions,
                             visible_tokens=plan["visible"], extrapolated_extra_s=cost_seconds,
                             extrapolated_fraction=cost_seconds / plan["fast_seconds"], eligible=eligible))
    return dict(outcomes=outcomes, advance=next((r["cutoff"] for r in outcomes if r["eligible"]), None),
                unattributable_first=sum(r["margin"] is None for r in all_flips))


def setup(arm, stage, rep, gpu, folder):
    method = "bf16" if arm == "plain" else "hier-exact"
    phase = "smoke" if stage == "guard" else "confirmation"
    study, trial = configuration(method, phase, rep, gpu, folder)
    env = study["sglang"]["extra_env"]
    for k in ("TINYML_HIER_TRACE", "TINYML_HIER_MARGIN", "TINYML_HIER_TIMING"):
        env.pop(k, None)
    if arm != "plain":
        env.update(POLICIES["cumulative-risk"])
    if arm == "traced":
        env.update(TINYML_HIER_TRACE=str(folder / "cycles.jsonl"), TINYML_HIER_TRACE_BF16_MARGINS="1")
    prompts = panel(phase)
    validate_manifest(prompts, trial.phase, study)
    return study, trial, prompts


def cold_tests(out, rep, gpu, plan, tables):
    import sglang
    from sglang.srt.server_args import prepare_server_args
    from sglang_engine import launch
    from sglang_engine.client import fill_request
    from tools.engaging.cold_request import cold_generate
    from sglang_engine.runtime import SGLangRuntime

    study, trial = configuration("bf16", "smoke", rep, gpu, out)
    rt = SGLangRuntime(trial.experiment, study)
    spec = rt._server_spec("target", None)
    os.environ.update(launch.environment(spec))
    eng = sglang.Engine(server_args=prepare_server_args(launch.argv(spec)))

    def fill(hist):
        req = fill_request(tuple(hist), 1, rt.eos_token_ids)
        raw, dt, retries = cold_generate(eng, req)
        info = raw["meta_info"]
        if len(raw["output_ids"]) != 1 or info["cached_tokens"] != 0:
            raise ValueError("Cold one-token control or cache flush failed")
        return dict(cold_token=raw["output_ids"][0], cached_tokens=info["cached_tokens"], seconds=dt, retries=retries,
                    prefix_tokens=len(hist), prefix_sha256=hashlib.sha256(json.dumps(hist).encode()).hexdigest())

    try:
        guards = []
        ref = {r["prompt_id"]: r["token_ids"] for r in read_jsonl(out / "smoke/bf16/records.jsonl")}
        for p in panel("smoke"):
            ids = list(rt.encode(format_prompt(p), False))
            a, b = fill(ids), fill(ids)
            if a["cold_token"] != b["cold_token"] or a["cold_token"] != ref[p["prompt_id"]][0]:
                raise ValueError("One-token BF16 guard failed to reproduce the original start")
            guards.append(dict(prompt_id=p["prompt_id"], repeat=[a, b]))
        write_json(out / "cold-smoke.json", guards)
        prompts = {p["prompt_id"]: list(rt.encode(format_prompt(p), False)) for p in panel("confirmation")}
        sources = {arm: {r["prompt_id"]: r["token_ids"] for r in rows} for arm, rows in tables.items()}
        rows = []
        for p in plan["probes"]:
            pid, pos = p["prompt_id"], p["position"]
            # Discrepancies are intervened on the shared untraced history. For all other probes use the traced history.
            source = "plain" if "first_difference" in p["roles"] else "traced"
            hist = prompts[pid] + sources[source][pid][:pos]
            rows.append(dict(prompt_id=pid, position=pos, roles=p["roles"], **fill(hist)))
        write_jsonl(out / "cold-probes.jsonl", rows)
        return rows
    finally:
        eng.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replica", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--worker", nargs=2, metavar=("ARM","STAGE"))
    args = p.parse_args()
    out, rep = args.out.resolve(), args.replica.resolve()
    if args.worker:
        arm, stage = args.worker
        proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"] != os.environ["SLURM_JOB_ID"]:
            raise ValueError("Allocation changed")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        dest = out / stage / arm
        study, trial, rows = setup(arm, stage, rep, proof["gpu"], dest)
        if run([trial], rows, study, "sglang", str(dest / "method")) != {"ok":len(rows),"error":0,"unsupported":0}:
            raise ValueError("Incomplete generation")
        return
    out.mkdir(parents=True)
    invoke(["tools.engaging_bench", "smoke", "--replica",str(rep),"--out",str(out)], out/"decoder.log")
    proof = identity(rep)
    if proof != json.loads((out/"gpu-smoke-passed.json").read_text())["identity"]:
        raise ValueError("Incorrect GPU smoke")
    write_json(out/"design.json",dict(script_sha256=digest(Path(__file__)), thresholds=THRESHOLDS,
        order=ARMS, policy=POLICIES["cumulative-risk"], controls_per_domain_bin=24, cost_samples_per_domain_bin=16))
    def measure(arm, stage):
        dest = out/stage/arm
        dest.mkdir(parents=True)
        invoke(["tools.engaging.verifier_margin","--replica",str(rep),"--out",str(out),"--worker",arm,stage],dest/"run.log")
        rows=read_jsonl(dest/"method/records.jsonl")
        check_records(rows,[p["prompt_id"] for p in panel("smoke" if stage=="guard" else "confirmation")])
        return rows
    guards={a:measure(a,"guard") for a in ARMS}
    plan_interventions(guards, read_jsonl(out/"guard/traced/cycles.jsonl"))
    study, trial = configuration("bf16","smoke",rep,proof["gpu"],out)
    oracle=sglang_runtime(trial.experiment,study)
    try:
        results={a:oracle_check({"hier-exact":guards[a]},oracle,{p["prompt_id"]:p for p in panel("smoke")})["hier-exact"]
                 for a in ("fast","traced")}
    finally:
        oracle.close()
    write_json(out/"policy-smoke.json",results)
    tables={a:measure(a,"measured") for a in ARMS}
    plan=plan_interventions(tables,read_jsonl(out/"measured/traced/cycles.jsonl"))
    write_json(out/"probe-plan.json",plan)
    cold=cold_tests(out,rep,proof["gpu"],plan,tables)
    write_json(out/"margin-screen.json",describe(plan,cold))


if __name__ == "__main__":
    main()
