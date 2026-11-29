"""Recompute one unbatched allocation from its native timing and trace receipts.

Example: python analyze_run.py /scratch/runs/ID/middle-0 summary.json
Run once per allocation. Point --trace-run at the separate acceptance allocation
when analyzing a delta-curve output. No prompt text or completions are exported.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from data import read_jsonl
from tools.engaging_bench import check_records, digest
from tools.engaging_stats import comparison


def load(path):
    return json.loads(path.read_text())


def checked_groups(rows, ids):
    check_records(rows, ids)
    if [r["prompt_id"] for r in rows] != ids:
        raise ValueError("Timed request order differs from the registered panel")
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated task IDs")
    if not all(r["backend"]["speedup_eligible"] for r in rows):
        raise ValueError("An engine marked its own speed ineligible")
    return {
        "all": rows,
        **{
            d: [r for r in rows if r["dataset"] == d]
            for d in sorted({r["dataset"] for r in rows})
        },
    }


def paired_ratio(values, groups, first_label, second_label):
    """Compare two speedups. Each arm uses the same resampled prompt indices."""
    indices = np.concatenate(groups)
    rng = np.random.default_rng(42)
    draws = np.concatenate([rng.choice(g, size=(2000, len(g))) for g in groups], axis=1)
    # Each numerator and denominator uses the same prompt draws across all four arms.
    times, tokens = (
        np.column_stack(
            [np.append(v[indices].sum(), v[draws].sum(axis=1)) for v in column]
        )
        for column in values
    )
    first = times[:, 1] / times[:, 0]
    second = times[:, 3] / times[:, 2]
    token_rate_ratio = (first * tokens[:, 0] / tokens[:, 1]) / (
        second * tokens[:, 2] / tokens[:, 3]
    )

    def interval(v):
        return dict(
            estimate=float(v[0]),
            paired_95pct=np.quantile(v[1:], [0.025, 0.975]).tolist(),
        )

    return dict(
        prompts=len(indices),
        **{first_label: float(first[0]), second_label: float(second[0])},
        relative_completion_speedup=interval(first / second),
        relative_token_rate_speedup=interval(token_rate_ratio),
    )


def arm_stats(rows):
    seconds = sum(r["latency_s"] for r in rows)
    tokens = sum(r["completion_tokens"] for r in rows)
    outer = [r["counters"].get("hierarchy_outer_checks") for r in rows]
    first_token_seconds = None
    if all(r.get("ttft_source") == "server_first_token_latency" for r in rows):
        if any(not 0 <= r["ttft_s"] <= r["latency_s"] for r in rows):
            raise ValueError("First-token latency is outside the timed request")
        first_token_seconds = sum(r["ttft_s"] for r in rows)
    result = dict(
        prompts=len(rows),
        seconds=seconds,
        sum_server_first_token_seconds=first_token_seconds,
        tokens=tokens,
        tokens_per_s=tokens / seconds,
        mean_tokens=tokens / len(rows),
        cap_hits=sum(r["cap_hit"] for r in rows),
        passed=(
            sum(r["correct"] for r in rows)
            if all(type(r["correct"]) is bool for r in rows)
            else None
        ),
        max_sampled_device_bytes=max(
            (
                r["peak_memory_bytes"]
                for r in rows
                if r["peak_memory_bytes"] is not None
            ),
            default=None,
        ),
        outer_checks=sum(outer) if all(v is not None for v in outer) else None,
    )
    if rows[0]["trial"]["experiment"]["mode"] == "direct":
        counts = [r["counters"] for r in rows]
        # SGLang reports nominal draft slots. A prefill-only request can fall back
        # to one reported call locally, so use only rows with actual draft slots.
        speculative = [c for c in counts if c.get("bf16_verification_proposed", 0) > 0]
        block = rows[0]["trial"]["schedule"]["block_size"]
        if speculative and all(
            c["bf16_verification_proposed"]
            == (block - 1) * c["bf16_verification_calls"]
            for c in speculative
        ):
            calls = sum(c["bf16_verification_calls"] for c in speculative)
            accepted = sum(c["bf16_verification_accepted"] for c in speculative)
            result["direct_scheduler"] = dict(
                calls=calls,
                accepted=accepted,
                nominal_proposals=sum(
                    c["bf16_verification_proposed"] for c in speculative
                ),
                accepted_per_check=accepted / calls,
                requests_with_draft_slots=len(speculative),
            )
    return result


def precision_profile(cycles, requests, totals, require_timing):
    selected = [c for c in cycles if c["request"] in requests]
    if (
        len(selected) != totals["outer_checks"]
        or {c["request"] for c in selected} != requests
        or any(len(c["argmax_matches"]) != c["drafted"] for c in selected)
        or sum(c["drafted"] for c in selected) != totals["proposed"]
    ):
        raise ValueError("Precision profile differs from the checked output panel")
    matched = sum(sum(c["argmax_matches"]) for c in selected)
    result = dict(
        matches=matched,
        proposed=totals["proposed"],
        bf16_argmax_agreement=matched / totals["proposed"],
    )
    if require_timing or any("replica_round_ms" in c for c in selected):
        if any(
            len(c.get("replica_round_ms", [])) != c["rounds"]
            or "bf16_verify_ms" not in c
            for c in selected
        ):
            raise ValueError("Missing measured replica rounds or final checks")

        def duration(samples):
            values = np.asarray(samples, dtype=float)
            if not len(values) or not np.isfinite(values).all() or np.min(values) <= 0:
                raise ValueError("Invalid synchronized GPU phase measurements")
            return dict(
                calls=len(values),
                mean_ms=float(np.mean(values)),
                median_ms=float(np.median(values)),
                p95_ms=float(np.quantile(values, 0.95)),
            )

        result["replica_round"] = duration(
            [t for c in selected for t in c["replica_round_ms"]]
        )
        result["bf16_verify"] = duration([c["bf16_verify_ms"] for c in selected])
    return result


def trace_summary(folder, width, timed, record_file, suite):
    from tools.engaging.trace_metrics import summarize

    traced = read_jsonl(folder / "method/records.jsonl")
    receipt = load(folder / "acceptance.json")
    check_records(traced, [r["prompt_id"] for r in timed])
    match = [
        x["prompt_id"] == y["prompt_id"] and x["token_ids"] == y["token_ids"]
        for x, y in zip(timed, traced, strict=True)
    ]
    if receipt["matching_timed_outputs"] != sum(match):
        raise ValueError(
            "Trace and uninstrumented identity count differs from the receipt"
        )
    if receipt.get("reference_sha256", digest(record_file)) != digest(record_file):
        raise ValueError("Reference timing file changed after the trace")
    trace_file = folder / "cycles.jsonl"
    cycles = read_jsonl(trace_file)
    replay = summarize(traced, cycles, width)
    if any(replay[k] != receipt[k] for k in ("proof", "metrics", "per_prompt")):
        raise ValueError("Trace reconstruction disagrees with its receipt")
    metrics = {}
    for group, original in replay["metrics"].items():
        pp = [
            p for p in replay["per_prompt"] if group == "all" or p["dataset"] == group
        ]
        weights = np.array(
            [[p["accepted"], p["proposed"], p["outer_checks"]] for p in pp]
        )
        rng = np.random.default_rng(2101)
        strata = np.array([p["dataset"] for p in pp])
        groups = [np.flatnonzero(strata == d) for d in sorted(set(strata))]
        resampled = np.concatenate(
            [rng.choice(g, size=(4000, len(g))) for g in groups], axis=1
        )
        totals = weights[resampled].sum(axis=1)
        if np.any(totals[:, 1:] == 0):
            raise ValueError("Empty acceptance denominator")
        metrics[group] = dict(
            original,
            accepted_per_check=original["accepted"] / original["outer_checks"],
            accepted_per_check_95=np.quantile(
                totals[:, 0] / totals[:, 2], [0.025, 0.975]
            ).tolist(),
            bf16_acceptance_95=np.quantile(
                totals[:, 0] / totals[:, 1], [0.025, 0.975]
            ).tolist(),
            identical_to_timed=sum(
                ok
                for ok, r in zip(match, timed, strict=True)
                if group == "all" or r["dataset"] == group
            ),
        )
    profile = {}
    if suite in {"middle", "middle-fp8", "middle-factorial", "dense"}:
        profile["precision_profile"] = precision_profile(
            cycles, {r["request_ids"][0] for r in traced}, replay["metrics"]["all"], suite == "middle-fp8"
        )
    return dict(
        **profile,
        metrics=metrics,
        trace_sha256=digest(trace_file),
        traced_records_sha256=digest(folder / "method/records.jsonl"),
    )


def policy(first):
    backend = first["backend"]
    cfg = backend["configured_plugin"]
    return dict(
        model=first["trial"]["experiment"]["model"],
        mode=cfg["TINYML_HIER_MODE"],
        width=int(cfg["TINYML_HIER_BUFFER"]),
        delta=float(cfg["TINYML_HIER_DELTA"]),
        precision={k: v["precision"] for k, v in backend["kernels"].items()},
        activation=backend["activation_dtype"],
        cache=backend["cache_dtype"],
    )


def analyze(folder, manifests, trace_run=None, *, completed_ifeval_only=False):
    primary = folder / "gpu-smoke-passed.json"
    identity = load(primary if primary.is_file() else folder.parent / primary.name)[
        "identity"
    ]
    design = load(folder / "design.json") if (folder / "design.json").is_file() else {}
    if (folder / "threshold-smoke.json").is_file():
        suite, timing, names = "frontier", folder / "evaluation", list(design["cases"])
        control = "direct-d0"
    elif (folder / "arm-smoke.json").is_file():
        suite, timing = design["suite"], folder / "timed"
        names = [a["name"] for a in design["arms"]]
        control = "direct-0" if "direct-0" in names else "direct-1"
    elif (folder / "identity.json").is_file():
        suite, timing = "controls", folder
        if load(folder / "identity.json") != identity:
            raise ValueError("Baseline allocation differs from its smoke")
        names = [
            "bf16",
            "dflash",
            "dflash-relaxed",
            "replica-dflash",
            "hier-exact",
            "hier-relaxed",
        ]
        control = "dflash"
    else:
        raise ValueError("Per-configuration correctness receipt is missing")
    qualification_file = folder / "qualification.json"
    qualification = load(qualification_file) if qualification_file.is_file() else {}
    rejected = qualification.get("rejected", {})
    if qualification:
        passed = set(qualification["passed"])
        smoke_name = "threshold-smoke.json" if suite == "frontier" else "arm-smoke.json"
        if passed != set(load(folder / smoke_name)):
            raise ValueError(
                "Qualified arms differ from the independent BF16 replay receipt"
            )
        unchecked = {
            a["name"] for a in design.get("arms", []) if a["method"] == "replica-dflash"
        }
        if (
            passed & rejected.keys()
            or (passed | rejected.keys()) != set(names) - unchecked
        ):
            raise ValueError("The qualification receipt does not account for every arm")
        if any((timing / label).exists() for label in rejected):
            raise ValueError("A rejected arm was timed")
        names = [name for name in names if name not in rejected]
    omitted = []
    if completed_ifeval_only:
        if suite != "ifeval" or set(load(folder / "arm-smoke.json")) != set(names):
            raise ValueError("Partial timing analysis requires a fully smoke-tested IFEval design")
        for name in names:
            receipt = timing / name / "method/summary.json"
            if not receipt.is_file():
                omitted.append(name)
            elif load(receipt) != {"ok": 541, "error": 0, "unsupported": 0}:
                raise ValueError(f"Incomplete IFEval closure for {name}")
        names = [name for name in names if name not in omitted]
        if not {"target", "direct-0"}.issubset(names):
            raise ValueError("Both 541-prompt timing baselines must be complete")
    elif not (folder / "paired.json").is_file():
        raise ValueError("Timing panel is incomplete")
    manifest = manifests / {
        "chat": "team-chat40.jsonl",
        "ifeval": "team-ifeval.jsonl",
    }.get(suite, "evaluation.jsonl")
    expected_hash = design.get("panel_sha", identity["panels"]["evaluation"])
    if digest(manifest) != expected_hash:
        raise ValueError("Timed manifest differs from the registered source")
    tasks = [
        r
        for r in read_jsonl(manifest)
        if suite not in {"middle", "middle-fp8", "middle-factorial", "dense", "buffers"}
        or r["dataset"] == "gsm8k"
    ]
    ids = [r["prompt_id"] for r in tasks]
    input_sha = hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()
    if "prompt_ids" in design and ids != design["prompt_ids"]:
        raise ValueError("Design differs from the manifest")
    traces = {}
    if trace_run:
        trace_design = load(trace_run / "design.json")
        if trace_design["gpu"] != identity["gpu"] or trace_design["prompt_ids"] != ids:
            raise ValueError("Trace manifest or hardware differs")
        trace_identity = load(trace_run / "gpu-smoke-passed.json")["identity"]
        if any(
            trace_identity[k] != identity[k]
            for k in ("model_revisions", "replica", "panels")
        ):
            raise ValueError("Trace checkpoint or manifests differ")
        for a in trace_design["arms"]:
            tag = {0: "0", 0.25: "025", 0.5: "05", 1: "1"}[a["delta"]]
            name = "hier-d0-k48" if a["width"] == 48 else "hier-d" + tag
            traces[name] = trace_run / "trace" / a["name"]
    data, measures = {}, {}
    prompt_budgets = None
    for name in names:
        file = (
            timing
            / name
            / ("records.jsonl" if suite == "controls" else "method/records.jsonl")
        )
        rows = read_jsonl(file)
        if any(r["manifest_sha256"] != input_sha for r in rows):
            raise ValueError("Timed prompt content differs from the registered tasks")
        budget_fields = (
            "prompt_id",
            "dataset",
            "prompt_tokens",
            "generation_budget",
            "max_seq_len",
        )
        limits = [tuple(r[key] for key in budget_fields) for r in rows]
        if prompt_budgets is not None and limits != prompt_budgets:
            raise ValueError("Engines received different prompts or token budgets")
        prompt_budgets = limits
        graded = folder / "graded" / (name + ".jsonl")
        if graded.is_file():
            scores = read_jsonl(graded)
            for a, b in zip(rows, scores, strict=True):
                if (
                    any(
                        a[k] != b[k]
                        for k in ("prompt_id", "request_ids", "token_ids", "latency_s")
                    )
                    or type(b["correct"]) is not bool
                ):
                    raise ValueError("Grades refer to different generations")
                a["correct"] = b["correct"]
        groups = checked_groups(rows, ids)
        signature = policy(rows[0])
        if any(policy(r) != signature for r in rows):
            raise ValueError("An engine setting changed during generation")
        stats = dict(
            policy=signature,
            records_sha256=digest(file),
            stats={d: arm_stats(g) for d, g in groups.items()},
        )
        trace_folder = traces.get(name, folder / "trace" / name)
        if (trace_folder / "acceptance.json").is_file():
            stats["trace"] = trace_summary(trace_folder, signature["width"], rows, file, suite)
        if graded.is_file():
            stats["graded_sha256"] = digest(graded)
        measures[name] = stats
        data[name] = rows
    pairs = {}
    for name, result in measures.items():
        p = result["policy"]
        baselines = [n for n in ("target", "bf16", control) if n in measures]
        if p["mode"] == "hier":
            if suite == "buffers":
                baselines.append("hier-k64")
            if suite == "middle-factorial" and name.endswith("-k64"):
                baselines.append(name.removesuffix("-k64") + "-k48")
            for other, out in measures.items():
                meta = out["policy"]
                if other == name or meta["delta"] != p["delta"]:
                    continue
                if other.startswith(("direct-", "dflash")):
                    baselines.append(other)
                if (
                    suite in {"middle", "middle-fp8", "middle-factorial", "dense"}
                    and meta["width"] == p["width"]
                    and other.startswith(("nvfp4-", "int8-"))
                ):
                    baselines.append(other)
        for ref in dict.fromkeys(baselines):
            if ref != name:
                paired = comparison(data[ref], data[name])
                if name.startswith("int4-") and ref == name.replace("int4-", "int8-", 1):
                    # The precision panels consist of one registered GSM8K set.
                    # Keep equal-output timings descriptive since the subset is selected after decoding.
                    rows = list(zip(data[name], data[ref], strict=True))
                    ratios = [b["latency_s"] / a["latency_s"] for a, b in rows]
                    equal = [(a, b) for a, b in rows if a["token_ids"] == b["token_ids"]]
                    paired["gsm8k"]["within_prompt"] = dict(
                        int4_faster=sum(r > 1 for r in ratios),
                        prompts=len(rows),
                        median_int4_speedup=float(np.median(ratios)),
                        identical_sequences=len(equal),
                        identical_sequence_speedup=(
                            sum(b["latency_s"] for _, b in equal)
                            / sum(a["latency_s"] for a, _ in equal)
                            if equal else None
                        ),
                    )
                pairs[f"{name}_vs_{ref}"] = paired
    interactions = {}
    if suite == "middle-factorial":
        for width in (48, 64):
            arms = [
                data[f"int{bits}-d{delta}-k{width}"]
                for delta in (1, 0)
                for bits in (4, 8)
            ]
            values = [
                [np.array([r[field] for r in arm]) for arm in arms]
                for field in ("latency_s", "completion_tokens")
            ]
            interactions[str(width)] = paired_ratio(
                values, [np.arange(len(ids))], "gap1_int4_vs_int8", "gap0_int4_vs_int8"
            )
    (model,) = {arm["policy"]["model"] for arm in measures.values()}
    return dict(
        job=identity["job"],
        gpu=identity["gpu"],
        model=model,
        suite=suite,
        model_revisions=identity["model_revisions"],
        rejected_arms=rejected,
        driver=identity["driver"],
        cuda=identity["cuda"],
        torch=identity["torch"],
        sglang=identity["sglang"],
        sglang_commit=identity["sglang_source"]["vcs_info"]["commit_id"],
        experiment_script_sha256=design.get("script", design.get("script_sha256")),
        engine_source_sha256={
            path: value
            for path, value in identity["source"].items()
            if path.startswith(("sglang_engine/", "sglang_plugin/"))
            or path == "config.py"
        },
        replica_label=identity["calibration_label"],
        production_checkpoint_sha256=identity["replica"]["model.safetensors"],
        packed_checkpoints={
            level: dict(layout=info["layout"], weights=info["weights"])
            for level, info in design.get("packed", {}).items()
        },
        manifest_sha256=digest(manifest),
        native_input_sha256=input_sha,
        ordered_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        arms=measures,
        paired=pairs,
        **({"timing_scope": "Complete 541-prompt arms from this allocation only",
            "omitted_timing_arms": omitted} if completed_ifeval_only else {}),
        **({"precision_threshold_interaction": interactions} if interactions else {}),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("allocation", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--trace-run", type=Path)
    cli.add_argument("--completed-ifeval-only", action="store_true")
    cli.add_argument("--manifests", type=Path, default=ROOT / "data/manifests")
    args = cli.parse_args()
    result = analyze(args.allocation, args.manifests, args.trace_run,
                     completed_ifeval_only=args.completed_ifeval_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
