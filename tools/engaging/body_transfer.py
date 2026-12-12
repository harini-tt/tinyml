"""Transfer the measured L40S drafter precisions to a matched RTX A6000 workload."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run, validate_manifest
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging.scheduler_control import configure, verify
from tools.engaging.variant_oracle import check_variants
from tools.engaging_bench import (
    check_records,
    configuration,
    digest,
    identity,
    monitor_gpu,
    panel,
)
from tools.engaging_stats import comparison

# Names encode method, trained-layer precision, and fixed or early outer policy.
DEV = {
    "h4-fixed": ("hier-exact", "int4", "matched"),
    "d16": ("dflash", "bf16", None),
    "h16-early": ("hier-exact", "bf16", "matched-risk"),
    "d8": ("dflash", "int8", None),
    "h16-fixed": ("hier-exact", "bf16", "matched"),
    "h4-early": ("hier-exact", "int4", "matched-risk"),
}
ARMS = {
    **DEV,
    "h4-relaxed": ("hier-relaxed", "int4", "matched"),
    "h16-relaxed": ("hier-relaxed", "bf16", "matched"),
    "d8-relaxed": ("dflash-relaxed", "int8", None),
    "d16-relaxed": ("dflash-relaxed", "bf16", None),
}



JOINT_ARMS = {
    "h4-seeded-fixed": ARMS["h4-fixed"],
    "h4-early": ARMS["h4-early"],
    "d8": ARMS["d8"],
    "h4-fixed": ARMS["h4-fixed"],
    "h4-seeded-early": ARMS["h4-early"],
}


def prefill_ready(path):
    timed = json.loads((path / "paired.json").read_text())["seeded_vs_ordinary"]
    grades = {m: read_jsonl(path / "graded" / (m + ".jsonl")) for m in ("ordinary", "seeded")}
    for m, rows in grades.items():
        originals = read_jsonl(path / m / "records.jsonl")
        if len(rows) != 256 or any(
            type(g["correct"]) is not bool or (g["request_ids"], g["token_ids"]) != (r["request_ids"], r["token_ids"])
            for g, r in zip(rows, originals, strict=True)
        ):
            raise ValueError("Grades differ from the shared-prefill source")
    scores = {m: sum(r["correct"] for r in rows) / len(rows) for m, rows in grades.items()}
    return timed["pairs"]["all"]["completion_time_speedup"]["estimate"] >= 1.03 and scores["seeded"] - scores["ordinary"] >= -.03


def joint_selection(rows):
    effects = {}
    options = []
    for name in ("h4-seeded-fixed", "h4-seeded-early"):
        parent = name.replace("-seeded", "")
        effect = comparison(rows[parent], rows[name])
        effects[name] = effect
        if (effect["all"]["completion_time_speedup"]["estimate"] >= 1.03 and
                min(effect[group]["completion_time_speedup"]["estimate"] for group in ("gsm8k", "humaneval")) >= .95):
            options.append(name)
    seconds = {m: sum(r["latency_s"] for r in tab) for m, tab in rows.items()}
    chosen = None
    if options:
        fastest = min(seconds[m] for m in options)
        chosen = next(m for m in options if seconds[m] <= 1.01 * fastest)
    return dict(hierarchy=chosen, direct="d8", advance=chosen is not None, effects=effects, seconds=seconds)


def cohort():
    def order(r):
        return hashlib.sha256(
            ("amp-body-transfer-v1/" + r["prompt_id"]).encode()
        ).digest()

    seen = {r["prompt_id"] for r in panel("confirmation")}
    pools = [
        sorted([r for r in panel("extension") if r["dataset"] == d], key=order)[:64]
        for d in ("gsm8k", "mbpp")
    ]
    result = [r for duo in zip(*pools, strict=True) for r in duo]
    ids = {r["prompt_id"] for r in result}
    if len(ids) != 128 or ids & seen:
        raise ValueError("Wrong transfer cohort")
    return result


def qualifies(scheduler):
    c = scheduler["development"]["chosen"]
    pairs = scheduler["heldout"]["pairs"]
    return all(
        pairs[k]["all"]["completion_time_speedup"]["estimate"] >= 1.1
        for k in (
            f"hier-exact-matched_vs_dflash-{c}",
            f"hier-relaxed-matched_vs_dflash-relaxed-{c}",
        )
    )


def selection(rows):
    seconds = {k: sum(r["latency_s"] for r in v) for k, v in rows.items()}
    effects = {}
    eligible = {}
    for name, base in (
        ("h4-fixed", "h16-fixed"),
        ("h4-early", "h16-early"),
        ("d8", "d16"),
    ):
        e = comparison(rows[base], rows[name])
        effects[name] = e
        eligible[name] = (
            e["all"]["completion_time_speedup"]["estimate"] >= 1.03
            and min(
                e[d]["completion_time_speedup"]["estimate"]
                for d in ("gsm8k", "humaneval")
            )
            >= 0.95
        )

    def choose(names):
        options = [k for k in names if eligible.get(k, True)]
        fastest = min(seconds[k] for k in options)
        return next(k for k in options if seconds[k] <= 1.01 * fastest)

    h = choose(("h16-fixed", "h4-fixed", "h16-early", "h4-early"))
    d = choose(("d16", "d8"))
    return dict(
        seconds=seconds,
        effects=effects,
        eligible=eligible,
        hierarchy=h,
        direct=d,
        advance=h.startswith("h4-"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("out", "replica", "packed", "scheduler", "body"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--worker", nargs=2)
    p.add_argument("--grade", type=Path)
    p.add_argument("--short-prefill", type=Path)
    a = p.parse_args()
    out, rep = a.out.resolve(), a.replica.resolve()
    read = lambda f: json.loads(f.read_text())

    joint = a.short_prefill is not None
    arms = JOINT_ARMS if joint else ARMS
    dev = JOINT_ARMS if joint else DEV

    def tasks(stage):
        return (
            cohort()
            if stage == "validation"
            else panel("smoke" if stage == "guard" else "timing")
        )

    if a.grade:
        from tools.engaging_grade import publish_grades

        if not read(out / "selection.json")["advance"]:
            return
        paired = read(out / "paired.json")
        names = {m for k in paired for m in k.split("_vs_")}
        files = {m: out / "validation" / m / "method/records.jsonl" for m in names}

        def analyze(t):
            return {
                k: comparison(t[b], t[a]) for k in paired for a, b in [k.split("_vs_")]
            }

        publish_grades(
            a.grade,
            out,
            "extension",
            files,
            analyze,
            task_ids=[r["prompt_id"] for r in cohort()],
        )
        return
    cond = read(a.scheduler / "selection.json")["chosen"]
    if a.worker:
        name, stage = a.worker
        m, precision, policy = arms[name]
        if joint:
            seeded = "-seeded-" in name
            os.environ["TINYML_PREFILL_STUDY_ARM"] = ("seeded-checked" if stage == "guard" else "seeded") if seeded else "ordinary"
        pol = policy or cond
        proof = read(out / "gpu-smoke-passed.json")["identity"]
        if proof["job"] != os.environ["SLURM_JOB_ID"]:
            raise ValueError("Different allocation")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        dest = out / stage / name
        study, trial = configure(
            m,
            {"guard": "smoke", "development": "timing", "validation": "confirmation"}[
                stage
            ],
            pol,
            "w8",
            rep,
            proof["gpu"],
            dest,
        )
        if precision != "bf16":
            study["sglang"]["checkpoints"]["qwen3_8b/drafter/" + precision] = str(
                a.packed / precision
            )
            trial = replace(
                trial, experiment=replace(trial.experiment, head_precision=precision)
            )
        if stage == "validation":
            study["evaluation_per_dataset"] = {"gsm8k": 64, "mbpp": 64}
        sample = tasks(stage)
        validate_manifest(sample, trial.phase, study)
        with monitor_gpu(dest / "gpu.csv"):
            counts = run([trial], sample, study, "sglang", str(dest / "method"))
        if counts != {"ok": len(sample), "error": 0, "unsupported": 0}:
            raise ValueError(counts)
        return
    out.mkdir(parents=True)
    sched = dict(
        development=read(a.scheduler / "selection.json"),
        heldout=dict(pairs=read(a.scheduler / "paired.json")),
    )
    if joint and not prefill_ready(a.short_prefill):
        raise ValueError("Short-prompt joint prefill timing or grade gate did not pass")
    pack = read(a.packed / "body-packed.json")
    if (
        not qualifies(sched)
        or read(a.body / "selection.json")["hier-exact"]["selected"] != "int4"
        or read(a.body / "selection.json")["dflash"]["selected"] != "int8"
    ):
        raise ValueError("Transfer prerequisites did not reproduce")
    for q in ("int4", "int8"):
        if any(
            digest(a.packed / q / k) != v
            for k, v in pack["variants"][q]["shards"].items()
        ):
            raise ValueError("Draft body changed")
    invoke(
        ["tools.engaging_bench", "smoke", "--replica", str(rep), "--out", str(out)],
        out / "gate.log",
    )
    proof = read(out / "gpu-smoke-passed.json")["identity"]
    expected_gpu = "NVIDIA L40S" if joint else "NVIDIA RTX A6000"
    if proof != identity(rep) or proof["gpu"] != expected_gpu:
        raise ValueError("Wrong native hardware")
    write_json(
        out / "design.json",
        dict(
            development=list(dev),
            arms=arms,
            short_prefill_source=digest(a.short_prefill / "graded/paired.json") if joint else None,
            scheduler=cond,
            selection_source=digest(a.body / "selection.json"),
            source_scheduler=digest(a.scheduler / "paired.json"),
            ids=[r["prompt_id"] for r in cohort()],
            script=digest(Path(__file__)),
        ),
    )

    def measure(name, stage):
        dest = out / stage / name
        dest.mkdir(parents=True)
        invoke(
            [
                "tools.engaging.body_transfer",
                "--out",
                str(out),
                "--replica",
                str(rep),
                "--packed",
                str(a.packed),
                "--scheduler",
                str(a.scheduler),
                "--body",
                str(a.body),
                *(["--short-prefill", str(a.short_prefill)] if joint else []),
                "--worker",
                name,
                stage,
            ],
            dest / "run.log",
        )
        rows = read_jsonl(dest / "method/records.jsonl")
        check_records(rows, [p["prompt_id"] for p in tasks(stage)])
        m, prec, pol = arms[name]
        verify(rows, m, pol or cond)
        log = (dest / "run.log").read_text()
        if name.startswith("d") and (
            "tinyml draft W8 ready" not in log
            or not any(
                t in log
                for t in (
                    "tinyml draft W8 graph sampler installed",
                    "tinyml draft W8 eager sampler used",
                )
            )
        ):
            raise ValueError("Expected W8 direct sampler")
        if name.startswith("h") and "(mode=hier)" not in log:
            raise ValueError("Expected native hierarchy")
        if joint and name.startswith("h"):
            seeded = "-seeded-" in name
            if ("verified copies=True" in log) != (seeded and stage == "guard") or (
                    "verified copies=False" in log) != (seeded and stage != "guard"):
                raise ValueError("Unexpected checked or deployment prompt KV copy")
            for row in rows:
                env = row["backend"]["servers"]["inner"]["env"]
                if (env.get("TINYML_HIER_SHARED_PREFILL") != str(int(seeded)) or
                        env.get("TINYML_HIER_CHECK_PREFILL_KV") != str(int(seeded and stage == "guard"))):
                    raise ValueError("Wrong effective prompt state")
        for r in rows:
            args = r["backend"]["servers"][
                "inner" if name.startswith("h") else "target_drafted"
            ]["argv"]
            if r["trial"]["experiment"]["head_precision"] != prec or (
                prec != "bf16" and str(a.packed / prec) not in args
            ):
                raise ValueError("Different trained-layer precision")
        return rows

    def guard(names, file):
        rows = {n: measure(n, "guard") for n in names}
        study, trial = configuration("bf16", "smoke", rep, proof["gpu"], out)
        rt = sglang_runtime(trial.experiment, study)
        try:
            checked = check_variants(
                rows,
                rt,
                {r["prompt_id"]: r for r in panel("smoke")},
                {n: arms[n][0] for n in names},
            )
        finally:
            rt.close()
        write_json(out / file, checked)

    guard(dev, "exact-guard.json")
    development = {n: measure(n, "development") for n in dev}
    chosen = joint_selection(development) if joint else selection(development)
    write_json(out / "selection.json", chosen)
    if not chosen["advance"]:
        return
    h, d = chosen["hierarchy"], chosen["direct"]
    if joint:
        tables = {n: measure(n, "validation") for n in dev}
        pairs = [(h, d), (h, h.replace("-seeded", "")), ("h4-seeded-early", "h4-seeded-fixed"),
                 ("h4-seeded-fixed", "h4-fixed"), ("h4-seeded-early", "h4-early"), ("h4-fixed", d)]
        write_json(out / "paired.json", {a + "_vs_" + b: comparison(tables[b], tables[a]) for a, b in pairs})
        return
    hr, dr = "h4-relaxed", d + "-relaxed"
    pairs = list(
        dict.fromkeys(
            (a, b)
            for a, b in (
                (h, d),
                (h, "h4-fixed"),
                (h, h.replace("h4", "h16")),
                ("h4-fixed", "h16-fixed"),
                (d, "d16"),
                (hr, dr),
                (hr, "h16-relaxed"),
                (dr, "d16-relaxed"),
            )
            if a != b
        )
    )
    names = list(dict.fromkeys(k for pair in pairs for k in pair))
    guard([n for n in names if n.endswith("-relaxed")], "relaxed-guard.json")
    tables = {n: measure(n, "validation") for n in names}
    write_json(
        out / "paired.json",
        {a + "_vs_" + b: comparison(tables[b], tables[a]) for a, b in pairs},
    )


if __name__ == "__main__":
    main()
