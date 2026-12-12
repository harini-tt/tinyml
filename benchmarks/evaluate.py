"""Run the experiments: python -m benchmarks.evaluate --help."""

import argparse
import copy
import hashlib
import json
import platform
from dataclasses import asdict, replace
from itertools import groupby
from pathlib import Path
from time import perf_counter

from benchmarks.metrics import lock_schedules, summarize
from steve.config import (
    MODES,
    OUTER_MODES,
    Experiment,
    Schedule,
    Trial,
    build_plan,
    configurations,
    generation_budget,
    load_study,
    split_counts,
)
from benchmarks.datasets import (
    export_humaneval,
    format_prompt,
    grade,
    import_humaneval,
    prepare,
)
from steve.utils import read_jsonl, write_json, write_jsonl
from steve.verification import greedy
from steve.models import load_models


def first_divergence(tokens, reference) -> int | None:
    """Index of the first differing token (or the shorter length); None if identical."""
    if tuple(tokens) == tuple(reference):
        return None
    return next(
        (i for i, (a, b) in enumerate(zip(tokens, reference)) if a != b),
        min(len(tokens), len(reference)),
    )


def validate_manifest(rows: list[dict], phase: str, study: dict) -> None:
    if not rows or len({r["prompt_id"] for r in rows}) != len(rows):
        raise ValueError("Manifest must contain unique prompt IDs")
    if phase == "smoke":
        return
    split = "evaluation" if phase == "evaluation" else "calibration"
    if any(r["split"] != split for r in rows):
        raise ValueError(f"{phase} requires the {split} manifest")
    expected = split_counts(study, split)
    if set(r["dataset"] for r in rows) != set(expected):
        if "datasets" not in study:
            raise ValueError("Both GSM8K and HumanEval are required")
        raise ValueError(f"The manifest must contain exactly these datasets: {sorted(expected)}")
    for dataset, count in expected.items():
        if sum(r["dataset"] == dataset for r in rows) != count:
            raise ValueError(f"Expected {count} {dataset} prompts in the {split} manifest")


def _profile(runtime, trial, prefix):
    verifier = runtime.target if trial.experiment.mode == "bf16_ar" else runtime.replica
    verifier.restore(prefix)
    candidates = ()
    # Width-only microbenchmark: construct tokens outside timing, continuing past EOS.
    for _ in range(trial.verification_width):
        candidates += (greedy(verifier.score(prefix + candidates, ())[-1]),)
        verifier.restore(prefix + candidates)
    verifier.restore(prefix)
    runtime.synchronize()
    start = perf_counter()
    scores = verifier.score(prefix, candidates)
    runtime.synchronize()
    elapsed = perf_counter() - start
    if len(scores) != len(candidates) + 1:
        raise ValueError("Profile adapter returned incorrectly aligned logits")
    return {"latency_s": elapsed, "verification_width": trial.verification_width}


def run(plan, prompts, study, backend: str, output: str) -> dict:
    if not plan or len({t.phase for t in plan}) != 1:
        raise ValueError("Select a nonempty plan with exactly one phase")
    phase = plan[0].phase
    validate_manifest(prompts, phase, study)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    canonical_prompts = json.dumps(prompts, sort_keys=True).encode()
    provenance = {
        "manifest_sha256": hashlib.sha256(canonical_prompts).hexdigest(),
        "study_sha256": hashlib.sha256(json.dumps(study, sort_keys=True).encode()).hexdigest(),
    }
    write_json(
        destination / "metadata.json",
        {
            "schema_version": 1,
            "backend": backend,
            "study": study,
            "python": platform.python_version(),
            "platform": platform.platform(),
            **provenance,
            "prompt_ids": [p["prompt_id"] for p in prompts],
            "plan": [trial.to_dict() for trial in plan],
        },
    )
    counts = {"ok": 0, "error": 0, "unsupported": 0}
    with (
        (destination / "records.jsonl").open("x") as records,
        (destination / "availability.jsonl").open("x") as availability,
    ):
        for _, trials_iter in groupby(plan, key=lambda t: t.experiment.key):
            trials = list(trials_iter)
            try:
                runtime = load_models(trials[0].experiment, study, backend)
            except NotImplementedError as error:
                counts["unsupported"] += len(trials)
                availability.write(
                    json.dumps(
                        {
                            "configuration": trials[0].experiment.key,
                            "status": "unsupported",
                            "reason": str(error),
                        }
                    )
                    + "\n"
                )
                continue
            try:
                references = {}
                for trial in trials:
                    warmup_text = study.get("warmup_prompt")
                    if warmup_text and any(format_prompt(prompt) == warmup_text for prompt in prompts):
                        raise ValueError("The separate warm-up prompt overlaps the timed manifest")
                    if warmup_text and study["warmup_repetitions"]:
                        warm_prefix = runtime.encode(warmup_text, study["thinking"])
                        warm_budget = generation_budget(study, len(warm_prefix), study.get("warmup_max_new_tokens"))
                        for _ in range(study["warmup_repetitions"]):
                            if phase == "profile":
                                _profile(runtime, trial, warm_prefix)
                            else:
                                runtime.generate(trial.experiment, warm_prefix, trial.schedule, warm_budget)
                    for prompt in prompts:
                        preparation_error = None
                        prompt_tokens = budget = None
                        try:
                            prefix = runtime.encode(format_prompt(prompt), study["thinking"])
                            prompt_tokens = len(prefix)
                            requested = prompt.get("max_new_tokens") if study.get("per_prompt_budget") else None
                            budget = generation_budget(study, prompt_tokens, requested)
                            if phase == "profile" and study.get("max_seq_len") is not None:
                                if prompt_tokens + trial.verification_width + 1 > study["max_seq_len"]:
                                    raise ValueError(
                                        "Profile width plus prompt and bonus exceeds max_seq_len"
                                    )
                            if (
                                trial.experiment.compares_to_bf16
                                # `bf16_reference = false` skips the diagnostic where
                                # a second copy of the target does not fit beside the
                                # mode's own servers (`direct` at 32B under ~140 GB).
                                and study.get("bf16_reference", True)
                                and prompt["prompt_id"] not in references
                            ):
                                reference = runtime.generate(
                                    Experiment(trial.experiment.model, "bf16_ar"),
                                    prefix,
                                    Schedule(),
                                    budget,
                                )
                                references[prompt["prompt_id"]] = reference.token_ids
                            for _ in range(0 if warmup_text else study["warmup_repetitions"]):
                                if phase == "profile":
                                    _profile(runtime, trial, prefix)
                                else:
                                    runtime.generate(
                                        trial.experiment,
                                        prefix,
                                        trial.schedule,
                                        budget,
                                    )
                        except Exception as error:
                            preparation_error = f"{type(error).__name__}: {error}"
                        for repetition in range(study["timed_repetitions"]):
                            row = {
                                "schema_version": 1,
                                **provenance,
                                "phase": phase,
                                "experiment_id": trial.experiment.id,
                                "trial": trial.to_dict(),
                                "prompt_id": prompt["prompt_id"],
                                "dataset": prompt["dataset"],
                                "split": prompt["split"],
                                "repetition": repetition,
                                "expected_repetitions": study["timed_repetitions"],
                                "backend": runtime.metadata,
                                "prompt_tokens": prompt_tokens,
                                "generation_budget": budget,
                                "max_seq_len": study.get("max_seq_len"),
                                "correct": None,
                                "exact_match": None,
                                "completion": "",
                                "token_ids": [],
                                "cap_hit": False,
                            }
                            start = perf_counter()
                            try:
                                if preparation_error:
                                    row["latency_s"] = None
                                    row["error_phase"] = "preparation"
                                    raise RuntimeError(preparation_error)
                                runtime.reset_peak_memory()
                                runtime.synchronize()
                                if phase == "profile":
                                    row.update(_profile(runtime, trial, prefix))
                                else:
                                    generation = runtime.generate(
                                        trial.experiment,
                                        prefix,
                                        trial.schedule,
                                        budget,
                                    )
                                    row.update(asdict(generation))
                                    row["completion"] = runtime.decode(generation.token_ids)
                                    row["completion_tokens"] = len(generation.token_ids)
                                    row["tokens_per_second"] = (
                                        len(generation.token_ids) / generation.latency_s
                                    )
                                    if (
                                        trial.experiment.compares_to_bf16
                                        and prompt["prompt_id"] in references
                                    ):
                                        # Diagnostic, not a failure: delta = 0 commits only
                                        # BF16-verified argmax tokens, but a block verify pass
                                        # and separately launched token-by-token decoding can
                                        # break near-ties differently (README, Known limits).
                                        # At delta > 0 it measures the drift being traded.
                                        reference = references[prompt["prompt_id"]]
                                        row["exact_match"] = generation.token_ids == reference
                                        row["divergence_index"] = first_divergence(
                                            generation.token_ids, reference
                                        )
                                    row["correct"] = grade(prompt, row["completion"])
                                row["status"] = "ok"
                            except Exception as error:
                                runtime.synchronize()
                                row.update(
                                    status="error",
                                    correct=False,
                                    error=f"{type(error).__name__}: {error}",
                                )
                                row.setdefault("latency_s", perf_counter() - start)
                            row["peak_memory_bytes"] = runtime.peak_memory_bytes()
                            counts[row["status"]] += 1
                            records.write(json.dumps(row, allow_nan=False) + "\n")
                            records.flush()
                            if row["status"] == "error" and study.get("stop_on_error"):
                                raise RuntimeError(f"{row['prompt_id']}: {row['error']}")
            finally:
                runtime.close()
    write_json(destination / "summary.json", counts)
    return counts


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--study", default="configs/study.toml")
    commands = root.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="Expand a study without loading any models")
    plan.add_argument("--phase", choices=["profile", "tune", "evaluation"], required=True)
    plan.add_argument("--model", action="append", help="Repeat to select model keys")
    plan.add_argument("--mode", action="append", choices=sorted(MODES))
    plan.add_argument("--locks", help="JSON schedules selected from calibration")
    plan.add_argument("--output", required=True)

    data = commands.add_parser("prepare-data", help="Split local benchmark JSONL exports")
    data.add_argument("--gsm8k", required=True)
    data.add_argument("--humaneval", required=True)
    data.add_argument("--output", default="data/manifests")

    bench = commands.add_parser("run", help="Run a plan with a backend adapter")
    bench.add_argument("--plan", required=True)
    bench.add_argument("--manifest", required=True)
    bench.add_argument(
        "--backend", required=True, choices=["toy", "huggingface", "torch", "sglang"]
    )
    bench.add_argument("--output", required=True, help="A new run directory")

    for command, help_text in (
        ("lock", "Select exact schedules from calibration runs"),
        ("analyze", "Compare held-out runs with their BF16 baselines"),
    ):
        child = commands.add_parser(command, help=help_text)
        child.add_argument("--records", nargs="+", required=True)
        child.add_argument("--output", required=True)

    export = commands.add_parser(
        "export-humaneval", help="Export one config for external execution"
    )
    export.add_argument("--records", required=True)
    export.add_argument("--manifest", required=True)
    export.add_argument("--output", required=True)

    grades = commands.add_parser("import-humaneval", help="Attach externally executed test results")
    grades.add_argument("--records", required=True)
    grades.add_argument("--grades", required=True)
    grades.add_argument("--output", required=True)

    policy = commands.add_parser(
        "onpolicy", help="Measure and improve how well BF16 accepts each quantized replica"
    )
    policy.add_argument("--model", required=True, help="A key under [models] in the study")
    policy.add_argument("--manifest", required=True, help="Prompts to measure on")
    policy.add_argument(
        "--calibration", help="Prompts for calibration/distillation; may be the same manifest"
    )
    policy.add_argument("--precision", action="append", help="Default: the replica matrix")
    policy.add_argument("--device", help="cuda:0, mps or cpu; default: study or auto")
    policy.add_argument("--limit", type=int, default=8, help="Prompts per role")
    policy.add_argument("--rollout-tokens", type=int, default=128)
    policy.add_argument("--starts", type=int, default=4, help="Committed prefixes per rollout")
    policy.add_argument("--calibrate", action="store_true", help="Calibrate on BF16 rollouts")
    policy.add_argument("--distill-steps", type=int, default=0, help="0 skips distillation")
    policy.add_argument("--lr", type=float, default=1e-5)
    policy.add_argument("--optimizer", default="Adam", choices=["Adam", "SGD"])
    policy.add_argument("--save", help="Directory for <model>-<precision>.safetensors")
    policy.add_argument("--output", required=True)

    smoke = commands.add_parser(
        "smoke", help="Exercise every decoding condition on synthetic models"
    )
    smoke.add_argument("--output", default="runs/smoke")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    study = load_study(args.study)
    if args.command == "plan":
        if args.model:
            study["models"] = {key: study["models"][key] for key in args.model}
        locks = json.loads(Path(args.locks).read_text()) if args.locks else None
        plan = build_plan(study, args.phase, locks, args.mode)
        write_jsonl(args.output, [trial.to_dict() for trial in plan])
        print(f"Wrote {len(plan)} trials to {args.output}; no models loaded.")
    elif args.command == "prepare-data":
        prepare(args.gsm8k, args.humaneval, args.output, study)
        print(f"Wrote calibration/evaluation manifests to {args.output}.")
    elif args.command == "run":
        plan = [Trial.from_dict(row) for row in read_jsonl(args.plan)]
        counts = run(plan, read_jsonl(args.manifest), study, args.backend, args.output)
        print(json.dumps(counts))
        if counts["error"] or not counts["ok"]:
            raise SystemExit("Run did not complete successfully; inspect the output records.")
    elif args.command in {"lock", "analyze"}:
        rows = [row for path in args.records for row in read_jsonl(path)]
        result = lock_schedules(rows) if args.command == "lock" else summarize(rows, study)
        write_json(args.output, result)
        print(f"Wrote {args.output}.")
    elif args.command == "export-humaneval":
        export_humaneval(args.records, args.manifest, args.output)
    elif args.command == "import-humaneval":
        import_humaneval(args.records, args.grades, args.output)
    elif args.command == "onpolicy":
        from steve.onpolicy import run_onpolicy, table

        if Path(args.output).exists():  # Fail before the GPU work, not after it.
            raise SystemExit(f"{args.output} already exists; choose a fresh --output path.")
        measured = read_jsonl(args.manifest)
        calibration = read_jsonl(args.calibration) if args.calibration else []
        if args.calibration == args.manifest:  # One manifest: alternate rows, never both.
            calibration, measured = measured[::2], measured[1::2]

        def spread(rows):  # Evenly spaced, so every dataset in the manifest is represented.
            return rows[:: max(1, len(rows) // args.limit)][: args.limit]

        result = run_onpolicy(
            study,
            args.model,
            spread(measured),
            spread(calibration),
            args.precision,
            device=args.device,
            calibrate=args.calibrate,
            distill_steps=args.distill_steps,
            lr=args.lr,
            optimizer=args.optimizer,
            rollout_tokens=args.rollout_tokens,
            starts=args.starts,
            save=args.save,
        )
        write_json(args.output, result)
        print(table(result))
        print(f"Wrote {args.output}. Emulated quantization: no speed claim.")
    elif args.command == "smoke":
        study = copy.deepcopy(study)
        study.update(max_new_tokens=32, timed_repetitions=1, warmup_repetitions=0)
        plan = []
        for experiment in configurations(study):
            deltas = study["matrix"]["deltas"] if experiment.mode in OUTER_MODES else [0.0]
            plan.extend(
                Trial(replace(experiment, delta=d), Schedule(4, 8, 2), "smoke") for d in deltas
            )
        prompts = [
            {
                "prompt_id": f"synthetic/{i}",
                "dataset": "synthetic",
                "split": "smoke",
                "prompt": text,
            }
            for i, text in enumerate(("hello", "rollback check"))
        ]
        counts = run(plan, prompts, study, "toy", args.output)
        print(json.dumps(counts))
        if counts["error"]:
            raise SystemExit("Smoke failed; inspect records.jsonl")
        print("Synthetic correctness smoke passed. These timings are not benchmark results.")


if __name__ == "__main__":
    main()
