"""Launch real STEVE measurements in a personal Modal workspace."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
from uuid import uuid4

from scripts import live_inputs as inputs, prepare_l40s as prep
from sglang_engine import exp2_runner as engine
from steve.utils import read_jsonl, write_json

TARGETS = ("demo", "main", "baselines", "accuracy", "slack", "buffer", "batch",
           "precision", "profiling", "models", "all")
DEMO_ARMS = ("bf16", "direct_d0", "hier_d0", "hier_d1")
MAIN_ARMS = (*DEMO_ARMS, "direct_d1")
BATCHES = (1, 2, 4, 8)
DELTAS = (0.0, 0.5, 1.0)


@dataclass(frozen=True)
class Job:
    name: str
    panel: str = prep.STANDARD
    mode: str = "table1"
    subset: tuple[str, ...] = ()
    sweep: str | None = None
    grade: bool = False

    def arms(self):
        if self.mode == "profile":
            return {}
        if self.mode == "batch":
            return engine.batch_arms(BATCHES, DELTAS)
        if self.sweep:
            return engine.sweep_arms(self.sweep)
        arms = engine.table1_arms()
        return {name: arms[name] for name in self.subset} if self.subset else arms

    def command(self, remote):
        if self.mode == "profile":
            return (f"-m sglang_engine.profile --study {prep.STUDY} --model qwen3_8b "
                    f"--manifest {self.panel} --prompts 4 --replica-precision nvfp4 "
                    f"--hbm-gb-per-s 864 --output {remote}/profile.json")
        args = ["-m", "sglang_engine.exp2_runner", self.mode, "--study", prep.STUDY,
                "--manifest", self.panel, "--output", remote]
        if self.subset:
            args.extend(["--arms", ",".join(self.subset)])
        if self.sweep:
            args.extend(["--sweep", self.sweep])
        if self.mode == "batch":
            args.extend(["--batches", ",".join(map(str, BATCHES)), "--deltas", ",".join(map(str, DELTAS))])
        return shlex.join(args)


def jobs(target):
    if target == "demo":
        return [Job("demo", inputs.DEMO, subset=DEMO_ARMS)]
    if target in ("main", "baselines"):
        return [Job(target, subset=MAIN_ARMS if target == "main" else ())]
    if target in ("accuracy", "all"):
        # All twelve baselines include all five headline methods. Do not time them twice.
        subset = MAIN_ARMS if target == "accuracy" else ()
        tasks = [Job("standard", subset=subset, grade=True),
                 Job("untouched", inputs.OOD, subset=subset, grade=True)]
        if target == "all":
            for study in ("slack", "buffer", "batch", "precision", "profiling"):
                tasks.extend(jobs(study))
            tasks.append(Job("batch-untouched", inputs.OOD, "batch"))
        return tasks
    if target == "batch":
        return [Job("batch", mode="batch")]
    if target == "profiling":
        return [Job("profiling", prep.CALIBRATION, "profile")]
    if target in ("slack", "buffer", "precision"):
        return [Job(name, sweep=name) for name in engine.SWEEPS if name.startswith(target)]
    raise ValueError(f"No live runner for {target}")


def retrieve(volume, remote, local, job, manifest):
    """Get just the requested run's summaries and measured rows, never warmups or traces."""
    local.mkdir()

    def download(name):
        path = local / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            for chunk in volume.read_file(f"/{remote}/{name}"):
                stream.write(chunk)
        return path

    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if job.mode == "profile":
        result = json.loads(download("profile.json").read_text())
        if (result["manifest_sha256"] != digest or result["model"] != engine.MODEL
                or result["replica_precision"] != "nvfp4"
                or any(result["backend"][role]["synthetic"] is not False
                       or result["backend"][role]["backend"] != "sglang"
                       for role in ("target", "replica"))):
            raise ValueError("Returned profile does not match the requested run")
        return result
    result = json.loads(download("summary.json").read_text())
    arms = job.arms()
    if result["manifest_sha256"] != digest or result["arms"] != list(arms):
        raise ValueError("Returned run does not match the requested manifest or methods")
    prompts = read_jsonl(manifest)
    if job.mode == "batch":
        prompts = engine.select_batch_panel(prompts, block_unit=max(BATCHES))
    for name, arm in arms.items():
        records = read_jsonl(download(f"{name}/records.jsonl"))
        groups = json.loads(download(f"{name}/groups.json").read_text()) if job.mode == "batch" else None
        engine.validate_arm_records(arm, prompts, records, digest, groups)
    return result


def execute(target, tasks, out, run_id):
    import modal
    from scripts import live_report

    print(f"Paid Modal run: {run_id} → {out}", flush=True)
    volume = modal.Volume.from_name(prep.VOLUME, environment_name="main", create_if_missing=True)
    volume.hydrate()
    files = inputs.build_panels(out, {job.panel for job in tasks})
    inputs.sync_panels(volume, files)
    manifest = {
        "target": target, "gpu": "L40S", "volume": prep.VOLUME, "run": run_id,
        "panels": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()},
        "commands": {job.name: job.command(f"runs/{run_id}/{job.name}") for job in tasks},
    }
    write_json(out / "run.json", manifest)
    inputs.ensure_checkpoints(volume, precision=target in ("precision", "all"))
    grades = {}
    for job in tasks:
        remote, local = f"runs/{run_id}/{job.name}", out / job.name
        prep.run_modal(["run", "--env", "main", "scripts/modal_b200.py::serve",
                        "--command", manifest["commands"][job.name]])
        result = retrieve(volume, remote, local, job, files[job.panel])
        if job.mode == "profile":
            live_report.profile(local, result)
            continue
        live_report.timing(local, job, result)
        if job.grade:
            from tools.plot_exp2_mlsys import grade_run_code_tasks

            print("Grading code in network-isolated Modal CPU containers.", flush=True)
            grade_run_code_tasks(local, files[job.panel])
            grades[job.name] = live_report.task_scores(local, job.arms())
            if len(grades) == 2:
                live_report.accuracy(out, grades)
    print(f"Local results: {out}\nModal: {prep.VOLUME} /runs/{run_id}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--dry-run", action="store_true", help="Preview only; no network, output or cost")
    parser.add_argument("--output", type=Path, help="New local directory; defaults to results/<unique-run>")
    args = parser.parse_args(argv)
    if args.target == "models":
        if args.output:
            parser.error("models is a reference-only report to stdout; redirect it to save a copy")
        import sys
        print("Reference only: four-model transfer needs separate historical patches and gated "
              "weights. No inference. See docs/reproduction.md.", file=sys.stderr)
        if not args.dry_run:
            from experiments import main_results
            from experiments._tables import DATA, write
            write(sys.stdout, main_results.table(DATA))
        return

    tasks = jobs(args.target)
    if args.target == "all":
        print("All supported Qwen3-8B studies; excludes historical four-model transfer and FP8.")
    if args.dry_run:
        print("DRY RUN — no jobs, downloads or changes. Live runs use Modal main / L40S.")
        print("Build locked manifests; create/reuse tinyml-experiments; upload missing panels.")
        if any(job.panel == inputs.OOD for job in tasks):
            print("Building a missing Untouched panel includes paid Modal CPU validation.")
        for name, command in prep.checkpoint_jobs(precision_sweep=args.target in ("precision", "all")):
            print(f"Prepare if missing [{name}]: {command[-1]}")
        for job in tasks:
            print(f"[{job.name}] {job.command('runs/RUN_ID/' + job.name)}")
            if job.grade:
                print("  Grade this panel's code completions on isolated Modal CPUs.")
        print("Retrieve timed measurements and write local CSV and PNG reports.")
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{args.target}-{stamp}-{uuid4().hex[:10]}"
    out = args.output or Path("results") / run_id
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"{out} exists; choose a new --output directory")
    execute(args.target, tasks, out, run_id)


if __name__ == "__main__":
    main()
