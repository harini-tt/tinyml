"""Preview or build the four Qwen3-8B checkpoints in a fresh Modal volume."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
STUDY = "experiments/studies/study.exp2.l40s.toml"
VOLUME = "tinyml-experiments"
STANDARD = "data/manifests/standard_v1.jsonl"
CALIBRATION = "data/manifests/quantcal.jsonl"
TOKENS = "runs/q276/tokens.jsonl"
REPLICA = "checkpoints/sglang/qwen3_8b-replica-nvfp4-a16-q276"


def commands(*, precision_sweep=False):
    """Standalone preparation also creates the volume and uploads the panels."""
    yield "volume", ["volume", "create", "--env", "main", VOLUME]
    for name, path in (("standard", STANDARD), ("calibration", CALIBRATION)):
        yield name, ["volume", "put", "--env", "main", VOLUME, path, f"/{path}"]
    yield from checkpoint_jobs(precision_sweep=precision_sweep)


def checkpoint_jobs(*, precision_sweep=False):
    """Keep the rollout, export and conversion jobs sequential across the two images."""
    def job(image, command):
        return ["run", "--env", "main", f"scripts/modal_b200.py::{image}", "--command", command]

    # The BF16 arm needs no draft or replica checkpoint. Use its full records, not smoke rows.
    yield "bf16", job("serve", f"-m sglang_engine.exp2_runner table1 --study {STUDY} "
                       f"--manifest {CALIBRATION} --arms bf16 --output runs/q276")
    prepare = f"-m sglang_engine.prepare --study {STUDY}"
    yield "tokens", job("serve", f"{prepare} rollouts --model qwen3_8b "
                         f"--records runs/q276/bf16/records.jsonl --manifest {CALIBRATION} "
                         f"--output {TOKENS}")
    yield "replica", job("quantize", f"{prepare} replica --model qwen3_8b --precision nvfp4 "
                          f"--nvfp4-activations bf16 --algorithm gptq --calibration {TOKENS} "
                          "--samples 276 --max-seq-length 1024 --tag q276-rebuilt")
    yield "head", job("quantize", f"-m tools.engaging.head_variant {REPLICA}-rebuilt "
                       f"{REPLICA}-lmhead-w8 --precision int8")
    for precision in ("int4", "int8"):
        yield precision, job("quantize", f"{prepare} drafter --model qwen3_8b --precision {precision}")
        if precision_sweep:
            yield f"replica-{precision}", job(
                "quantize",
                f"{prepare} replica --model qwen3_8b --precision {precision} --algorithm gptq "
                f"--calibration {TOKENS} --samples 276 --max-seq-length 1024 --tag q276-rebuilt",
            )


def check_manifests():
    lock = ROOT / "data/manifests/standard_v1.lock.json"
    if not lock.is_file() or not all((ROOT / p).is_file() for p in (STANDARD, CALIBRATION)):
        raise SystemExit("First run: uv run --locked python -m tools.build_standard")
    standard = json.loads(lock.read_text())["manifest_sha256"]
    calibration = json.loads((ROOT / "tools/engaging/panel-lock.json").read_text())["panels"]["quantcal"]
    for path, expected in ((STANDARD, standard), (CALIBRATION, calibration)):
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{path} does not match its lock; refusing to upload.")


def run_modal(command):
    cli = ["uv", "run", "--locked", "modal", *command]
    print(f"TINYML_GPU=L40S {shlex.join(cli)}", flush=True)
    subprocess.run(cli, cwd=ROOT, env={**os.environ, "TINYML_GPU": "L40S"}, check=True)


def main(argv=None):
    steps = list(commands())
    names = [name for name, _ in steps]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Upload manifests and start paid L40S jobs")
    mode.add_argument("--dry-run", action="store_true", help="Print commands only (default)")
    parser.add_argument("--start-at", choices=names, default=names[0], help="Skip already completed steps")
    args = parser.parse_args(argv)
    if args.execute:
        check_manifests()
    else:
        print("Preview only. --execute creates remote resources and incurs GPU charges.")
    for name, command in steps[names.index(args.start_at):]:
        print(f"[{name}]", end=" ", flush=True)
        if args.execute:
            run_modal(command)
        else:
            print("TINYML_GPU=L40S uv run --locked modal", shlex.join(command))


if __name__ == "__main__":
    main()
