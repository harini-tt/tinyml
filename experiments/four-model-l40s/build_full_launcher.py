"""Extend the locked-panel launcher with sequential full-split shards per model."""

import argparse
from pathlib import Path

EXTENSION = r'''
full_app = modal.App("tinyml-l40s-full-splits")
if modal.is_local():
    full_image = locked_image
    for name in ("summarize_full_extension.py", "full-split-map.json"):
        full_image = full_image.add_local_file(LOCAL / name, str(REMOTE / name))
else:
    full_image = None


def run_full_shard(model, shard):
    import json
    from config import load_study, split_counts

    if model not in LOCKED_MODELS or shard not in ("s1", "s2"):
        raise ValueError("Unrecognized full-split model or shard")
    install_sglang_plugin()
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if devices != ["NVIDIA L40S"]:
        raise RuntimeError(f"Expected one L40S, got {devices}")

    volume.reload()
    if model == "gemma4-12b":
        from sglang_engine.gemma_replica import SERVING, stage_replica
        if not (SERVING / "processor_config.json").is_file():
            stage_replica(SERVING)

    prefix = f"fourmodel-full-v1-{model}-{shard}"
    config = f"study.pilot-{model}-one-server-full-v1-{shard}"
    manifest = f"pilot-full-v1-{shard}-manifest.jsonl"
    count = sum(split_counts(load_study(REMOTE / f"{config}.toml"), "evaluation").values())
    events = STORAGE / "results" / f"{prefix}-verifier.jsonl"
    stages = (
        ("timing", f"{config}.toml", f"pilot-{model}-one-server-panel.jsonl", 2 * count),
        ("trace", f"{config}-trace.toml", f"pilot-{model}-one-server-locked-trace.jsonl", count),
    )
    for stage, study, plan, expected in stages:
        volume.reload()
        output = f"runs/{prefix}-{stage}"
        summary = STORAGE / output / "summary.json"
        if not summary.is_file():
            if stage == "trace" and events.exists():
                for n in range(1, 1000):
                    archived = events.with_suffix(f".interrupted-{n}.jsonl")
                    if not archived.exists():
                        events.rename(archived)
                        volume.commit()
                        break
                else:
                    raise RuntimeError("Too many interrupted trace files")
            print(f"{model} {shard}: starting {stage} on {count} prompts", flush=True)
            execute(f"run.py --study {study} run --plan {plan} --manifest {manifest} "
                    f"--backend sglang --output {output}")
        actual = json.loads(summary.read_text())
        if actual != {"ok": expected, "error": 0, "unsupported": 0}:
            raise RuntimeError(f"{model} {shard} {stage} did not complete: {actual}")
        print(f"{model} {shard}: {stage} complete with {expected} successful rows", flush=True)


@full_app.function(
    image=full_image, gpu=GPU, cpu=8, memory=SERVE_MEMORY,
    volumes={str(STORAGE): volume}, timeout=3 * 60 * 60, max_containers=1,
)
def public_shard(model: str, shard: str):
    if model == "llama31-8b":
        raise ValueError("Use the Llama entry point")
    run_full_shard(model, shard)


@full_app.function(
    image=full_image, gpu=GPU, cpu=8, memory=SERVE_MEMORY,
    secrets=[modal.Secret.from_name("tinyml-llama-hf", required_keys=["HF_TOKEN"])],
    volumes={str(STORAGE): volume}, timeout=3 * 60 * 60, max_containers=1,
)
def llama_shard(shard: str):
    run_full_shard("llama31-8b", shard)


@full_app.function(
    image=full_image, cpu=1, memory=4096,
    volumes={str(STORAGE): volume}, timeout=7 * 60 * 60, max_containers=1,
)
def full_pipeline(model: str):
    import json

    if model not in LOCKED_MODELS:
        raise ValueError("Unknown model")
    for shard in ("s1", "s2"):
        if model == "llama31-8b":
            llama_shard.remote(shard)
        else:
            public_shard.remote(model, shard)

    volume.reload()
    report = STORAGE / "results" / f"fourmodel-full-v1-{model}-summary.json"
    if not report.exists():
        result = subprocess.check_output([
            sys.executable, str(REMOTE / "summarize_full_extension.py"),
            str(STORAGE), model, str(REMOTE / "full-split-map.json")
        ], cwd=REMOTE, text=True)
        json.loads(result)
        with report.open("x") as output:
            output.write(result)
        volume.commit()
    print(f"{model}: full-split report saved to {report}", flush=True)
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    source = (args.checkout / "modal_locked_panel.py").read_text()
    (args.checkout / "modal_full_splits.py").write_text(source.rstrip() + "\n\n" + EXTENSION.lstrip())


if __name__ == "__main__":
    main()
