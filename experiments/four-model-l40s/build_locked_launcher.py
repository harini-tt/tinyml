"""Build the detached, pass-gated Modal launcher in the prepared checkout."""

import argparse
from pathlib import Path

PIPELINE = r'''
locked_app = modal.App("tinyml-l40s-locked-panel")
LOCKED_MODELS = {"qwen3-8b", "qwen3-4b", "llama31-8b", "gemma4-12b"}
if modal.is_local():
    locked_image = serve_image.add_local_file(
        LOCAL / "summarize_locked_panel.py", str(REMOTE / "summarize_locked_panel.py")
    ).add_local_dir(
        LOCAL / "tools", str(REMOTE / "tools"),
        ignore=["__pycache__", "**/__pycache__", "**/*.pyc"],
    )
else:
    locked_image = None


def run_locked(model: str, *, gated: bool):
    import json
    import re

    if model not in LOCKED_MODELS or gated != (model == "llama31-8b"):
        raise ValueError("Choose a model with the appropriate public or Llama entry point")
    install_sglang_plugin()
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if hardware != ["NVIDIA L40S"]:
        raise RuntimeError(f"Expected one L40S, got {hardware}")

    study = f"study.pilot-{model}-one-server-locked"
    trace_study = f"{study}-trace.toml"
    trace_route = re.search(
        r'^TINYML_HIER_TRACE = "(/storage/results/[^"/]+\.jsonl)"$',
        (REMOTE / trace_study).read_text(), re.M,
    )
    if trace_route is None:
        raise RuntimeError("Expected one trace path under the shared results directory")
    trace_events = Path(trace_route[1])
    prefix = trace_events.stem.removesuffix("-verifier")
    stages = (
        ("smoke", f"{study}.toml", f"pilot-{model}-locked-cap-smoke.jsonl",
         "pilot-locked-cap-smoke-manifest.jsonl", 2),
        ("timing", f"{study}.toml", f"pilot-{model}-one-server-panel.jsonl",
         "pilot-locked-panel.jsonl", 592),
        ("trace", trace_study, f"pilot-{model}-one-server-locked-trace.jsonl",
         "pilot-locked-panel.jsonl", 296),
    )

    volume.reload()
    if model == "gemma4-12b":
        from sglang_engine.gemma_replica import SERVING, stage_replica
        if not SERVING.is_dir():
            stage_replica(SERVING)

    for stage, config, plan, manifest, expected in stages:
        volume.reload()
        output = f"runs/{prefix}-{stage}"
        summary = STORAGE / output / "summary.json"
        if not summary.is_file():
            if stage == "trace" and trace_events.exists():
                for index in range(1, 1000):
                    archived = trace_events.with_suffix(f".interrupted-{index}.jsonl")
                    if not archived.exists():
                        trace_events.rename(archived)
                        volume.commit()
                        break
                else:
                    raise RuntimeError("Too many existing partial trace files")
            print(f"{model}: starting {stage}", flush=True)
            execute(
                f"run.py --study {config} run --plan {plan} --manifest {manifest} "
                f"--backend sglang --output {output}"
            )
        counts = json.loads(summary.read_text())
        if counts != {"ok": expected, "error": 0, "unsupported": 0}:
            raise RuntimeError(f"{model} {stage} did not complete: {counts}")
        print(f"{model}: {stage} passed with {expected} successful rows", flush=True)

    report = STORAGE / "results" / f"{prefix}-summary.json"
    if not report.exists():
        result = subprocess.check_output([
            sys.executable, str(REMOTE / "summarize_locked_panel.py"), str(REMOTE),
            str(STORAGE / "runs" / f"{prefix}-timing" / "records.jsonl"),
            str(STORAGE / "runs" / f"{prefix}-trace" / "records.jsonl"),
            str(trace_events),
        ], cwd=REMOTE, text=True)
        json.loads(result)
        with report.open("x") as output:
            output.write(result)
        volume.commit()
    print(f"{model}: report saved to {report}", flush=True)


@locked_app.function(
    image=locked_image, gpu=GPU, cpu=8, memory=SERVE_MEMORY,
    volumes={str(STORAGE): volume}, timeout=3 * 60 * 60, max_containers=1,
)
def public_model(model: str):
    run_locked(model, gated=False)


@locked_app.function(
    image=locked_image, gpu=GPU, cpu=8, memory=SERVE_MEMORY,
    secrets=[modal.Secret.from_name("tinyml-llama-hf", required_keys=["HF_TOKEN"])],
    volumes={str(STORAGE): volume}, timeout=3 * 60 * 60, max_containers=1,
)
def llama_model():
    run_locked("llama31-8b", gated=True)
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    source = (args.checkout / "modal_one_server_retest.py").read_text()
    if not source:
        raise ValueError("Missing the saved base Modal launcher")
    (args.checkout / "modal_locked_panel.py").write_text(source.rstrip() + "\n\n" + PIPELINE.lstrip())


if __name__ == "__main__":
    main()
