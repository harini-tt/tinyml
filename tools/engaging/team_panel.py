"""Matched A6000 replication and single-benchmark middle-replica precision study."""

import argparse
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from data import read_jsonl, write_json
from run import run
from sglang_engine import CHECKPOINTS
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging.middle_precision import CALIBRATION_SHA
from tools.engaging.trace_metrics import summarize
from tools.engaging_bench import (
    MAN,
    METHODS,
    MODEL,
    TARGET,
    check_records,
    configuration,
    digest,
    identity,
    monitor_gpu,
    qualify_arms,
    panel,
)
from tools.engaging_stats import comparison


@dataclass(frozen=True)
class Arm:
    name: str
    method: str
    precision: str
    delta: float
    width: int

    @property
    def hierarchical(self):
        return self.method.startswith("hier-")


def arms(suite):
    exact = Arm("direct-0", "dflash", "bf16", 0, 16)
    plain = Arm("target", "bf16", "bf16", 0, 16)
    if suite == "middle-factorial":
        result = [plain, exact, Arm("direct-1", "dflash-relaxed", "bf16", 1, 16)]
        # Alternate which precision runs first and interleave both gap and width.
        for delta, width, levels in (
            (0, 48, ("int4", "int8")),
            (1, 64, ("int8", "int4")),
            (0, 64, ("int8", "int4")),
            (1, 48, ("int4", "int8")),
        ):
            method = "hier-relaxed" if delta else "hier-exact"
            result.extend(Arm(f"{p}-d{delta}-k{width}", method, p, delta, width) for p in levels)
        return result
    if suite == "buffers":
        return [
            plain,
            Arm("direct-1", "dflash-relaxed", "bf16", 1, 16),
            *(
                Arm("hier-k" + str(w), "hier-relaxed", "nvfp4", 1, w)
                for w in (48, 16, 96, 32, 64)
            ),
        ]
    if suite == "ifeval":
        return [
            plain,
            exact,
            Arm("direct-1", "dflash-relaxed", "bf16", 1, 16),
            *(
                Arm(
                    "hier-" + str(d),
                    "hier-exact" if d == 0 else "hier-relaxed",
                    "nvfp4",
                    d,
                    64,
                )
                for d in (0, 0.25, 0.5, 1)
            ),
        ]
    if suite in ("middle", "middle-fp8", "dense"):
        levels = {
            "middle": ("int4", "nvfp4", "int8"),
            "middle-fp8": ("int4", "nvfp4", "int8", "fp8"),
            "dense": ("nvfp4", "bf16"),
        }[suite]
        # Compare bits within a fixed policy, then reverse the precision order.
        return [
            plain,
            exact,
            *(Arm(p + "-0", "hier-exact", p, 0, 48) for p in levels),
            Arm("direct-1", "dflash-relaxed", "bf16", 1, 16),
            *(Arm(p + "-1", "hier-relaxed", p, 1, 64) for p in reversed(levels)),
        ]
    result = [plain, Arm("unchecked", "replica-dflash", "nvfp4", 0, 16)]
    for d in (0, 0.25, 0.5, 1):
        key = str(d)
        result.extend(
            [
                Arm(
                    "direct-" + key,
                    "dflash" if not d else "dflash-relaxed",
                    "bf16",
                    d,
                    16,
                ),
                Arm(
                    "hier-" + key,
                    "hier-exact" if not d else "hier-relaxed",
                    "nvfp4",
                    d,
                    64,
                ),
            ]
        )
    result.append(Arm("hier-exact48", "hier-exact", "nvfp4", 0, 48))
    return result


def tasks(suite):
    if suite == "ifeval":
        source = MAN / "team-ifeval.jsonl"
        if (
            digest(source)
            != "d23f93f9894435efa535859dc232c3191afe8337a4322dc840fc14345904c031"
        ):
            raise ValueError("IFEval prompts changed")
        return read_jsonl(source)
    if suite == "chat":
        chat_file = MAN / "team-chat40.jsonl"
        if (
            digest(chat_file)
            != "0604c86040ca56c5c5dbf6886f837f858198ea6ed5483757d8b0086d1c036c89"
        ):
            raise ValueError("MT-Bench prompts changed")
        rows = read_jsonl(chat_file)
        if (
            len(rows) != 40
            or len({r["prompt_id"] for r in rows}) != 40
            or {r["dataset"] for r in rows} != {"chat"}
        ):
            raise ValueError("Expected the locked 40-prompt MT-Bench first-turn panel")
        return rows
    rows = panel("evaluation")
    return (
        [r for r in rows if r["dataset"] == "gsm8k"]
        if suite in ("middle", "middle-fp8", "middle-factorial", "dense", "buffers")
        else rows
    )


def model_path(state, parent, precision):
    return (
        state / "nov29-middle" / precision if precision in ("int4", "int8", "fp8") else parent
    )


def setup(a, suite, root, parent, gpu, phase, dest):
    smoke = phase == "guard"
    study, trial = configuration(
        a.method, "smoke-fast" if smoke else "evaluation", parent, gpu, dest
    )
    trial = replace(trial, schedule=replace(trial.schedule, buffer_cap=a.width))
    opts = study["sglang"]
    env = opts["extra_env"]
    env.update(TINYML_HIER_BUFFER=str(a.width), TINYML_HIER_DELTA=str(a.delta))
    if a.hierarchical:
        trial = replace(
            trial, experiment=replace(trial.experiment, replica_precision=a.precision)
        )
        if a.precision in ("int4", "int8", "fp8"):
            opts["checkpoints"][f"{MODEL}/replica/{a.precision}"] = str(
                model_path(root, parent, a.precision)
            )
        if phase in ("guard", "trace"):
            env.update(
                TINYML_HIER_TRACE=str(dest / "cycles.jsonl"), TINYML_HIER_MARGIN="0"
            )
    if suite == "middle-fp8" and a.hierarchical and phase == "trace":
        env["TINYML_HIER_TIMING"] = "1"
    rows = panel("smoke") if smoke else tasks(suite)
    if suite in ("chat", "ifeval"):
        # Match main's 40-per-domain Spec-Bench context/output limits. Keep a short
        # decode for smoke; exercise an actual chat prompt in its serving context.
        study["max_seq_len"] = 4096
        for flags in opts["extra_args"].values():
            if "--context-length" in flags:
                flags[flags.index("--context-length") + 1] = "4352"
        if smoke:
            rows = rows + [dict(r, max_new_tokens=12) for r in tasks(suite)[:2]]
        else:
            study["max_new_tokens"] = 1280 if suite == "ifeval" else 2048
    if not smoke:
        study["datasets"] = sorted({r["dataset"] for r in rows})
        study["evaluation_per_dataset"] = {
            d: sum(r["dataset"] == d for r in rows) for d in study["datasets"]
        }
    return study, trial, rows


def worker(a, args, phase):
    proof = json.loads((args.out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof["job"] != os.environ["SLURM_JOB_ID"]:
        raise ValueError("Smoke belongs to a different allocation")
    os.environ["TINYML_GPU_UUID"] = proof["uuid"]
    dest = args.out / phase / a.name
    study, trial, rows = setup(
        a, args.suite, args.state, args.replica, proof["gpu"], phase, dest
    )
    with monitor_gpu(dest / "gpu.csv"):
        counts = run([trial], rows, study, "sglang", str(dest / "method"))
    if counts != {"ok": len(rows), "error": 0, "unsupported": 0}:
        raise ValueError(counts)


def run_arm(a, args, phase):
    dest = args.out / phase / a.name
    dest.mkdir(parents=True)
    invoke(
        [
            "tools.engaging.team_panel",
            args.suite,
            str(args.state),
            str(args.replica),
            str(args.out),
            "--worker",
            a.name,
            phase,
        ],
        dest / "worker.log",
    )
    rows = read_jsonl(dest / "method/records.jsonl")
    meta = json.loads((dest / "method/metadata.json").read_text())
    check_records(rows, meta["prompt_ids"])
    mode = METHODS[a.method][1]
    log = (dest / "worker.log").read_text(errors="replace")
    messages = [
        s
        for s in log.splitlines()
        if "tinyml_sglang:" in s and " constructed over " in s
    ]
    if (mode == "off" and messages) or (
        mode != "off" and not any(f"(mode={mode})" in s for s in messages)
    ):
        raise ValueError(f"Wrong worker for {a.name}")
    if a.hierarchical:
        for r in rows:
            b = r["backend"]
            params = b["configured_plugin"]
            if (
                b["kernels"]["replica"]["precision"] != a.precision
                or float(params["TINYML_HIER_DELTA"]) != a.delta
                or int(params["TINYML_HIER_BUFFER"]) != a.width
                or b["kernels"]["head"]["precision"] != "bf16"
                or b["kernels"]["target"]["precision"] != "bf16"
            ):
                raise ValueError("Mismatched hierarchy, head, or target")
            argv = b["servers"]["inner"]["argv"]
            actual = argv[argv.index("--model-path") + 1]
            expected = (
                params["TINYML_HIER_TARGET"]
                if a.precision == "bf16"
                else str(model_path(args.state, args.replica, a.precision))
            )
            if actual != expected or ("--quantization" in argv) != (
                a.precision != "bf16"
            ):
                raise ValueError(f"Wrong native checkpoint for {a.name}: {actual}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "suite", choices=["chat", "middle", "middle-fp8", "middle-factorial", "dense", "acceptance", "ifeval", "buffers"]
    )
    for key in ("state", "replica", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--worker", nargs=2)
    p.add_argument("--smoke-only", action="store_true")
    args = p.parse_args()
    aa = arms(args.suite)
    if args.worker:
        key, phase = args.worker
        return worker(next(a for a in aa if a.name == key), args, phase)
    args.out.mkdir(parents=True)
    invoke(
        [
            "tools.engaging_bench",
            "smoke",
            "--out",
            str(args.out),
            "--replica",
            str(args.replica),
        ],
        args.out / "base-smoke.log",
    )
    proof = json.loads((args.out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof != identity(args.replica) or proof["calibration_label"] != "verified-q276":
        raise ValueError("Checkpoint or allocation changed after smoke")
    if args.suite in ("middle", "middle-fp8", "middle-factorial", "dense"):
        middle_gpu = os.environ.get("TINYML_TEAM_MIDDLE_GPU", "NVIDIA L40S")
        if (
            MODEL != "qwen3_8b"
            or middle_gpu not in {"NVIDIA RTX A6000", "NVIDIA L40S"}
            or proof["gpu"] != middle_gpu
        ):
            raise ValueError(f"Expected the Qwen3-8B precision sweep on {middle_gpu}")
    if args.suite in ("chat", "ifeval", "buffers"):
        expected_gpu = (
            os.environ.get("TINYML_TEAM_CHAT_GPU", "NVIDIA RTX A6000")
            if args.suite == "chat"
            else "NVIDIA RTX A6000"
        )
        if (
            expected_gpu not in {"NVIDIA RTX A6000", "NVIDIA L40S"}
            or proof["gpu"] != expected_gpu
        ):
            raise ValueError(f"Expected {expected_gpu}, observed {proof['gpu']}")
    packed = {}
    for level in sorted({a.precision for a in aa} & {"int4", "int8", "fp8"}):
        path = model_path(args.state, args.replica, level)
        receipt = json.loads((path / "middle-precision-layout.json").read_text())
        source = json.loads((path / "sglang_engine_prepare.json").read_text())
        if (
            receipt["layout"]["bits"] != {"int4": 4, "int8": 8, "fp8": 8}[level]
            or (level == "fp8" and receipt["layout"].get("dtype") != "E4M3FN")
            or receipt["layout"]["projections"] != 252
            or receipt["weights"]
            != {f.name: digest(f) for f in path.glob("*.safetensors")}
            or source["plan"]["revision"] != CHECKPOINTS[TARGET]
            or source["calibration_file_sha256"] != CALIBRATION_SHA
            or source["calibration_prompt_ids"]
            != proof["checkpoint_provenance"]["calibration_prompt_ids"]
        ):
            raise ValueError("Different packed model, calibration or layout")
        packed[level] = receipt
    expected = tasks(args.suite)
    prior = None
    if args.suite == "acceptance":
        reference = os.environ["TINYML_TEAM_FRONTIER_JOB"]
        (complete,) = (args.state / "runs" / reference).glob(
            "delta-curve-*/paired.json"
        )
        prior = complete.parent
        prior_proof = json.loads((prior / "gpu-smoke-passed.json").read_text())[
            "identity"
        ]
        if (
            prior_proof["gpu"],
            prior_proof["model_revisions"],
            prior_proof["panels"],
            prior_proof["replica"],
        ) != (
            proof["gpu"],
            proof["model_revisions"],
            proof["panels"],
            proof["replica"],
        ):
            raise ValueError(
                "Prior timings used a different GPU type, model, or manifest"
            )
        aa = [a for a in aa if a.hierarchical]
    write_json(
        args.out / "design.json",
        dict(
            script=digest(Path(__file__)),
            arms=[asdict(a) for a in aa],
            model=MODEL,
            suite=args.suite,
            gpu=proof["gpu"],
            packed=packed,
            prompt_ids=[r["prompt_id"] for r in expected],
            parent=proof["replica"],
            panel_sha=digest(
                MAN
                / {"chat": "team-chat40.jsonl", "ifeval": "team-ifeval.jsonl"}.get(
                    args.suite, "evaluation.jsonl"
                )
            ),
        ),
    )
    guard = {a.name: run_arm(a, args, "guard") for a in aa}
    # Replay every smoke history including short chat decodes in their own context.
    study, trial, guards = setup(
        aa[0], args.suite, args.state, args.replica, proof["gpu"], "guard", args.out
    )
    oracle = sglang_runtime(trial.experiment, study)
    try:
        controls = {a.name: guard[a.name] for a in aa if a.method != "replica-dflash"}
        limits = {a.name: a.delta for a in aa}
        replay = qualify_arms(
            controls, oracle, {r["prompt_id"]: r for r in guards}, policy_deltas=limits,
            dest=args.out, required=[n for n in ("target", "direct-0") if n in controls],
        )
    finally:
        oracle.close()
    aa = [a for a in aa if a.name in replay or a.method == "replica-dflash"]
    for a in aa:
        if a.hierarchical:
            replay[a.name]["trace"] = summarize(
                guard[a.name],
                read_jsonl(args.out / "guard" / a.name / "cycles.jsonl"),
                a.width,
            )["proof"]
    write_json(args.out / "arm-smoke.json", replay)
    if args.smoke_only:
        return
    if prior is not None:
        # Instrumented replay runs on its own allocation; retain separate time
        # provenance and compare every token before attributing acceptance.
        aliases = {0: "hier-d0", 0.25: "hier-d025", 0.5: "hier-d05", 1: "hier-d1"}
        for a in aa:
            name = "hier-d0-k48" if a.width == 48 else aliases[a.delta]
            file = prior / "evaluation" / name / "method/records.jsonl"
            timed = read_jsonl(file)
            check_records(timed, [r["prompt_id"] for r in expected])
            traced = run_arm(a, args, "trace")
            details = summarize(
                traced,
                read_jsonl(args.out / "trace" / a.name / "cycles.jsonl"),
                a.width,
            )
            details["reference_file"] = str(file)
            details["reference_sha256"] = digest(file)
            details["matching_timed_outputs"] = sum(
                (x["prompt_id"], x["token_ids"]) == (y["prompt_id"], y["token_ids"])
                for x, y in zip(timed, traced, strict=True)
            )
            write_json(args.out / "trace" / a.name / "acceptance.json", details)
        return
    measured = {}
    for a in aa:
        rows = run_arm(a, args, "timed")
        if [r["prompt_id"] for r in rows] != [r["prompt_id"] for r in expected]:
            raise ValueError("Wrong timed panel order")
        measured[a.name] = rows
    pairs = {}
    for a in aa:
        if a.name == "target":
            continue
        pairs[a.name + "_vs_target"] = comparison(measured["target"], measured[a.name])
        if a.hierarchical:
            other = "direct-" + str(a.delta)
            if other in measured:
                pairs[a.name + "_vs_" + other] = comparison(
                    measured[other], measured[a.name]
                )
    write_json(args.out / "paired.json", pairs)
    if args.suite == "ifeval":
        return
    for a in aa:
        if not a.hierarchical:
            continue
        traced = run_arm(a, args, "trace")
        metrics = summarize(
            traced, read_jsonl(args.out / "trace" / a.name / "cycles.jsonl"), a.width
        )
        metrics["matching_timed_outputs"] = sum(
            (x["prompt_id"], x["token_ids"]) == (y["prompt_id"], y["token_ids"])
            for x, y in zip(traced, measured[a.name], strict=True)
        )
        write_json(args.out / "trace" / a.name / "acceptance.json", metrics)


if __name__ == "__main__":
    main()
