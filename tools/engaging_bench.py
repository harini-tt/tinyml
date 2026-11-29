"""Run a six-method Engaging comparison. Every allocation must pass its CUDA smoke first.

    python -m tools.engaging_bench plan
    python -m tools.engaging_bench smoke --replica /path/to/export --out /scratch/job
    python -m tools.engaging_bench evaluation --replica /path/to/export --out /scratch/job
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

from config import Experiment, Schedule, Trial, load_study
from data import format_prompt, read_jsonl, write_json
from run import run
from sglang_engine import CHECKPOINTS, SOURCES, checkpoint_source
from tools.analyze import validate_trace_decision

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "data/manifests"
STUDIES = {"qwen3_8b": ("Qwen/Qwen3-8B", "study.hc.l40s-hier-k64-q276-d1.toml"),
           "qwen3_4b": ("Qwen/Qwen3-4B", "study.hc.l4-4b-hier-k48.toml")}
MODEL = os.environ.get("TINYML_BENCH_MODEL", "qwen3_8b")
TARGET, study_filename = STUDIES[MODEL]
BASE = ROOT / "experiments/studies" / study_filename
WARM = "Write a short paragraph explaining how dew forms on grass."
# name: (engine, plugin, delta, width). Native DFlash uses its trained block size 16.
METHODS = {
    "bf16": ("bf16_ar", "off", 0., 16),
    "dflash": ("direct", "off", 0., 16),
    "dflash-relaxed": ("direct", "relaxed", 1., 16),
    "replica-dflash": ("head_to_replica", "off", 0., 16),
    "hier-exact": ("head_to_replica", "hier", 0., 48),
    "hier-relaxed": ("head_to_replica", "hier", 1., 64),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def panel(stage):
    manifest = "calibration" if stage.startswith("smoke") or stage == "timing" else stage
    rows = read_jsonl(MAN / f"{manifest}.jsonl")
    if stage.startswith("smoke"):
        selected = []
        for dataset, short_cap in [("gsm8k", 1), ("humaneval", 2)]:
            first = [r for r in rows if r["dataset"] == dataset][:3]
            if len(first) != 3:
                raise ValueError("Smoke requires three calibration examples from each dataset")
            selected.extend([*first[:2], dict(first[2], max_new_tokens=short_cap)])
        return selected
    return rows


def prefill_arm():
    arm = os.environ.get("TINYML_PREFILL_STUDY_ARM")
    if arm not in (None, "ordinary", "seeded", "seeded-checked"):
        raise ValueError(f"Unknown prompt-cache study arm: {arm}")
    return arm


def configuration(name, stage, replica, gpu, destination):
    engine, mode, delta, width = METHODS[name]
    study = load_study(BASE)
    spec = study["models"][MODEL]
    spec.update(revision=CHECKPOINTS[spec["target"]], head_revision=CHECKPOINTS[spec["head"]])
    if name != "bf16":
        spec["head"] = checkpoint_source(spec["head"], spec["head_revision"])
    if mode == "hier":
        spec["target"] = checkpoint_source(spec["target"], spec["revision"])
    study.update(hardware=gpu, warmup_prompt=WARM, warmup_max_new_tokens=64)
    if stage.startswith("smoke"):
        study.update(max_new_tokens=96, per_prompt_budget=True)
    elif stage == "confirmation":
        study["datasets"] = ["gsm8k", "mbpp"]
    options = study["sglang"]
    if os.environ.get("TINYML_BENCH_B200_CUTEDSL") == "1":
        if gpu != "NVIDIA B200" or MODEL != "qwen3_8b":
            raise ValueError("Native Blackwell projection requires the matched B200/8B panel")
        for role in ("replica", "inner", "target_drafted"):
            args = options["extra_args"][role]
            if args.count("--fp4-gemm-backend") != 1 or args[args.index("--fp4-gemm-backend")+1] != "marlin":
                raise ValueError("Unexpected parent FP4 backend")
            args[args.index("--fp4-gemm-backend")+1] = "flashinfer_cutedsl"
    if os.environ.get("TINYML_BENCH_4B_INVARIANT") == "1":
        if MODEL != "qwen3_4b":
            raise ValueError("The L4 smoke recovery applies to the 4B checkpoint")
        for role in ("target", "target_drafted", "inner", "replica"):
            options["extra_args"].setdefault(role, []).extend([
                "--disable-radix-cache", "--attention-backend", "flashinfer", "--enable-deterministic-inference"])
    if os.environ.get("TINYML_BENCH_B200_ACTIVATIONS") == "1" and replica is not None:
        if os.environ.get("TINYML_BENCH_B200_CUTEDSL") != "1" or gpu != "NVIDIA B200":
            raise ValueError("FP4 activation comparison requires native B200")
        scheme = json.loads((Path(replica) / "sglang_engine_prepare.json").read_text())["plan"]["scheme"]
        options["nvfp4_activations"] = {"NVFP4": "fp4", "NVFP4A16": "bf16"}[scheme]
    options.setdefault("checkpoints", {})[f"{MODEL}/replica/nvfp4"] = str(replica)
    env = {"TINYML_HIER_MODE": mode, "TINYML_HIER_TARGET": spec["target"],
           "TINYML_HIER_TARGET_REVISION": spec["revision"], "TINYML_HIER_BUFFER": str(width),
           "TINYML_HIER_DELTA": str(delta)}
    if mode == "hier" and stage == "smoke":
        env.update(TINYML_HIER_TRACE=str(destination / (name + "-trace.jsonl")), TINYML_HIER_MARGIN="0")
    for role in ("target", "target_drafted", "inner"):
        options["extra_args"].setdefault(role, []).append("--enable-metrics")
    if stage == "timing" and mode == "hier":
        env["TINYML_HIER_TIMING"] = "1"
    arm = prefill_arm()
    if mode == "hier" and arm is not None:
        env["TINYML_HIER_SHARED_PREFILL"] = str(int(arm != "ordinary"))
        env["TINYML_HIER_CHECK_PREFILL_KV"] = str(int(arm == "seeded-checked"))
    options["extra_env"] = env
    study["stop_on_error"] = True
    e = Experiment(MODEL, engine, "bf16" if engine != "bf16_ar" else None,
                   "nvfp4" if engine == "head_to_replica" else None)
    phase = {"timing":"tune", "evaluation":"evaluation", "confirmation":"evaluation"}.get(stage, "smoke")
    return study, Trial(e, Schedule(16, width), phase)


@contextmanager
def monitor_gpu(path):
    """Sample clocks and power during each method to interpret cross-card timing."""
    columns = "timestamp,uuid,pstate,temperature.gpu,utilization.gpu,clocks.current.sm,clocks.current.memory,power.draw,power.limit"
    command = ["nvidia-smi", "-i", os.environ["TINYML_GPU_UUID"], "--query-gpu=" + columns,
               "--format=csv,nounits", "--loop=2"]
    with path.open("x") as output:
        process = subprocess.Popen(command, stdout=output)
        try:
            yield
        finally:
            process.terminate()
            process.wait()


def run_one(name, stage, replica, gpu, dest):
    study, trial = configuration(name, stage, replica, gpu, dest)
    prompts = panel(stage)
    telemetry = monitor_gpu(dest / (name + "-gpu.csv")) if stage in {"evaluation", "confirmation", "timing"} else nullcontext()
    with telemetry:
        counts = run([trial], prompts, study, "sglang", str(dest / name))
    if counts != {"ok": len(prompts), "error": 0, "unsupported": 0}:
        raise ValueError(f"{name} produced {counts}")
    if os.environ.get("TINYML_BENCH_B200_CUTEDSL") == "1" and name != "bf16":
        role = "inner" if METHODS[name][0]=="head_to_replica" else "target_drafted"
        for r in read_jsonl(dest/name/"records.jsonl"):
            srv = r["backend"]["servers"][role]
            if srv["resolved"]["fp4_gemm_runner_backend"] != "flashinfer_cutedsl":
                raise ValueError("B200 did not use the requested native FP4 backend")


def check_records(rows, ids):
    if Counter(r["prompt_id"] for r in rows) != Counter(ids):
        raise ValueError("Incomplete or duplicate timed prompts")
    seen = set()
    for row in rows:
        tokens = row["token_ids"]
        if (row["status"] != "ok" or row["backend"]["synthetic"] or
                not 0 < len(tokens) == row["completion_tokens"] <= row["generation_budget"] or
                not 0 < row["latency_s"] < math.inf):
            raise ValueError(f"Invalid result for {row['prompt_id']}")
        rids = row.get("request_ids", [])
        if len(rids) != 1 or not rids[0] or rids[0] in seen:
            raise ValueError("Expected a unique SGLang request ID per timed generation")
        seen.update(rids)


def check_trace(rows, trace, width):
    groups = defaultdict(list)
    for cycle in trace:
        validate_trace_decision(cycle)
        groups[cycle["request"]].append(cycle)
    checks = rollbacks = continued = full = bonus_slots = 0
    for row in rows:
        cycles = groups[row["request_ids"][0]]
        scheduler_checks = row.get("counters", {}).get("hierarchy_outer_checks")
        if scheduler_checks is not None and scheduler_checks != len(cycles):
            raise ValueError("Scheduler outer-check count disagrees with the worker trace")
        replay = []
        for idx, cycle in enumerate(cycles):
            if cycle["start"] != row["prompt_tokens"] + len(replay):
                raise ValueError("KV length discontinuity")
            if len(cycle["emitted"]) != cycle["committed"] or cycle["drafted"] > width:
                raise ValueError("Invalid trace count")
            replay.extend(cycle["emitted"])
            rejected = cycle["accepted"] < cycle["drafted"]
            checks += 1
            rollbacks += rejected
            continued += rejected and idx + 1 < len(cycles)
            full += not rejected
            bonus_slots += (not rejected and cycle["drafted"] < width and idx + 1 < len(cycles))
        if replay != row["token_ids"][1:]:
            raise ValueError("Trace commits disagree with the client-visible completion")
    return dict(checks=checks, rejections=rollbacks, continued_after_rejection=continued,
                full_matches=full, spare_row_nonterminal_matches=bonus_slots)


class ReplayGapExceeded(ValueError):
    """A verified token exceeded the predeclared independent BF16 replay bound."""


def oracle_check(records, oracle, prompts, *, policy_deltas=None):
    """Teacher-force each exact and relaxed answer at its own history, including rollbacks."""
    from sglang_engine.divergence import NEAR_TIE
    engine = oracle.engine(Experiment(MODEL, "bf16_ar"))
    summary = {}
    for label, rows in records.items():
        name = label.removesuffix("-fast")
        if name == "replica-dflash":
            continue
        delta = METHODS[name][2] if policy_deltas is None else policy_deltas[label]
        if not math.isfinite(delta) or delta < 0:
            raise ValueError("Invalid oracle policy threshold")
        gaps = []
        for row in rows:
            tokens = tuple(row["token_ids"])
            if any(tok in oracle.eos_token_ids for tok in tokens[:-1]):
                raise ValueError(f"{name} continued past EOS")
            if tokens[-1] not in oracle.eos_token_ids and len(tokens) != row["generation_budget"]:
                raise ValueError(f"{name} stopped before EOS or its budget")
            prefix = oracle.encode(format_prompt(prompts[row["prompt_id"]]), False)
            scores = engine.score(prefix, tokens, 5).rows[:-1]
            if len(scores) != len(tokens):
                raise ValueError("Oracle score rows are misaligned")
            for position, (token, scores_at_token) in enumerate(zip(tokens, scores, strict=True)):
                best_token, top = max(scores_at_token.top, key=lambda pair: pair[1])
                gap = top - scores_at_token.candidate_logprob
                # Independent BF16 graph shapes can disagree slightly, including on EOS.
                bound = NEAR_TIE if (best_token in oracle.eos_token_ids or token in oracle.eos_token_ids) else delta + NEAR_TIE
                if not math.isfinite(gap):
                    raise ValueError(f"Nonfinite BF16 replay gap on {name}/{row['prompt_id']}")
                if gap > bound + 1e-4:
                    raise ReplayGapExceeded(
                        f"{name}/{row['prompt_id']} exceeds BF16 replay tolerance: {gap} "
                        f"(position={position}, emitted={token}, argmax={best_token}, limit={bound})"
                    )
                gaps.append(gap)
        summary[label] = dict(scored_tokens=len(gaps), max_gap=max(gaps))
    return summary


def qualify_arms(records, oracle, prompts, *, policy_deltas, dest, required):
    if os.environ.get("TINYML_TEAM_KEEP_PASSING") != "1":
        return oracle_check(records, oracle, prompts, policy_deltas=policy_deltas)
    passed, rejected = {}, {}
    for name, rows in records.items():
        try:
            passed.update(oracle_check({name: rows}, oracle, prompts, policy_deltas=policy_deltas))
        except ReplayGapExceeded as error:
            rejected[name] = str(error)
    write_json(dest / "qualification.json", {"passed": list(passed), "rejected": rejected})
    if set(required) - passed.keys():
        raise ValueError("A required baseline failed independent BF16 replay")
    return passed


def identity(replica):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Request one Slurm GPU for this benchmark")
    # Probe in a short-lived process to avoid a persistent CUDA context beside the engines.
    cuda_probe = """import json, torch
if torch.cuda.device_count() != 1:
    raise RuntimeError("Expected exactly one allocated GPU")
p = torch.cuda.get_device_properties(0)
print(json.dumps(dict(name=p.name, uuid=str(p.uuid), sm=[p.major, p.minor], total=p.total_memory,
                      cuda=torch.version.cuda, torch=str(torch.__version__))))"""
    prop = json.loads(subprocess.check_output([sys.executable, "-c", cuda_probe], text=True))
    uuid = prop["uuid"]
    if not uuid.startswith(("MIG-", "GPU-")):
        uuid = "GPU-" + uuid
    os.environ["TINYML_GPU_UUID"] = uuid
    driver = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    source_files = [*ROOT.glob("*.py"), *ROOT.glob("sglang_engine/*.py"),
                    *ROOT.glob("sglang_plugin/tinyml_sglang/*.py"), *ROOT.glob("tools/engaging_*.py"), BASE,
                    ROOT / "tools/analyze.py", ROOT / "tools/engaging/panel-lock.json"]
    from tinyml_sglang import worker, plugin
    for module in (worker, plugin):
        if digest(Path(module.__file__)) != digest(ROOT / "sglang_plugin/tinyml_sglang" / Path(module.__file__).name):
            raise RuntimeError("Installed plugin differs from the benchmark source")
    dist = metadata.distribution("sglang")
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    if origin.get("vcs_info", {}).get("commit_id") != SOURCES["sglang"][1]:
        raise RuntimeError("Serving environment does not carry the pinned SGLang git revision")
    files = sorted(replica.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No checkpoint shards under {replica}")
    prep = replica / "sglang_engine_prepare.json"
    details = json.loads(prep.read_text())
    permitted_schemes = {"NVFP4A16"}
    if os.environ.get("TINYML_BENCH_B200_ACTIVATIONS") == "1" and prop["name"] == "NVIDIA B200" and os.environ.get("TINYML_BENCH_B200_CUTEDSL") == "1":
        permitted_schemes.add("NVFP4")
    if (details["plan"]["algorithm"], details["plan"]["source"]) != ("gptq", TARGET) or details["plan"]["scheme"] not in permitted_schemes:
        raise ValueError(f"Expected a GPTQ {TARGET} replica")
    trained = details.get("calibration_prompt_ids")
    expected = [r["prompt_id"] for r in read_jsonl(MAN / "quantcal.jsonl")]
    if trained and all(isinstance(pid, str) for pid in trained):
        held = {r["prompt_id"] for stage in ("evaluation", "confirmation") for r in panel(stage)}
        if held.intersection(trained):
            raise RuntimeError("Checkpoint calibration overlaps an evaluation panel")
        if len(trained) != details.get("calibration_sequences") or len(trained) != len(set(trained)):
            raise ValueError("Checkpoint contains duplicate or inconsistent calibration IDs")
    label = "verified-q276" if trained == expected else "other-or-unverified-calibration"
    weight_files = files + sorted(replica.glob("*.json"))
    arm = prefill_arm()
    study_metadata = {"prefill_study_arm": arm} if arm is not None else {}
    if os.environ.get("TINYML_BENCH_4B_INVARIANT") == "1":
        study_metadata["inference_kernels"] = "flashinfer-invariant-no-radix"
    if os.environ.get("TINYML_BENCH_B200_CUTEDSL") == "1":
        study_metadata["fp4_gemm_backend"]="flashinfer_cutedsl"
    return {**study_metadata, "job": os.environ["SLURM_JOB_ID"], "gpu": prop["name"], "uuid": uuid,
            "capability": prop["sm"], "memory_bytes": prop["total"], "driver": driver, "cuda": prop["cuda"],
            "torch": prop["torch"], "sglang": dist.version, "sglang_source": origin,
            "model_revisions": {k: v for k, v in CHECKPOINTS.items() if TARGET.split("/")[-1] in k},
            "source": {str(p.relative_to(ROOT)): digest(p) for p in source_files},
            "replica": {p.name: digest(p) for p in weight_files},
            "calibration_label": label, "checkpoint_provenance": details,
            "calibration_sequences": details.get("calibration_sequences"),
            "panels": {p: digest(MAN / (p + ".jsonl")) for p in ("calibration", "evaluation", "confirmation")}}


def execute(stage, replica, out, rotation):
    from sglang_engine.runtime import sglang_runtime
    if any(key.startswith("TINYML_HIER_") for key in os.environ):
        raise RuntimeError("Unset inherited TINYML_HIER_* options before benchmarking")
    lock = json.loads((ROOT / "tools/engaging/panel-lock.json").read_text())
    for key, expected in lock["panels"].items():
        if digest(MAN / f"{key}.jsonl") != expected:
            raise ValueError(f"The locked {key} manifest changed")
    marker = out / "gpu-smoke-passed.json"
    if stage != "smoke" and not marker.exists():
        raise RuntimeError("This allocation must pass smoke first")
    run_id = identity(replica)
    if stage != "smoke" and json.loads(marker.read_text())["identity"] != run_id:
        raise RuntimeError("This allocation, checkpoint, build and panel must pass smoke first")
    dest = out / (stage if stage == "smoke" else f"{stage}-{rotation}")
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "identity.json", run_id)
    prompts = {r["prompt_id"]: r for r in panel(stage)}
    methods = list(METHODS)
    rotate = rotation % len(methods)
    methods = methods[rotate:] + methods[:rotate]
    all_rows, traces = {}, {}
    workloads = [(name, stage, dest) for name in methods]
    if stage == "smoke":
        fast = dest / "uninstrumented"
        fast.mkdir()
        workloads.extend((name, "smoke-fast", fast) for name in ("hier-exact", "hier-relaxed"))
    for name, worker_stage, workdir in workloads:
        cmd = [sys.executable, "-m", "tools.engaging_bench", "one", "--method", name, "--stage", worker_stage,
               "--replica", str(replica), "--gpu", run_id["gpu"], "--out", str(workdir)]
        logfile = workdir / (name + ".log")
        with logfile.open("x") as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        rows = read_jsonl(workdir / name / "records.jsonl")
        check_records(rows, list(prompts))
        mode = METHODS[name][1]
        if name != "bf16":
            counter = ("bf16" if METHODS[name][0] == "direct" else "replica") + "_verification_proposed"
            if mode == "hier":
                counter = "hierarchy_outer_checks"
            if not any(row["counters"].get(counter, 0) > 0 for row in rows):
                raise ValueError(f"{name} reported no speculative activity")
        logs = logfile.read_text(errors="replace")
        activated = [s for s in logs.splitlines() if " constructed over " in s and "tinyml_sglang:" in s]
        if (mode == "off" and activated) or (mode != "off" and not any(f"(mode={mode})" in s for s in activated)):
            raise ValueError(f"{name} plugin activation mismatch; inspect {logfile}")
        all_rows[name if worker_stage != "smoke-fast" else name + "-fast"] = rows
        if mode == "hier" and worker_stage == "smoke":
            traces[name] = check_trace(rows, read_jsonl(dest / (name + "-trace.jsonl")), METHODS[name][3])
            if not traces[name]["checks"]:
                raise ValueError(f"{name} did not execute a BF16 check")
    if stage == "smoke":
        if not traces["hier-exact"]["continued_after_rejection"]:
            raise ValueError("Smoke did not exercise a rollback followed by further decoding")
        study, trial = configuration("bf16", stage, replica, run_id["gpu"], dest)
        oracle = sglang_runtime(trial.experiment, study)
        try:
            oracle_summary = oracle_check(all_rows, oracle, prompts)
        finally:
            oracle.close()
        write_json(marker, {"identity": run_id, "trace": traces, "bf16_replay": oracle_summary})
    elif stage == "timing":
        # Synchronized worker phase times include instrument overhead. Keep these logs
        # separate from the uninstrumented paired timing report.
        write_json(dest / "diagnostic.json", {"methods": methods, "prompts": list(prompts)})
    else:
        from tools.engaging_stats import summarize
        write_json(dest / "paired.json", summarize(all_rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "smoke", "evaluation", "confirmation", "timing", "one"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replica", type=Path)
    parser.add_argument("--rotation", type=int, default=0)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--stage", choices=("smoke", "smoke-fast", "evaluation", "confirmation", "timing"))
    parser.add_argument("--gpu")
    args = parser.parse_args(argv)
    if args.command == "plan":
        print(json.dumps({"methods": METHODS, "panels": {stage: dict(Counter(r["dataset"] for r in panel(stage)))
              for stage in ("smoke", "evaluation", "confirmation")}}, indent=2))
        return
    if args.replica is None or args.out is None:
        parser.error("--out and --replica are required")
    if args.command == "one":
        if args.stage is None or args.method is None or args.gpu is None:
            parser.error("missing internal worker arguments")
        run_one(args.method, args.stage, args.replica.resolve(), args.gpu, args.out.resolve())
    else:
        execute(args.command, args.replica.resolve(), args.out.resolve(), args.rotation)


if __name__ == "__main__":
    main()
