"""Measure draft-only W8 versus stock DFlash, with the original BF16 verifier in both."""

import argparse
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from benchmarks.evaluate import run
from sglang_engine.runtime import sglang_runtime
from tools.engaging.development import invoke
from tools.engaging_bench import check_records, configuration, digest, identity, monitor_gpu, oracle_check, panel
from tools.engaging_stats import comparison


def collect(case, stage, base, variant, dest, gpu):
    method = case.removeprefix("w8-")
    checkpoint = variant if method.startswith("hier-") else base
    bench_stage = "timing" if stage == "development" else stage
    study, trial = configuration(method, bench_stage, checkpoint, gpu, dest)
    env = study["sglang"]["extra_env"]
    env.pop("TINYML_HIER_TIMING", None)
    if case in ("w8-dflash", "w8-dflash-relaxed"):
        env["TINYML_HIER_MODE"] = "draft-w8"
    with monitor_gpu(dest / "gpu.csv"):
        rows = panel(bench_stage)
        counts = run([trial], rows, study, "sglang", str(dest / "method"))
    if counts != {"ok": len(rows), "error": 0, "unsupported": 0}:
        raise ValueError(f"Failed {case}/{stage}: {counts}")
    results = read_jsonl(dest / "method/records.jsonl")
    check_records(results, [r["prompt_id"] for r in rows])
    if not method.startswith("hier-") and not any(r["counters"].get("bf16_verification_proposed", 0) for r in results):
        raise ValueError("Direct DFlash reported no proposals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--variant", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker", nargs=2, metavar=("CASE", "STAGE"))
    args = parser.parse_args()
    out, base, variant = args.out.resolve(), args.base.resolve(), args.variant.resolve()
    if args.worker:
        case, stage = args.worker
        proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
        if proof["job"] != os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Wrong worker allocation")
        os.environ["TINYML_GPU_UUID"] = proof["uuid"]
        collect(case, stage, base, variant, out / stage / case, proof["gpu"])
        return
    out.mkdir(parents=True)
    # This also validates the W8 hierarchy we will compare on exactly the same GPU.
    invoke(["tools.engaging_bench", "smoke", "--replica", str(variant), "--out", str(out)], out / "decoder.log")
    proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof != identity(variant):
        raise ValueError("Smoke proof differs from execution environment")
    write_json(out / "design.json", dict(
        metric="paired total completion time", promotion="direct exact >=1.03 overall and >=0.95 both domains",
        held_out="confirmation", script_sha256=digest(Path(__file__)),
        kernel_sha256=digest(Path(__file__).with_name("head_kernel.py")),
        order=["w8-hier-exact", "w8-dflash", "dflash", "dflash-relaxed", "w8-dflash-relaxed", "w8-hier-relaxed"],
    ))

    def measure(case, stage):
        folder = out / stage / case
        folder.mkdir(parents=True)
        invoke(["tools.engaging.direct_projection", "--base", str(base), "--variant", str(variant),
                "--out", str(out), "--worker", case, stage], folder / "run.log")
        log = (folder / "run.log").read_text()
        needs_w8 = case.startswith("w8-dflash")
        if ("tinyml draft W8 ready" in log) != needs_w8:
            raise ValueError(f"Unexpected draft-side projection in {case}")
        if needs_w8 and not any(s in log for s in ("tinyml draft W8 graph sampler installed", "tinyml draft W8 eager sampler used")):
            raise ValueError(f"Missing sampler activation in {case}")
        return read_jsonl(folder / "method/records.jsonl")

    names = ("dflash", "dflash-relaxed")
    smoke = {m: measure("w8-" + m, "smoke") for m in names}
    bf16, plain = configuration("bf16", "smoke", base, proof["gpu"], out)
    oracle = sglang_runtime(plain.experiment, bf16)
    try:
        replay = oracle_check(smoke, oracle, {r["prompt_id"]: r for r in panel("smoke")})
    finally:
        oracle.close()
    write_json(out / "draft-projection-smoke.json", replay)
    order = ("dflash", "w8-dflash", "w8-dflash-relaxed", "dflash-relaxed")
    dev = {name: measure(name, "development") for name in order}
    gains = {m: comparison(dev[m], dev["w8-" + m]) for m in names}
    passed = all(gains["dflash"][g]["completion_time_speedup"]["estimate"] >= cutoff
                 for g, cutoff in (("all", 1.03), ("gsm8k", .95), ("humaneval", .95)))
    write_json(out / "development.json", dict(paired=gains, promoted=passed))
    if passed:
        cases = json.loads((out / "design.json").read_text())["order"]
        results = {c: measure(c, "confirmation") for c in cases}
        pairs = [(m, "w8-" + m) for m in names]
        pairs += [("w8-dflash", "w8-hier-exact"), ("w8-dflash-relaxed", "w8-hier-relaxed")]
        write_json(out / "paired.json", {f"{a}_vs_{b}": comparison(results[b], results[a]) for b, a in pairs})


if __name__ == "__main__":
    main()
