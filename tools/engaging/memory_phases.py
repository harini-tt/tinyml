"""Sample whole-device memory on a dedicated GPU throughout native engine operation."""

import argparse
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

from steve.utils import write_json
from sglang_engine.client import fill_request, parse_fill
from tools.engaging.context_sweep import input_hash, prefixes, scenario, server, tasks
from tools.engaging.development import invoke
from tools.engaging_bench import digest

ROLES = {"bf16": "target", "dflash": "target_drafted", "hier-exact": "inner"}
PULSE_BYTES = 384 * 1024**2


def sample(file, uuid):
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        actual = pynvml.nvmlDeviceGetUUID(handle)
        if isinstance(actual, bytes):
            actual = actual.decode()
        if actual != uuid:
            raise ValueError("Sampler opened another GPU")
        with file.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("mono_ns", "used_bytes"))
            print(uuid, flush=True)
            while True:
                writer.writerow((time.monotonic_ns(), pynvml.nvmlDeviceGetMemoryInfo(handle).used))
                if select.select([sys.stdin], [], [], .01)[0]:
                    break
    finally:
        pynvml.nvmlShutdown()


@contextmanager
def region(items, name):
    start = time.monotonic_ns()
    yield
    items.append(dict(name=name, start=start, end=time.monotonic_ns()))


def summarize(file, markers):
    with file.open() as stream:
        samples = [(int(r["mono_ns"]), int(r["used_bytes"])) for r in csv.DictReader(stream)]
    if len(samples) < 5 or any(b[0] <= a[0] for a, b in zip(samples, samples[1:])):
        raise ValueError("Sampler returned insufficient or unordered measurements")
    results = {}
    for mark in markers:
        lo, hi = mark["start"], mark["end"]
        inside = [(t, used) for t, used in samples if lo <= t <= hi]
        if not inside:
            if mark["name"].endswith("/1"):
                results[mark["name"]] = dict(samples=0, max_bytes=None, last_bytes=None,
                                             min_bytes=None, max_gap_ms=(hi-lo)/1e6)
                continue
            raise ValueError(f"No sample inside {mark['name']}")
        ts = [lo, *(t for t, _ in inside), hi]
        results[mark["name"]] = dict(
            samples=len(inside), max_bytes=max(n for _, n in inside),
            last_bytes=inside[-1][1], min_bytes=min(n for _, n in inside),
            max_gap_ms=max(b-a for a, b in zip(ts, ts[1:])) / 1e6,
        )
    return results


def pulse(markers):
    import torch

    torch.cuda.init()
    torch.empty(1, device="cuda").zero_()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    with region(markers, "idle-before"):
        time.sleep(.4)
    tensor = torch.empty(PULSE_BYTES, dtype=torch.uint8, device="cuda")
    tensor.fill_(31)
    torch.cuda.synchronize()
    with region(markers, "allocated"):
        time.sleep(.4)
    del tensor
    torch.cuda.empty_cache()
    with region(markers, "idle-after"):
        time.sleep(.4)


def profile(method, rep, dest, proof, markers):
    with region(markers, "baseline"):
        time.sleep(.25)
    with region(markers, "engine-construction"):
        runtime = scenario(method, rep, proof["gpu"], dest)
        eng = server(runtime, ROLES[method])
    rows = []
    try:
        with region(markers, "warmup"):
            eng.generate(**fill_request(tuple(runtime.encode("Explain why dew forms.", False)), 32, runtime.eos_token_ids))
        for task in tasks(True):
            src = prefixes(runtime, task)
            for length in (0, 4096):
                hist = src[length]
                for cap in (1, 96):
                    eng.flush_cache()
                    request = fill_request(hist, cap, runtime.eos_token_ids)
                    label = f"{task['prompt_id']}/{length}/{cap}"
                    start = time.monotonic_ns()
                    raw = eng.generate(**request)
                    end = time.monotonic_ns()
                    result = parse_fill(raw, runtime.eos_token_ids)
                    ids = result.tokens
                    if (result.cached_tokens != 0 or not result.request_id or not 0 < len(ids) <= cap
                            or set(ids[:-1]) & runtime.eos_token_ids or len(ids) < cap and ids[-1] not in runtime.eos_token_ids):
                        raise ValueError("Cold measured request failed ID, stop or cap validation")
                    markers.append(dict(name=label, start=start, end=end))
                    with region(markers, label + "/after"):
                        time.sleep(.12)
                    rows.append(dict(input_sha256=input_hash(hist), prompt_id=task["prompt_id"],
                                     tokens=list(ids), request_id=result.request_id, length=length,
                                     prompt_tokens=len(hist), cap=cap, cached_tokens=result.cached_tokens))
    finally:
        eng.shutdown()
        runtime.close()
    write_json(dest / "requests.json", rows)


def run_sampled(sampler_command, engine_command, expected_uuid):
    # SGLang shuts down every descendant of the process that owns the engine.
    # The sampler must be a sibling of that process to cover its entire lifetime.
    with subprocess.Popen(sampler_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as sampler:
        try:
            if sampler.stdout.readline().strip() != expected_uuid:
                raise RuntimeError("NVML sampler failed to start")
            subprocess.run(engine_command, check=True)
        finally:
            sampler.stdin.close()
            status = sampler.wait(timeout=30)
        if status:
            raise RuntimeError(f"NVML sampler exited with status {status}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replica", type=Path)
    parser.add_argument("--sampler-uuid")
    parser.add_argument("--worker", choices=("pulse", *ROLES))
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.sampler_uuid:
        sample(out, args.sampler_uuid)
        return
    if not args.worker:
        out.mkdir(parents=True)
        invoke(["tools.engaging_bench", "smoke", "--replica", str(args.replica), "--out", str(out)], out / "gate.log")
        for m in ("pulse", *ROLES):
            invoke(["tools.engaging.memory_phases", "--out", str(out), "--replica", str(args.replica), "--worker", m],
                   out / (m + ".log"))
        write_json(out / "memory-results.json", {m: json.loads((out / m / "result.json").read_text()) for m in ("pulse", *ROLES)})
        return
    proof = json.loads((out / "gpu-smoke-passed.json").read_text())["identity"]
    if proof["job"] != os.environ["SLURM_JOB_ID"] or proof["gpu"] != "NVIDIA L40S":
        raise ValueError("Different allocation from memory-profile smoke")
    uuid = proof["uuid"]
    os.environ["TINYML_GPU_UUID"] = uuid
    dest = out / args.worker
    if args.collect:
        markers = []
        if args.worker == "pulse":
            pulse(markers)
        else:
            profile(args.worker, args.replica, dest, proof, markers)
        write_json(dest / "markers.json", markers)
        return
    dest.mkdir()
    file = dest / "samples.csv"
    command = [sys.executable, "-m", "tools.engaging.memory_phases"]
    run_sampled(command + ["--out", str(file), "--sampler-uuid", uuid],
                command + ["--out", str(out), "--replica", str(args.replica),
                           "--worker", args.worker, "--collect"], uuid)
    markers = json.loads((dest / "markers.json").read_text())
    stats = summarize(file, markers)
    if args.worker == "pulse":
        rise = stats["allocated"]["min_bytes"] - max(stats[m]["max_bytes"] for m in ("idle-before", "idle-after"))
        if rise < .95 * PULSE_BYTES or max(v["max_gap_ms"] for v in stats.values()) > 100:
            raise ValueError("Missing or undersampled known memory allocation")
    write_json(dest / "result.json", dict(uuid=uuid, job=proof["job"], regions=stats,
                                         trace_sha256=digest(file), script_sha256=digest(Path(__file__))))


if __name__ == "__main__":
    main()
