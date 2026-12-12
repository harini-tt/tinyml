"""Real token-streaming timelines for the demo video (Qwen3-8B, B = 1, one GPU).

    python -m sglang_engine.demo_stream run --study experiments/studies/study.exp2.l40s.toml \
        --manifest data/manifests/standard_v1.jsonl --prompts gsm8k/...,chat/87 \
        --reps 3 --output runs/demo_stream_l40s [--arms hier_d1,direct_d1,bf16] [--dry-run]
    python -m sglang_engine.demo_stream assemble --run .results/demo_stream_l40s \
        --manifest data/manifests/standard_v1.jsonl --out demo/data/captures

Each arm is a Table 1 arm of exp2_runner, launched the way that runner launches it: the
same derived study, server argv and environment, one clean child process per arm (so no
TINYML_HIER_* variable leaks between arms), the same warm-up and generation budget. The
only change is that every timed request streams, and each chunk the server sends is
stamped on arrival. One extra non-streaming pass per prompt checks that streaming does
not change the latency or the tokens.

`assemble` runs locally on the synced run and writes one timeline JSON per prompt.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import statistics
from time import perf_counter
from uuid import uuid4

from steve.config import generation_budget, load_study
from benchmarks.datasets import format_prompt, grade
from steve.utils import read_jsonl
from sglang_engine.exp2_runner import (
    WARMUP_MAX_NEW_TOKENS,
    WARMUP_PROMPT,
    ArmConfig,
    _flush_cache_best_effort,
    _invoke_logged,
    _write_json_overwrite,
    _write_jsonl_overwrite,
    build_arm_study,
    build_server_argv_and_env,
    clean_child_env,
    table1_arms,
    verify_arm_log,
)

DEFAULT_ARMS = ("hier_d1", "direct_d1", "bf16")  # The comparison that matters lands first.
DEMO_NAMES = {"bf16": "bf16", "direct_d1": "dflash", "hier_d1": "ours"}
POOLED = {
    "vs_dflash": 1.68,
    "vs_bf16": 5.97,
    "note": "Standard panel, 464 prompts, Qwen3-8B, L40S, batch size 1, delta = 1",
}


# --- Pure helpers (tested locally) ----------------------------------------------------


def split_event_text(full: str, cumulative_prefix_texts: list[str]) -> list[str]:
    """New text per chunk, so that the pieces concatenate to `full` exactly.

    A chunk can end inside a multi-byte character; decoding that prefix gives a
    replacement character the full text does not have. Each chunk therefore gets only
    the part of its decoded prefix that agrees with the full text, and anything left
    over goes to the last chunk.
    """
    pieces, done = [], 0
    for prefix in cumulative_prefix_texts:
        agree = 0
        limit = min(len(prefix), len(full))
        while agree < limit and prefix[agree] == full[agree]:
            agree += 1
        agree = max(agree, done)
        pieces.append(full[done:agree])
        done = agree
    if pieces:
        pieces[-1] += full[done:]
    return pieces


def median_rep(ratios: list[float]) -> int:
    """Index of the repetition whose ratio is closest to the median (first on ties)."""
    middle = statistics.median(ratios)
    return min(range(len(ratios)), key=lambda i: (abs(ratios[i] - middle), i))


# --- GPU side ---------------------------------------------------------------------------


def _stream_one(engine, request: dict, rid: str) -> tuple[list[dict], dict, float, float]:
    """Send one streaming request; return (chunks, final response, t_final, t_exhausted).

    Chunks carry the arrival time (seconds since the request was sent) and the new
    token ids. With --skip-tokenizer-init and non-incremental streaming, every chunk's
    output_ids is the cumulative list so far (tokenizer_manager.py BatchTokenIDOutput
    branch), so the new tokens are the part past what was already seen.
    """
    chunks: list[dict] = []
    seen: list[int] = []
    final = None
    t_final = None
    t0 = perf_counter()
    stream = engine.generate(
        input_ids=list(request["input_ids"]),
        sampling_params=dict(request["sampling_params"]),
        stream=True,
        rid=rid,
    )
    for chunk in stream:
        now = perf_counter() - t0
        ids = [int(t) for t in (chunk.get("output_ids") or [])]
        if ids[: len(seen)] != seen:
            raise ValueError(f"{rid}: streamed output_ids are not cumulative")
        if len(ids) > len(seen):
            chunks.append({"t": now, "ids": ids[len(seen):]})
            seen = ids
        final = {"output_ids": ids, "meta_info": dict(chunk.get("meta_info") or {})}
        t_final = now
    t_exhausted = perf_counter() - t0
    if final is None:
        raise ValueError(f"{rid}: the stream returned no chunks")
    return chunks, final, t_final, t_exhausted


def run_worker(payload_path: Path) -> None:
    """One arm in an isolated child process: warm up, stream every prompt `reps` times."""
    import subprocess

    import sglang
    from sglang.srt.server_args import prepare_server_args

    from sglang_engine.client import fill_request, parse_fill
    from sglang_engine.runtime import SGLangRuntime

    payload = json.loads(payload_path.read_text())
    arm = ArmConfig(**payload["arm"])
    base_study = payload["study"]
    prompts = payload["prompts"]
    reps = int(payload["reps"])
    dest = Path(payload["dest"])

    study, trial = build_arm_study(base_study, arm, smoke=False)
    argv, server_env, role = build_server_argv_and_env(study, trial, arm.batch_size)
    os.environ.update(server_env)

    rt = SGLangRuntime(trial.experiment, study)
    eos = rt.eos_token_ids
    thinking = bool(study["thinking"])

    items = []
    for prompt in prompts:
        prefix = rt.encode(format_prompt(prompt), thinking)
        cap = generation_budget(study, len(prefix), None)
        items.append((prompt, prefix, cap, fill_request(prefix, cap, eos)))

    effective = prepare_server_args(argv)
    if effective.max_running_requests != 1:
        raise ValueError(f"Expected max_running_requests=1, got {effective.max_running_requests}")

    # nvidia-smi rather than torch.cuda: no CUDA context in this process, as in exp2_runner.
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    started = perf_counter()
    engine = sglang.Engine(server_args=effective)
    raw: list[dict] = []
    try:
        # exp2_runner's warm-up, then the same prompt once more as a stream so the
        # streaming path is warm too; the radix cache is flushed after both.
        warm = list(rt.encode(WARMUP_PROMPT, thinking))
        warm_req = fill_request(tuple(warm), WARMUP_MAX_NEW_TOKENS, eos)
        engine.generate(input_ids=[warm], sampling_params=[warm_req["sampling_params"]])
        _flush_cache_best_effort(engine)
        _stream_one(engine, warm_req, uuid4().hex)
        _flush_cache_best_effort(engine)

        # reps streamed passes, then one plain (non-streaming) pass as a control.
        for rep in [*range(reps), None]:
            for prompt, prefix, cap, req in items:
                _flush_cache_best_effort(engine)  # Every request prefills from scratch.
                rid = uuid4().hex
                if rep is None:
                    t0 = perf_counter()
                    final = engine.generate(
                        input_ids=[req["input_ids"]],
                        sampling_params=[req["sampling_params"]],
                        rid=[rid],
                    )
                    elapsed = perf_counter() - t0
                    final = final[0] if isinstance(final, list) else final
                    chunks, t_final, t_exhausted = None, elapsed, elapsed
                else:
                    chunks, final, t_final, t_exhausted = _stream_one(engine, req, rid)
                raw.append({
                    "prompt": prompt, "prefix_len": len(prefix), "cap": cap, "rep": rep,
                    "chunks": chunks, "final": final, "t_final": t_final,
                    "t_exhausted": t_exhausted,
                })
                print(
                    f"[{arm.name}] rep={'plain' if rep is None else rep} {prompt['prompt_id']}: "
                    f"{t_final:.3f}s, {len(final.get('output_ids') or [])} tokens, "
                    f"{'-' if chunks is None else len(chunks)} chunks",
                    flush=True,
                )
    finally:
        engine.shutdown()

    # The raw stream first, so a failure below never loses the GPU measurements.
    dest.mkdir(parents=True, exist_ok=True)
    _write_jsonl_overwrite(
        dest / "raw.jsonl",
        [{**row, "prompt": row["prompt"]["prompt_id"]} for row in raw],
    )
    records = []
    for row in raw:
        prompt, cap = row["prompt"], row["cap"]
        filled = parse_fill(row["final"], eos)
        tokens = list(filled.tokens)
        if (
            not 0 < len(tokens) <= cap
            or any(tok in eos for tok in tokens[:-1])
            or (len(tokens) < cap and tokens[-1] not in eos)
        ):
            raise ValueError(
                f"{arm.name}/{prompt['prompt_id']}: invalid stopping "
                f"(len={len(tokens)}, cap={cap}, last={tokens[-1] if tokens else None})"
            )
        text = rt.decode(tuple(tokens))
        record = {
            "arm": arm.name,
            "prompt_id": prompt["prompt_id"],
            "dataset": prompt["dataset"],
            "rep": row["rep"],
            "streamed": row["chunks"] is not None,
            "prompt_tokens": row["prefix_len"],
            "generation_budget": cap,
            "latency_s": row["t_final"],
            "exhausted_s": row["t_exhausted"],
            "server_e2e_s": filled.server_seconds,
            "server_first_token_s": filled.first_token_s,
            "cached_tokens": filled.cached_tokens,
            "spec_verify_ct": filled.rounds,
            "completion_tokens": len(tokens),
            "cap_hit": len(tokens) == cap and tokens[-1] not in eos,
            "token_ids": tokens,
            "completion": text,
            "correct": grade(prompt, text),
        }
        if row["chunks"] is not None:
            chunks = row["chunks"]
            streamed = [tok for chunk in chunks for tok in chunk["ids"]]
            # parse_fill restores a matched stop token the server did not echo; it has
            # no text, so it only adds to the last chunk's token count.
            if tokens[: len(streamed)] != streamed or len(tokens) - len(streamed) not in (0, 1):
                raise ValueError(f"{arm.name}/{prompt['prompt_id']}: stream differs from final ids")
            if not chunks:
                raise ValueError(f"{arm.name}/{prompt['prompt_id']}: no tokens were streamed")
            ends, total = [], 0
            for chunk in chunks:
                total += len(chunk["ids"])
                ends.append(total)
            texts = split_event_text(text, [rt.decode(tuple(tokens[:end])) for end in ends])
            events = [
                {"t": chunk["t"], "text": piece, "tokens": len(chunk["ids"]), "ids": chunk["ids"]}
                for chunk, piece in zip(chunks, texts, strict=True)
            ]
            events[-1]["tokens"] += len(tokens) - len(streamed)
            if "".join(e["text"] for e in events) != text:
                raise ValueError(f"{arm.name}/{prompt['prompt_id']}: event text != completion")
            record.update({
                "ttft_s": events[0]["t"],
                "chunks": len(events),
                "eos_restored": len(tokens) - len(streamed),
                "events": events,
            })
        records.append(record)
    rt.close()

    dest.mkdir(parents=True, exist_ok=True)
    _write_jsonl_overwrite(dest / "stream.jsonl", records)
    _write_json_overwrite(dest / "meta.json", {
        "arm": asdict(arm),
        "demo_name": DEMO_NAMES.get(arm.name, arm.name),
        "role": role,
        "argv": argv,
        "env": server_env,
        "gpu": gpu,
        "reps": reps,
        "prompts": [p["prompt_id"] for p in prompts],
        "manifest_sha256": payload["manifest_sha256"],
        "total_wall_s": perf_counter() - started,
    })


# --- Orchestration ----------------------------------------------------------------------


def _select_prompts(manifest_path: Path, prompt_ids: list[str]) -> list[dict]:
    by_id = {row["prompt_id"]: row for row in read_jsonl(manifest_path)}
    missing = [pid for pid in prompt_ids if pid not in by_id]
    if missing:
        raise ValueError(f"Prompts not in {manifest_path}: {missing}")
    return [by_id[pid] for pid in prompt_ids]


def _arm_done(dest: Path, prompts: list[dict], reps: int, manifest_sha: str) -> bool:
    if not ((dest / "stream.jsonl").exists() and (dest / "meta.json").exists()
            and (dest / "run.log").exists()):
        return False
    meta = json.loads((dest / "meta.json").read_text())
    return (
        meta.get("manifest_sha256") == manifest_sha
        and meta.get("reps") == reps
        and meta.get("prompts") == [p["prompt_id"] for p in prompts]
        and len(read_jsonl(dest / "stream.jsonl")) == len(prompts) * (reps + 1)
    )


def run(
    study_path: Path,
    manifest_path: Path,
    output_dir: Path,
    *,
    prompt_ids: list[str],
    arm_names: list[str],
    reps: int,
    dry_run: bool = False,
) -> None:
    base_study = load_study(study_path)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    prompts = _select_prompts(manifest_path, prompt_ids)
    all_arms = table1_arms()
    unknown = [name for name in arm_names if name not in all_arms]
    if unknown:
        raise ValueError(f"Unknown Table 1 arms: {unknown}")
    if reps < 1:
        raise ValueError("reps must be positive")

    if dry_run:
        print(f"study={study_path} manifest={manifest_path} sha={manifest_sha[:12]} reps={reps}")
        for prompt in prompts:
            print(f"  prompt {prompt['prompt_id']}: {format_prompt(prompt)[:80]!r}")
        for name in arm_names:
            study, trial = build_arm_study(base_study, all_arms[name], smoke=False)
            argv, env, role = build_server_argv_and_env(study, trial, 1, check_checkpoints=False)
            print(f"\n[{name}] role={role}\n  argv: {' '.join(argv)}")
            print("  env: " + " ".join(f"{k}={v}" for k, v in env.items() if k.startswith("TINYML_")))
        print(f"\nWould write {output_dir}/<arm>/stream.jsonl for {len(arm_names)} arms")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in arm_names:
        arm = all_arms[name]
        dest = output_dir / name
        if _arm_done(dest, prompts, reps, manifest_sha):
            verify_arm_log(arm, (dest / "run.log").read_text(errors="replace"), smoke=False)
            print(f"\n=== [REUSED] {name} ===", flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        payload_path = dest / "worker_payload.json"
        _write_json_overwrite(payload_path, {
            "arm": asdict(arm),
            "study": base_study,
            "prompts": prompts,
            "reps": reps,
            "dest": str(dest),
            "manifest_sha256": manifest_sha,
        })
        study, trial = build_arm_study(base_study, arm, smoke=False)
        _, server_env, _ = build_server_argv_and_env(study, trial, 1)
        child_env = clean_child_env(dict(os.environ), server_env)
        print(f"\n=== [STREAM] {name} (n={len(prompts)}, reps={reps}) ===", flush=True)
        log_text = _invoke_logged(
            ["-m", "sglang_engine.demo_stream", "_worker", str(payload_path)],
            dest / "run.log",
            child_env,
        )
        verify_arm_log(arm, log_text, smoke=False)

    rows = [row for name in arm_names for row in read_jsonl(output_dir / name / "stream.jsonl")]
    _write_jsonl_overwrite(output_dir / "records.jsonl", rows)
    summary = {}
    for name in arm_names:
        for prompt in prompts:
            mine = [r for r in rows if r["arm"] == name and r["prompt_id"] == prompt["prompt_id"]]
            summary.setdefault(prompt["prompt_id"], {})[name] = {
                "stream_s": [r["latency_s"] for r in mine if r["streamed"]],
                "plain_s": [r["latency_s"] for r in mine if not r["streamed"]],
                "tokens": sorted({r["completion_tokens"] for r in mine}),
            }
    _write_json_overwrite(output_dir / "summary.json", summary)
    print(f"Demo streaming capture complete -> {output_dir}", flush=True)
    for pid, arms in summary.items():
        line = "  ".join(
            f"{name} {statistics.median(v['stream_s']):.2f}s" for name, v in arms.items()
        )
        print(f"  {pid}: {line}", flush=True)


# --- Local assembly ---------------------------------------------------------------------


def assemble(run_dir: Path, manifest_path: Path, out_dir: Path, *, run_name: str | None = None) -> dict:
    """Write demo/data/captures/<prompt>.json timelines and captures_summary.json."""
    run_name = run_name or run_dir.name
    by_id = {row["prompt_id"]: row for row in read_jsonl(manifest_path)}
    arms = {}
    for arm_name, demo_name in DEMO_NAMES.items():
        meta = json.loads((run_dir / arm_name / "meta.json").read_text())
        arms[demo_name] = {
            "meta": meta,
            "rows": read_jsonl(run_dir / arm_name / "stream.jsonl"),
        }
    gpus = {a["meta"]["gpu"] for a in arms.values()}
    if len(gpus) != 1:
        raise ValueError(f"Arms ran on different GPUs: {gpus}")
    gpu = gpus.pop()
    reps = arms["ours"]["meta"]["reps"]
    prompt_ids = arms["ours"]["meta"]["prompts"]
    for a in arms.values():
        if a["meta"]["prompts"] != prompt_ids or a["meta"]["reps"] != reps:
            raise ValueError("Arms disagree on prompts or repetitions")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"run": run_name, "gpu": gpu, "reps": reps, "prompts": {}}
    for pid in prompt_ids:
        prompt = by_id[pid]
        streamed, plain = {}, {}
        for name, a in arms.items():
            mine = [r for r in a["rows"] if r["prompt_id"] == pid]
            streamed[name] = sorted((r for r in mine if r["streamed"]), key=lambda r: r["rep"])
            plain[name] = [r for r in mine if not r["streamed"]]
            if [r["rep"] for r in streamed[name]] != list(range(reps)):
                raise ValueError(f"{name}/{pid}: missing repetitions")
        lat = {name: [r["latency_s"] for r in rows] for name, rows in streamed.items()}
        med = {name: statistics.median(v) for name, v in lat.items()}
        ratios = [d / o for d, o in zip(lat["dflash"], lat["ours"], strict=True)]
        pick = median_rep(ratios)

        def arm_json(rows):
            row = rows[pick]
            return {
                "latency_s": row["latency_s"],
                "tokens": row["completion_tokens"],
                "ttft_s": row["ttft_s"],
                "events": [{"t": e["t"], "text": e["text"], "tokens": e["tokens"]} for e in row["events"]],
            }

        timeline = {
            "prompt_id": pid,
            "prompt": prompt["prompt"],
            "model": "Qwen3-8B",
            "gpu": gpu,
            "delta": 1.0,
            "buffer": 64,
            "source": f"modal capture {run_name}, repetition {pick + 1} of {reps}",
            "arms": {name: arm_json(rows) for name, rows in streamed.items()},
            "median_of_reps": {
                "bf16_s": med["bf16"], "dflash_s": med["dflash"], "ours_s": med["ours"], "reps": reps,
            },
            "speedup_vs_dflash": med["dflash"] / med["ours"],
            "speedup_vs_bf16": med["bf16"] / med["ours"],
            "pooled": dict(POOLED),
        }
        (out_dir / f"{pid.replace('/', '__')}.json").write_text(json.dumps(timeline, indent=1) + "\n")

        def ids_equal(rows_a, rows_b):
            return [a["token_ids"] == b["token_ids"] for a, b in zip(rows_a, rows_b, strict=True)]

        entry = {
            "dataset": prompt["dataset"],
            "picked_rep": pick,
            "ratio_vs_dflash_per_rep": ratios,
            "speedup_vs_dflash": timeline["speedup_vs_dflash"],
            "speedup_vs_bf16": timeline["speedup_vs_bf16"],
            "ours_ids_equal_bf16_per_rep": ids_equal(streamed["ours"], streamed["bf16"]),
            "arms": {},
        }
        for name in arms:
            rows = streamed[name]
            entry["arms"][name] = {
                "stream_latency_s": [r["latency_s"] for r in rows],
                "median_latency_s": med[name],
                "plain_latency_s": [r["latency_s"] for r in plain[name]],
                "ttft_s": [r["ttft_s"] for r in rows],
                "server_e2e_s": [r["server_e2e_s"] for r in rows],
                "tokens": [r["completion_tokens"] for r in rows],
                "plain_tokens": [r["completion_tokens"] for r in plain[name]],
                "chunks": [r["chunks"] for r in rows],
                "cached_tokens": [r["cached_tokens"] for r in rows],
                "deterministic_across_reps": len({tuple(r["token_ids"]) for r in rows + plain[name]}) == 1,
                "correct": [r["correct"] for r in rows] if prompt["dataset"] == "gsm8k" else None,
            }
        summary["prompts"][pid] = entry
    _write_json_overwrite(out_dir / "captures_summary.json", summary)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    rn = sub.add_parser("run", help="Stream every prompt through each arm on this GPU")
    rn.add_argument("--study", type=Path, default=Path("experiments/studies/study.exp2.l40s.toml"))
    rn.add_argument("--manifest", type=Path, default=Path("data/manifests/standard_v1.jsonl"))
    rn.add_argument("--prompts", required=True, help="Comma-separated prompt ids")
    rn.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    rn.add_argument("--reps", type=int, default=3)
    rn.add_argument("--output", type=Path, required=True)
    rn.add_argument("--dry-run", action="store_true")

    asm = sub.add_parser("assemble", help="Write timeline JSONs from a synced run")
    asm.add_argument("--run", type=Path, required=True)
    asm.add_argument("--manifest", type=Path, default=Path("data/manifests/standard_v1.jsonl"))
    asm.add_argument("--out", type=Path, default=Path("demo/data/captures"))

    wk = sub.add_parser("_worker", help="Internal isolated arm worker")
    wk.add_argument("payload", type=Path)

    args = parser.parse_args(argv)
    if args.command == "_worker":
        run_worker(args.payload)
    elif args.command == "run":
        run(
            args.study,
            args.manifest,
            args.output,
            prompt_ids=[x.strip() for x in args.prompts.split(",") if x.strip()],
            arm_names=[x.strip() for x in args.arms.split(",") if x.strip()],
            reps=args.reps,
            dry_run=args.dry_run,
        )
    elif args.command == "assemble":
        summary = assemble(args.run, args.manifest, args.out)
        for pid, entry in summary["prompts"].items():
            print(f"{pid}: {entry['speedup_vs_dflash']:.2f}x DFlash, {entry['speedup_vs_bf16']:.2f}x BF16")


if __name__ == "__main__":
    main()
