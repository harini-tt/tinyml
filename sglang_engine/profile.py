"""Measure verification latency against width on the live servers, then size the buffer.

    python -m sglang_engine.profile --model qwen3_8b --replica-precision nvfp4 \
        --manifest data/manifests/calibration.jsonl --output runs/sglang/profile-qwen3_8b.json

For the BF16 target and for the replica it records, per verification width w (number of
buffered tokens scored in one causal pass; the server forwards w + 1 positions):
latency samples, the median curve, a fixed-cost + per-token fit, the knee, and a
roofline (weight bytes one pass must read / HBM bandwidth) next to the measured floor,
so the share of the floor that memory bandwidth can explain is visible instead of
assumed. The BF16 curve sets the buffer cap K, the replica curve the inner block size.

The measurement loop is transport-agnostic and unit-tested with a fake engine and clock.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable, Sequence

from steve.utils import Tokens

from . import buffer
from .cycle import Engine, truncate

# Finer than the study grid below 8 (the replica's knee is expected early), and on both
# sides of every prefill-graph bucket edge up to 128 positions: width w forwards w + 1
# positions, so 31/32, 47/48, 63/64 straddle the 32-, 48- and 64-token graphs
# (buffer.prefill_graph_bucket). 127/128 also straddles the 128-row tile of the NVFP4
# activation scale layout (sglang srt/layers/quantization/fp4_utils.py:67-71).
DEFAULT_WIDTHS = (0, 1, 2, 3, 4, 7, 8, 11, 15, 16, 23, 24, 31, 32, 47, 48, 63, 64, 79, 95, 127, 128)

# Nominal B200 HBM3e bandwidth. NOT taken from any source read for this package; it is a
# vendor headline figure used only to draw the roofline. Override with --hbm-gb-per-s.
NOMINAL_B200_HBM_GB_PER_S = 8000.0


def continuation(engine: Engine, prefix: Tokens, length: int, eos: frozenset[int]) -> Tokens:
    """The server's own greedy continuation: realistic tokens to verify."""
    tokens: Tokens = ()
    while len(tokens) < length:
        new = truncate(engine.fill(prefix + tokens, length - len(tokens), eos).tokens, length, eos)
        if not new:
            break
        tokens += new
        if tokens[-1] in eos:
            break
    return tokens


def measure_widths(
    engine: Engine,
    prefixes: Sequence[Tokens],
    widths: Iterable[int],
    eos: frozenset[int],
    *,
    repetitions: int = 5,
    warmup: int = 2,
    clock: Callable[[], float] = perf_counter,
    seed: int = 0,
) -> list[dict]:
    """Time one-pass scoring at each width; returns one row per timed request.

    Every request re-scores the same continuation of the same prefix, so the radix
    cache serves the prefix and the server computes exactly width + 1 positions
    (client.score_request). Widths are visited in shuffled order within each
    repetition so drift does not masquerade as a slope. A prompt whose continuation
    ends (EOS) before a width is simply not measured at that width.
    """
    widths = sorted(set(int(w) for w in widths))
    if not widths or widths[0] < 0 or repetitions < 1:
        raise ValueError("Need nonnegative widths and at least one repetition")
    rng = random.Random(seed)
    rows = []
    for index, prefix in enumerate(prefixes):
        tokens = continuation(engine, prefix, widths[-1], eos)
        usable = [w for w in widths if w <= len(tokens)]
        for w in usable[-1:] * warmup:  # Populate the cache and any lazy kernels.
            engine.score(prefix, tokens[:w])
        for repetition in range(repetitions):
            order = usable[:]
            rng.shuffle(order)
            for w in order:
                began = clock()
                scored = engine.score(prefix, tokens[:w])
                elapsed = clock() - began
                if len(scored.rows) != w + 1:
                    raise ValueError("Profile reply is not aligned with the candidates")
                rows.append(
                    {
                        "prompt": index,
                        "prefix_tokens": len(prefix),
                        "repetition": repetition,
                        "width": w,
                        "positions": w + 1,
                        "graph_bucket": buffer.prefill_graph_bucket(w + 1),
                        "latency_s": elapsed,
                        "server_s": scored.server_seconds,
                        "cached_tokens": scored.cached_tokens,
                        **({"server_timing": scored.timing} if scored.timing else {}),
                    }
                )
    if not rows:
        raise ValueError("Nothing was measured")
    return rows


def measure_decode(
    engine: Engine,
    prefixes: Sequence[Tokens],
    tokens: int,
    eos: frozenset[int],
    clock: Callable[[], float] = perf_counter,
) -> dict:
    """Plain greedy generation: seconds per committed token and per server round."""
    seconds = generated = rounds = accepted = proposed = 0
    server: dict[str, float] = {}
    for prefix in prefixes:
        engine.fill(prefix, min(tokens, 8), eos)  # Warm the prefix.
        began = clock()
        filled = engine.fill(prefix, tokens, eos)
        seconds += clock() - began
        if filled.timing and filled.server_seconds is not None:
            for phase, value in {**filled.timing, "e2e": filled.server_seconds}.items():
                server[phase] = server.get(phase, 0.0) + value
        generated += len(truncate(filled.tokens, tokens, eos))
        rounds += filled.rounds
        accepted += filled.accepted
        proposed += filled.proposed
    if not generated:
        raise ValueError("Decode profile generated nothing")
    return {
        "tokens": generated,
        "seconds": seconds,
        "seconds_per_token": seconds / generated,
        "tokens_per_second": generated / seconds,
        "rounds": rounds,
        "seconds_per_round": seconds / rounds if rounds else None,
        "tokens_per_round": generated / rounds if rounds else None,
        "draft_acceptance": accepted / proposed if proposed else None,
        # Summed server-side phases (--enable-metrics): e2e - first_token_latency is
        # the time spent on the tokens after the first, without the request's prefill.
        **({"server_timing": server} if server else {}),
    }


def summarize(rows: list[dict], pass_bytes: float | None, bandwidth_bytes_per_s: float) -> dict:
    """Curve, fit and (when the checkpoint size is known) the roofline split."""
    points = buffer.aggregate((row["width"], row["latency_s"]) for row in rows)
    result = {
        "points": [vars(point) for point in points],
        "fit": vars(buffer.fit_cost(points)) if len(points) > 1 else None,
    }
    if pass_bytes and result["fit"]:
        result["memory_bound"] = buffer.memory_bound_report(
            buffer.fit_cost(points), pass_bytes, bandwidth_bytes_per_s
        )
    return result


def report(
    target_rows: list[dict],
    replica_rows: list[dict] | None,
    *,
    tolerance: float,
    study: dict,
    bandwidth_bytes_per_s: float,
    target_pass_bytes: float | None = None,
    replica_pass_bytes: float | None = None,
    max_block_size: int | None = None,
    snap_to_grid: bool = True,
) -> dict:
    """Everything the buffer decision rests on, plus the decision as a Schedule."""
    pilot = study.get("pilot", {})

    def curve(rows):
        # Width 0 is the "one position" floor; keep it in the curve but never choose it.
        return buffer.aggregate((r["width"], r["latency_s"]) for r in rows)

    target_points = curve(target_rows)
    replica_points = curve(replica_rows) if replica_rows else None
    choice = buffer.choose_schedule(
        [p for p in target_points if p.width > 0],
        [p for p in replica_points if p.width > 0] if replica_points else None,
        tolerance=tolerance,
        block_sizes=pilot.get("block_sizes") if snap_to_grid else None,
        buffer_caps=pilot.get("buffer_caps") if snap_to_grid else None,
        max_block_size=max_block_size,
    )
    return {
        "tolerance": tolerance,
        "schedule": vars(choice.schedule),
        "selected_widths": {"target": choice.target_width, "replica": choice.replica_width},
        "clamped": list(choice.clamped),
        "target": summarize(target_rows, target_pass_bytes, bandwidth_bytes_per_s),
        "replica": summarize(replica_rows, replica_pass_bytes, bandwidth_bytes_per_s)
        if replica_rows
        else None,
        "bandwidth_bytes_per_s": bandwidth_bytes_per_s,
        "bandwidth_is_nominal": bandwidth_bytes_per_s == NOMINAL_B200_HBM_GB_PER_S * 1e9,
    }


def _pass_bytes(path: str | None) -> float | None:
    if not path:
        return None
    local = Path(path)
    if not local.exists():
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

        try:
            local = Path(snapshot_download(path, local_files_only=True))
        except (LocalEntryNotFoundError, HFValidationError):
            return None
    try:
        return float(buffer.safetensors_pass_bytes(local)["pass_bytes"])
    except FileNotFoundError:
        return None


def main(argv=None):
    from steve.config import Experiment, load_study
    from benchmarks.datasets import format_prompt
    from steve.utils import read_jsonl

    from .runtime import sglang_runtime

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", default="configs/study.toml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--replica-precision", help="Omit to profile the BF16 target only")
    parser.add_argument("--manifest", required=True, help="Calibration prompts (JSONL)")
    parser.add_argument("--prompts", type=int, default=4)
    parser.add_argument("--widths", default=",".join(map(str, DEFAULT_WIDTHS)))
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--decode-tokens", type=int, default=256)
    parser.add_argument("--tolerance", type=float, default=0.10)
    parser.add_argument("--hbm-gb-per-s", type=float, default=NOMINAL_B200_HBM_GB_PER_S)
    parser.add_argument("--no-grid", action="store_true", help="Do not snap to the pilot grid")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    study = load_study(args.study)
    widths = [int(w) for w in args.widths.split(",")]
    manifest_sha = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    prompts = read_jsonl(args.manifest)[: args.prompts]
    measured = {}
    experiments = [("target", Experiment(args.model, "bf16_ar"))]
    if args.replica_precision:
        experiments.append(
            ("replica", Experiment(args.model, "replica_ar", None, args.replica_precision))
        )
    metadata = {}
    for role, experiment in experiments:
        runtime = sglang_runtime(experiment, study)
        try:
            engine = runtime.engine(experiment)
            prefixes = [runtime.encode(format_prompt(p), study["thinking"]) for p in prompts]
            eos = runtime.eos_token_ids
            measured[role] = {
                "rows": measure_widths(engine, prefixes, widths, eos, repetitions=args.repetitions),
                "decode": measure_decode(engine, prefixes, args.decode_tokens, eos),
                "checkpoint": runtime.checkpoint(experiment),
            }
            metadata[role] = runtime.metadata
        finally:
            runtime.close()
    result = report(
        measured["target"]["rows"],
        measured.get("replica", {}).get("rows"),
        tolerance=args.tolerance,
        study=study,
        bandwidth_bytes_per_s=args.hbm_gb_per_s * 1e9,
        target_pass_bytes=_pass_bytes(measured["target"]["checkpoint"]),
        replica_pass_bytes=_pass_bytes(measured.get("replica", {}).get("checkpoint")),
        max_block_size=study.get("sglang", {}).get("max_block_size", 16),
        snap_to_grid=not args.no_grid,
    )
    result.update(
        manifest_sha256=manifest_sha,
        model=args.model,
        replica_precision=args.replica_precision,
        decode={role: m["decode"] for role, m in measured.items()},
        backend=metadata,
        samples={role: m["rows"] for role, m in measured.items()},
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("schedule", "selected_widths", "clamped")}))
    for role in measured:
        bound = result[role].get("memory_bound")
        if bound:
            print(
                f"{role}: floor {bound['measured_floor_s'] * 1e3:.2f} ms, roofline "
                f"{bound['roofline_s'] * 1e3:.2f} ms ({bound['bandwidth_fraction']:.0%} "
                f"bandwidth), knee {bound['knee_width']}, slope "
                f"{bound['per_token_s'] * 1e6:.0f} us/token"
            )
    return result


if __name__ == "__main__":
    main()
