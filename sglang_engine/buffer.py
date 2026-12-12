"""Pick the outer buffer cap K and the inner block size from measured latency curves.

Premise (from the proposal): at batch size one a forward pass is dominated by streaming
the weights out of HBM, so verifying w tokens costs about the same as one token until the
width-dependent work (GEMM compute, attention over the KV cache, logits) catches up. The
buffer should fill that otherwise idle compute and stop at the knee.

Everything here is pure arithmetic over (width, seconds) samples: no GPU, no SGLang. The
numbers come from `sglang_engine.profile`. Nothing in this file assumes where the knee
is; if the curve is not flat anywhere (overhead- or compute-bound pass) the fit says so.
"""

import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Iterable, Sequence

from steve.config import Schedule

# Tensors that a text-only decode step does not stream in full. Token embeddings are a
# row gather, the vision tower and the Qwen3.5 MTP head are not executed.
NOT_READ_PER_PASS = ("embed_tokens", "visual.", "vision_tower", "mtp.")


@dataclass(frozen=True)
class WidthPoint:
    width: int
    latency_s: float  # Median over repetitions.
    samples: int
    spread_s: float  # max - min over repetitions; a noise indicator, not a CI.


def aggregate(samples: Iterable[tuple[int, float]]) -> list[WidthPoint]:
    """Collapse raw (width, seconds) repetitions into one median point per width."""
    by_width: dict[int, list[float]] = {}
    for width, seconds in samples:
        if width < 0 or not seconds > 0:
            raise ValueError("Widths must be nonnegative and latencies positive")
        by_width.setdefault(int(width), []).append(float(seconds))
    if not by_width:
        raise ValueError("No profile samples")
    return [
        WidthPoint(width, median(values), len(values), max(values) - min(values))
        for width, values in sorted(by_width.items())
    ]


@dataclass(frozen=True)
class CostFit:
    """latency(w) ~= floor_s for w <= knee_width, floor_s + slope_s * (w - knee_width) after.

    fixed_s / per_token_s are the plain straight-line fit over every width (the
    "fixed cost + per-token slope" view); breakeven_width = fixed_s / per_token_s is the
    width at which width-dependent work equals the fixed cost. knee_width is None when
    no measured width shows a rise (measure wider) and equals the smallest measured
    width when latency scales with width from the start (no flat region at all).
    """

    floor_s: float
    slope_s: float
    knee_width: int | None
    fixed_s: float
    per_token_s: float
    breakeven_width: float | None
    rmse_s: float


def _line(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float]:
    """Least-squares intercept, slope and sum of squared errors."""
    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    var = sum((x - mean_x) ** 2 for x in xs)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / var if var else 0.0
    intercept = mean_y - slope * mean_x
    return intercept, slope, sum((intercept + slope * x - y) ** 2 for x, y in zip(xs, ys))


def fit_cost(points: Sequence[WidthPoint], min_rise: float = 0.02) -> CostFit:
    """Fit the flat-then-linear hinge by scanning the knee over the measured widths.

    min_rise is the fraction of the floor the last point must exceed the floor by before
    a knee is reported at all; below it the curve is called flat (knee_width None).
    """
    if len(points) < 2:
        raise ValueError("Need at least two widths to fit a cost curve")
    widths = [float(p.width) for p in points]
    latencies = [p.latency_s for p in points]
    fixed, per_token, _ = _line(widths, latencies)
    best = None
    for knee in widths[:-1]:
        floor, slope, sse = _line([max(0.0, w - knee) for w in widths], latencies)
        if slope < 0:  # A falling tail is noise, not a knee: refit as flat.
            floor, slope = sum(latencies) / len(latencies), 0.0
            sse = sum((floor - y) ** 2 for y in latencies)
        # Strict improvement only: among equally good fits the earliest knee wins, so a
        # flat curve never reports a late knee by accident.
        if best is None or sse < best[2] - 1e-18:
            best = (floor, slope, sse, int(knee))
    floor, slope, sse, knee = best
    rise = slope * (widths[-1] - knee)
    return CostFit(
        floor_s=floor,
        slope_s=slope,
        knee_width=knee if rise > min_rise * floor else None,
        fixed_s=fixed,
        per_token_s=per_token,
        breakeven_width=fixed / per_token if per_token > 0 and fixed > 0 else None,
        rmse_s=(sse / len(points)) ** 0.5,
    )


def select_width(points: Sequence[WidthPoint], tolerance: float) -> int:
    """Largest measured width still on the flat part of the curve.

    Rule: the floor is the cheapest measured pass. Starting at that width, walk up the
    measured widths while latency <= floor * (1 + tolerance) and return the last width
    that satisfies it. The walk stops at the first violation, so a later dip (noise, or
    a different kernel path) never extends the choice across a step.

    tolerance is the explicit price: 0.10 means "accept at most 10% more latency than
    the cheapest pass in exchange for a wider verification".
    """
    if tolerance < 0:
        raise ValueError("Tolerance must be nonnegative")
    if not points:
        raise ValueError("No profile points")
    ordered = sorted(points, key=lambda p: p.width)
    start = min(range(len(ordered)), key=lambda i: (ordered[i].latency_s, ordered[i].width))
    limit = ordered[start].latency_s * (1 + tolerance)
    chosen = ordered[start].width
    for point in ordered[start + 1 :]:
        if point.latency_s > limit:
            break
        chosen = point.width
    return chosen


def snap_down(value: int, grid: Sequence[int] | None) -> tuple[int, bool]:
    """Largest grid entry <= value; the smallest entry (and clamped=True) if none fits."""
    if not grid:
        return value, False
    fitting = [g for g in grid if g <= value]
    return (max(fitting), False) if fitting else (min(grid), True)


@dataclass(frozen=True)
class BufferChoice:
    schedule: Schedule
    target_width: int  # Raw selection on the BF16 curve, before grid snapping.
    replica_width: int | None
    target_fit: CostFit
    replica_fit: CostFit | None
    tolerance: float
    clamped: tuple[str, ...]  # Which fields were forced onto a grid/limit.

    def to_dict(self) -> dict:
        return asdict(self)


def choose_schedule(
    target_points: Sequence[WidthPoint],
    replica_points: Sequence[WidthPoint] | None = None,
    *,
    tolerance: float = 0.10,
    block_sizes: Sequence[int] | None = None,
    buffer_caps: Sequence[int] | None = None,
    max_block_size: int | None = None,
    default_block_size: int = 8,
) -> BufferChoice:
    """BF16 knee -> buffer cap K; replica knee -> inner block size.

    The replica reads fewer bytes per pass, so its knee is expected at a smaller width
    than the target's; the two are selected independently. max_block_size is the
    drafter's trained block size (a DFlash head cannot draft more than that per round).
    Passing the pilot grids makes the result a member of them, which `config.build_plan`
    requires of schedule locks.
    """
    clamped = []
    target_width = select_width(target_points, tolerance)
    cap, forced = snap_down(max(target_width, 1), buffer_caps)
    if forced:
        clamped.append("buffer_cap")
    replica_width = None
    block = default_block_size
    if replica_points:
        replica_width = select_width(replica_points, tolerance)
        block = max(replica_width, 1)
    if max_block_size is not None and block > max_block_size:
        block = max_block_size
        clamped.append("block_size<=drafter")
    block, forced = snap_down(block, block_sizes)
    if forced:
        clamped.append("block_size")
    if block > cap:  # A block wider than the buffer is truncated by the cap anyway.
        block, _ = snap_down(cap, block_sizes)
        clamped.append("block_size<=buffer_cap")
    return BufferChoice(
        schedule=Schedule(block_size=block, buffer_cap=cap),
        target_width=target_width,
        replica_width=replica_width,
        target_fit=fit_cost(target_points),
        replica_fit=fit_cost(replica_points) if replica_points else None,
        tolerance=tolerance,
        clamped=tuple(clamped),
    )


def prefill_graph_bucket(positions: int, max_tokens: int = 16384) -> int | None:
    """Token count SGLang pads a prefill/extend forward of `positions` tokens to.

    This is the one "tile" in the BF16 verification path that is known from source
    rather than measured: prefill CUDA graphs are captured at fixed token counts
    4, 8, ..., 32, 48, 64, ..., 256, 288, ... and a forward is padded up to the next
    one. Fewer than 4 positions pad to 4; beyond that a pad that more than doubles the
    forward runs eagerly instead (None here), as does anything past the largest graph.
    sglang @ a3f0bff5: srt/arg_groups/cuda_graph_hook.py:576-593,
    srt/model_executor/runner/prefill_cuda_graph_runner.py:192,1558-1567.

    A verification of K buffered tokens forwards K + 1 positions, so K = 31, 47, 63
    exactly fill a bucket while K = 32, 48, 64 spill into the next one. Whether the
    spill costs anything is what the profile measures; this only says where to look.
    """
    if positions < 1:
        raise ValueError("A forward has at least one position")
    sizes = (
        list(range(4, 33, 4))
        + list(range(48, 257, 16))
        + list(range(288, 513, 32))
        + list(range(576, 1025, 64))
        + list(range(1280, 4097, 256))
        + list(range(4608, max_tokens + 1, 512))
    )
    bucket = next((size for size in sizes if size >= positions), None)
    if bucket is None or (positions >= sizes[0] and bucket > 2 * positions):
        return None
    return bucket


# --- Roofline: how much of the measured floor can memory bandwidth explain? ------------


def safetensors_pass_bytes(
    checkpoint: str | Path, not_read: Sequence[str] = NOT_READ_PER_PASS
) -> dict:
    """Bytes of weights one decode step streams, from safetensors headers only.

    Reads the 8-byte length + JSON header of every *.safetensors file in a local
    checkpoint directory (no tensor data, no torch). Tensors whose name contains any
    `not_read` fragment are reported separately. This is storage size, which for packed
    4-bit formats is what the kernel actually reads (packed weights + block scales).
    """
    read = skipped = 0
    by_dtype: dict[str, int] = {}
    files = sorted(Path(checkpoint).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files under {checkpoint}")
    for file in files:
        with file.open("rb") as stream:
            (header_len,) = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(header_len))
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            if any(fragment in name for fragment in not_read):
                skipped += end - start
            else:
                read += end - start
                by_dtype[entry["dtype"]] = by_dtype.get(entry["dtype"], 0) + end - start
    return {"pass_bytes": read, "not_read_bytes": skipped, "bytes_by_dtype": by_dtype}


def roofline_seconds(pass_bytes: float, bandwidth_bytes_per_s: float) -> float:
    """Lower bound for one memory-bound pass: every weight byte crosses HBM once."""
    if pass_bytes <= 0 or bandwidth_bytes_per_s <= 0:
        raise ValueError("Bytes and bandwidth must be positive")
    return pass_bytes / bandwidth_bytes_per_s


def memory_bound_report(fit: CostFit, pass_bytes: float, bandwidth_bytes_per_s: float) -> dict:
    """Split the measured floor into the bandwidth roofline and everything else.

    bandwidth_fraction near 1 means the pass is memory bound (speculation has idle
    compute to fill); a small fraction means per-step overhead or compute is the
    ceiling and a wider verification will not be "free".
    """
    roofline = roofline_seconds(pass_bytes, bandwidth_bytes_per_s)
    return {
        "pass_bytes": pass_bytes,
        "bandwidth_bytes_per_s": bandwidth_bytes_per_s,
        "roofline_s": roofline,
        "measured_floor_s": fit.floor_s,
        "overhead_s": fit.floor_s - roofline,  # Negative => bandwidth figure too low.
        "bandwidth_fraction": roofline / fit.floor_s,
        "per_token_s": fit.per_token_s,
        "knee_width": fit.knee_width,
        "breakeven_width": fit.breakeven_width,
    }


def pass_bytes_for_fraction(
    fraction: float, overhead_s: float, bandwidth_bytes_per_s: float
) -> float:
    """Weight bytes per pass needed for bandwidth to be `fraction` of a step.

    Solves roofline / (roofline + overhead_s) = fraction. Use it with the measured
    overhead to ask how large a model must be, at a given precision, to stay memory
    bound: params ~= bytes / bytes_per_param (2.0 for BF16; ~0.5625 for NVFP4 including
    its FP8 block scales; ~0.53 for INT4 group-128, before unquantized layers).
    """
    if not 0 < fraction < 1 or overhead_s <= 0:
        raise ValueError("Need 0 < fraction < 1 and a positive overhead")
    return fraction / (1 - fraction) * overhead_s * bandwidth_bytes_per_s
