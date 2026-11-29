"""Re-score saved BF16 proposal buffers on MPS or CPU without loading a language model."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import torch


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay(directory, device):
    records = directory / "method/records.jsonl"
    trace = directory / "cycles.jsonl"
    requests = {r["request_ids"][0] for r in rows(records)}
    cycles = [c for c in rows(trace) if c["request"] in requests]
    if not cycles or not (directory / "acceptance.json").exists():
        raise ValueError("Expected a completed request-matched trace")
    (delta,) = {c["delta"] for c in cycles}
    levels = (0, 0.25, 0.5, 1)
    if delta not in levels:
        raise ValueError("Unexpected generation threshold")
    counts = torch.zeros((len(levels),), dtype=torch.int64, device=device)
    total_proposed = 0
    for offset in range(0, len(cycles), 256):
        batch = cycles[offset : offset + 256]
        lengths = [r["drafted"] for r in batch]
        width = max(lengths)
        sizes = torch.tensor(lengths, device=device)
        pos = torch.arange(width, device=device).expand(len(batch), -1)

        def padded(key, value, dtype):
            return torch.tensor(
                [r[key] + [value] * (width - len(r[key])) for r in batch],
                dtype=dtype,
                device=device,
            )

        equal = padded("argmax_matches", False, torch.bool)
        stop = padded("stop_mismatches", False, torch.bool)
        gaps = padded("gaps", 0.0, torch.float32)
        for idx, level in enumerate(levels):
            passed = equal if level == 0 else equal | (~stop & (gaps <= level))
            first_fail = torch.where((pos < sizes[:, None]) & ~passed, pos, width).amin(
                dim=1
            )
            accepted = torch.minimum(first_fail, sizes)
            if level == delta:
                committed = torch.minimum(accepted + 1, sizes)
                if accepted.tolist() != [
                    c["accepted"] for c in batch
                ] or committed.tolist() != [c["committed"] for c in batch]:
                    raise ValueError(
                        "GPU replay disagrees with native acceptance or committed length"
                    )
            counts[idx] += accepted.sum()
        total_proposed += sum(lengths)
    accepted = counts.tolist()
    if accepted != sorted(accepted):
        raise ValueError("Fixed-buffer acceptance decreased with a looser threshold")
    native = json.loads((directory / "acceptance.json").read_text())["metrics"]["all"]
    if (native["outer_checks"], native["proposed"], native["accepted"]) != (
        len(cycles),
        total_proposed,
        accepted[levels.index(delta)],
    ):
        raise ValueError("Totals differ from the validated native analysis")
    return {
        "requests": len(requests),
        "checks": len(cycles),
        "proposed": total_proposed,
        "observed_delta": delta,
        "trace_sha256": sha(trace),
        "records_sha256": sha(records),
        "fixed_proposal_sweep": {
            str(level): {
                "accepted": n,
                "accepted_fraction": n / total_proposed,
                "accepted_per_check": n / len(cycles),
            }
            for level, n in zip(levels, accepted, strict=True)
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("mps", "cpu"), default="mps")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("allocations", type=Path, nargs="+")
    args = cli.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("This PyTorch installation cannot use Metal")
    start = monotonic()
    arms = {}
    for allocation in args.allocations:
        job = allocation.parent.name
        design = json.loads((allocation / "design.json").read_text())
        for a in design["arms"]:
            trace = allocation / "trace" / a["name"]
            if (trace / "acceptance.json").is_file():
                arms[job + "/" + a["name"]] = dict(
                    model=design["model"],
                    source_gpu=design["gpu"],
                    width=a["width"],
                    **replay(trace, args.device),
                )
    if not arms:
        raise ValueError("No completed traces")
    if args.device == "mps":
        torch.mps.synchronize()
    output = dict(
        device=args.device,
        torch=str(torch.__version__),
        seconds=monotonic() - start,
        arms=arms,
        interpretation="Fixed recorded histories and proposal lengths. The alternate thresholds do not regenerate answers or measure completion time.",
    )
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(
        f"{len(arms)} arms, {sum(a['checks'] for a in arms.values())} native decisions, {sum(a['proposed'] for a in arms.values())} candidate tokens, {output['seconds']:.2f} s on {args.device}"
    )
