"""Build compact comparison tables from aggregate CSVs, without running inference."""

import argparse
from pathlib import Path

from experiments import accuracy, batch_scaling, buffer_sweep, main_results, replica_precision, slack_sweep
from experiments._tables import DATA, read, write

REPORTS = (main_results, accuracy, slack_sweep, buffer_sweep, batch_scaling, replica_precision)


def interval(value, low, high):
    if not value:
        return "—"
    return f"{float(value):.4f}× [{float(low):.4f}, {float(high):.4f}]"


def paper_tables(data):
    yield "# Completion-time comparisons"
    yield ("\nSpeedup is baseline time divided by candidate time on matched prompts, "
           "not a ratio of tokens/s. Brackets show paired 95% intervals. "
           "All tables below use batch size 1.\n")
    yield "## Four models on L40S · Standard"
    yield ("\nCells show speedup / accepted draft tokens per BF16 check. "
           "Pooled results use the full panel, not a mean of task speedups.\n")
    results = {}
    for row in main_results.measurements(data):
        cells = results.setdefault((row["policy"], row["model"]), {})
        cells[row["dataset"]] = f"{float(row['speedup']):.2f}× / {float(row['accepted_per_check']):.1f}"
    for policy, control in (("Exact", "stock DFlash"), ("Relaxed", "tuned DFlash, both at δ = 1")):
        yield f"### {policy} vs. {control}\n"
        yield "| Model | GSM8K | HumanEval | MBPP | MT-Bench | Pooled |"
        yield "|---|---:|---:|---:|---:|---:|"
        for (mode, model), cells in results.items():
            if mode == policy:
                values = [cells[k] for k in ("gsm8k", "humaneval", "mbpp", "chat", "all")]
                yield f"| {model} | " + " | ".join(values) + " |"
        yield ""

    yield "## Qwen3-8B on L40S · all methods"
    yield ("\nMatched DFlash uses the same slack as the hierarchy. τ is the pooled "
           "number of tokens per verifier pass; TTFT is mean time to first token. "
           "The unchecked 4-bit method has no BF16 verification. The 12-arm CSVs "
           "report per-task BF16 speedups but only pooled τ and intervals.\n")
    for panel, title in (("standard", "Standard"), ("ood", "Untouched")):
        yield f"### {title}\n"
        yield "| Method | Tokens/s | vs. greedy BF16 | vs. matched DFlash | τ | TTFT (ms) |"
        yield "|---|---:|---:|---:|---:|---:|"
        for r in read(data, f"table_{panel}_12arms"):
            bf16 = interval(r["speedup_vs_bf16"], r["speedup_vs_bf16_ci_low"],
                            r["speedup_vs_bf16_ci_high"])
            direct = interval(r["speedup_vs_matched_direct"], r["speedup_vs_direct_ci_low"],
                              r["speedup_vs_direct_ci_high"])
            yield (f"| {r['label']} | {r['tok_per_s']} | {bf16} | {direct} | "
                   f"{r['tau'] or '—'} | {r['mean_ttft_ms']} |")
        yield ""

    if data.resolve() == DATA or (data / "hardware.csv").is_file():
        yield "## Qwen3-8B hardware transfer"
        yield ("\nEach control is tuned DFlash on the same GPU at the same slack. "
               "The panels share 32 chat prompts and are not pooled.\n")
        yield "| Panel | GPU | Prompts | δ (nats) | vs. matched DFlash |"
        yield "|---|---|---:|---:|---:|"
        for r in read(data, "hardware"):
            if r["reference"] != f"direct_d{r['delta']}":
                raise ValueError(f"Expected matched DFlash, got {r['reference']}")
            panel = {"standard": "Standard", "ood": "Untouched"}[r["suite"]]
            speed = interval(r["speedup"], r["speedup_lo"], r["speedup_hi"])
            yield f"| {panel} | {r['gpu']} | {r['prompts']} | {r['delta']} | {speed} |"
        yield ""

    yield "## Reading the companion results\n"
    yield ("- `accuracy.csv`: percentage-point changes from greedy BF16, "
           "with an unweighted mean over five graded tasks.")
    yield ("- `batch_scaling.csv`: fixed-round **throughput ratios** vs. matched "
           "DFlash at the same batch size, on a 256-prompt Standard subset.")
    yield ("- `slack_sweep.csv`, `buffer_sweep.csv` and `replica_precision.csv`: "
           "completion-time ratios vs. matched DFlash in separate runs. "
           "Do not substitute the main-panel speedups for these measurements.")
    yield ("- `main_results.csv`: pooled four-model comparisons with the recorded "
           "DFlash control and paired interval.")
    if data.resolve() == DATA:
        yield ("- `fig_gemma_decode_phases.pdf`: separate synchronized exact-mode "
               "replays on L40S (16 prompts per task). Decode ms/token includes "
               "synchronization but excludes prefill; it is not end-to-end latency.")
        yield ("\nSources: `poster/final/data/*.csv` and "
               "`poster/exp1_four_models/data/gemma_decode_phases.csv`.")


def generate(output: Path, data: Path = DATA):
    output.mkdir(parents=True, exist_ok=False)
    for module in REPORTS:
        name = module.__name__.split(".")[-1]
        with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            write(stream, module.table(data))
    with (output / "paper.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(paper_tables(data)) + "\n")


def verify(output: Path, reference: Path):
    """Compare both the CSV inventory and the contents of every table."""
    expected = {p.name for p in reference.glob("*.csv")}
    actual = {p.name for p in output.glob("*.csv")}
    if not expected or expected != actual:
        raise ValueError(f"Reference CSV set mismatch: missing={sorted(expected - actual)}, "
                         f"unexpected={sorted(actual - expected)}")
    for name in sorted(expected):
        if (output / name).read_bytes() != (reference / name).read_bytes():
            raise ValueError(f"{name} differs from the reference in {reference}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Directory of aggregate CSVs")
    parser.add_argument("--output", type=Path, required=True, help="New directory for CSV and Markdown reports")
    parser.add_argument("--reference", type=Path, help="Check the complete CSV set against this directory")
    args = parser.parse_args()
    generate(args.output, args.data)
    if args.reference:
        verify(args.output, args.reference)
