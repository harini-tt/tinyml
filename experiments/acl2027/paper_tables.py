"""Rebuild the additional ACL tables directly from the checked measurements."""

import argparse
import csv
from pathlib import Path

SAMPLE = [
    "bf16",
    "replica_dflash",
    "direct_d0",
    "direct_d05",
    "direct_d1",
    "hier_d0",
    "hier_d05",
    "hier_d1",
]
LONG = ["bf16", "replica_dflash", "direct_d1", "hier_d1"]
LK = {
    "replica_dflash": "native_4bit",
    "direct_d0": "d0.0",
    "direct_d05": "d0.5",
    "direct_d1": "d1.0",
    "hier_d0": "s0.0",
    "hier_d05": "s0.5",
    "hier_d1": "s1.0",
}


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def aggregate(path, key="arm"):
    data = [r for r in rows(path) if r["task"] == "all"]
    bykey = {r[key]: r for r in data}
    assert len(bykey) == len(data)
    return bykey


def checked(base, n, seeds, arms):
    d = aggregate(base / "summary.csv")
    assert set(d) == set(arms)
    for r in d.values():
        assert (int(r["prompts"]), int(r["seeds"])) == (n, seeds)
        assert int(r["graded"]) == (384 if n == 464 else n) * seeds
        assert abs(float(r["pct_pass"]) - 100 * int(r["passed"]) / int(r["graded"])) < 1e-6
        assert (
            abs(float(r["speed_vs_bf16"]) - float(d["bf16"]["seconds"]) / float(r["seconds"]))
            < 1e-6
        )
    return d


def name(arm):
    if arm == "bf16":
        return "BF16"
    if arm == "replica_dflash":
        return "4-bit"
    return r"\ours" if arm.startswith("hier") else "DFlash"


def delta(arm):
    if "_d" not in arm or arm == "replica_dflash":
        return "--"
    return {"0": "0", "05": "0.5", "1": "1"}[arm.split("_d")[-1]]


def formatrow(items):
    return " & ".join(items) + r" \\"


def beginpanel(title, spec):
    return [
        r"\begin{minipage}[t]{.49\linewidth}\centering",
        r"\textbf{" + title + r"}\par\smallskip",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + spec + r"@{}}",
        r"\toprule",
    ]


def endpanel():
    return [r"\bottomrule", r"\end{tabular*}", r"\end{minipage}"]


def extra(root):
    sample = checked(root / "sampling", 464, 3, SAMPLE)
    greedy = checked(root / "math", 500, 1, LONG)
    recommended = checked(root / "reason", 128, 1, LONG)
    divergence = aggregate(root / "diagnostics" / "kl.csv", "method")
    assert all(int(r["n"]) == 1392 for r in divergence.values())
    assert int(divergence["shared_4bit"]["positions"]) == int(sample["bf16"]["n"])
    lines = [r"\begin{table*}[t]", r"\centering\small\setlength{\tabcolsep}{2pt}"]
    lines += beginpanel(r"(a) Standard, temperature 1", "lcrrrr")
    lines.extend(
        [formatrow(["Method", r"$\delta$", r"Speed", "Tok/s", "Acc.", r"KL"]), r"\midrule"]
    )
    for arm in SAMPLE:
        if arm in ("direct_d0", "hier_d0"):
            lines.append(r"\addlinespace[1.5pt]")
        r = sample[arm]
        kl = 0.0 if arm == "bf16" else float(divergence[LK[arm]]["forward_kl_per_sequence"])
        v = "0" if abs(kl) < 1e-9 else (f"{kl:.2f}" if kl >= 0.01 else f"{kl:.3f}")
        lines.append(
            formatrow(
                [
                    name(arm),
                    delta(arm),
                    f"{float(r['speed_vs_bf16']):.2f}" + r"$\times$",
                    f"{float(r['tokens_per_s']):.0f}",
                    f"{float(r['pct_pass']):.1f}",
                    v,
                ]
            )
        )
    lines += endpanel()
    lines.append(r"\hfill")
    lines += beginpanel(r"(b) MATH-500, thinking enabled", "lcrrrr")
    lines.extend([formatrow(["Method", r"$T$", "Speed", "Tok/s", "Cap", "Acc."]), r"\midrule"])
    for t, study in (("0", greedy), ("0.6", recommended)):
        if t != "0":
            lines.append(r"\addlinespace[3pt]")
        for arm in LONG:
            r = study[arm]
            lines.append(
                formatrow(
                    [
                        name(arm),
                        t,
                        f"{float(r['speed_vs_bf16']):.2f}" + r"$\times$",
                        f"{float(r['tokens_per_s']):.0f}",
                        f"{100 * int(r['capped']) / int(r['prompts']):.1f}",
                        f"{float(r['pct_pass']):.1f}",
                    ]
                )
            )
    lines += endpanel()
    lines.extend(
        [
            r"\caption{Qwen3-8B on the L40S with completion speed relative to BF16 under the same sampling policy, accuracy and cap rates in percent, and forward KL in nats per sequence.}",
            r"\label{tab:extended}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines)


def memory(root):
    stages = ["sampling", "math", "reason"]
    m = {k: rows(root / k / "vram.csv") for k in stages}
    lines = [
        r"\begin{table}[t]",
        r"\centering\small\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}",
        r"\toprule",
        formatrow(["Method", "Setup", "Decode", "Peak", "Long"]),
        r"\midrule",
    ]
    for model in LONG:

        def peaks(stage, metric, model=model):
            return [float(r[metric]) / 1024 for r in m[stage] if r["arm"] == model]

        assert len(peaks("sampling", "max_mib")) == 3 and len(peaks("math", "max_mib")) == 9
        cells = [max(peaks("sampling", k)) for k in ("init_mib", "inference_mib", "max_mib")]
        cells.append(max(peaks("math", "max_mib") + peaks("reason", "max_mib")))
        lines.append(formatrow([name(model)] + [f"{x:.1f}" for x in cells]))
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Maximum observed memory in GiB during initialization, timed generation and all phases on Standard at temperature one, with the overall maximum across both long reasoning runs in the last column.}",
            r"\label{tab:memory}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("analysis", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name_, render in (("extended", extra), ("memory", memory)):
        (args.out / (name_ + ".tex")).write_text(render(args.analysis) + "\n")
