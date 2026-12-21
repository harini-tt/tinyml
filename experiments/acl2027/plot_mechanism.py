"""Render the cap-selection figure as native PGFPlots using the paper's colors."""

import argparse
import csv
from pathlib import Path

CAPS = (16, 32, 48, 64, 96, 128)


def extract(root, name):
    with (root / name).open() as f:
        rows = list(csv.DictReader(f))
    lookup = {(float(r["delta"]), int(r["cap"])): r for r in rows}
    if len(rows) != 12 or set(lookup) != {(d, k) for d in (0, 1) for k in CAPS}:
        raise ValueError("Incomplete or duplicated cap sweep")
    return lookup


def axis(data, measure, predicted, label, ticks, ymin, scale):
    a = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[base,width=.375\linewidth,height=3.05cm,",
        r"xmin=10,xmax=134,xtick={16,32,48,64,96,128},xlabel={Buffer cap $K$},",
        rf"ymin={ymin},ymax=104,ytick={{{ticks}}},ylabel={{{label}}}]",
    ]
    for delta, color, mark in [(0, "fixed", "square*"), (1, "screen", "*")]:
        for field, style in [
            (predicted, "dashed,no marks"),
            (measure, f"only marks,mark={mark},mark size=1.65pt"),
        ]:
            pairs = [(k, float(data[delta, k][field]) * scale) for k in CAPS]
            if not all(0 <= val <= 100.001 for k, val in pairs):
                raise ValueError("Invalid percentage")
            coords = " ".join(f"({k},{val:.2f})" for k, val in pairs)
            a.append(rf"\addplot[{color},thick,{style}] coordinates {{{coords}}};")
    return "\n".join(a + [r"\end{axis}", r"\end{tikzpicture}"])


def figure(root):
    left = axis(
        extract(root, "width_transfer.csv"),
        "actual_pct",
        "cv_pred_pct",
        r"Accepted share (\%)",
        "20,40,60,80,100",
        20,
        1,
    )
    right = axis(
        extract(root, "cost_width.csv"),
        "relative_decode",
        "relative_prediction",
        r"Relative decode rate (\%)",
        "40,60,80,100",
        40,
        100,
    )
    return "\n".join(
        (
            r"\begin{figure*}[t]",
            r"\centering",
            r"{\small \textcolor{fixed}{$\blacksquare$}\, Zero slack \qquad "
            r"\textcolor{screen}{$\bullet$}\, One nat \qquad "
            r"\tikz[baseline=-.45ex]\draw[thick,dashed] (0,0)--(.54,0);\, Predicted}\par\smallskip",
            left,
            r"\hspace{.04\linewidth}",
            right,
            r"\caption{Measured points and predictions from $K=64$ traces on Qwen3-8B (L40S, Standard),"
            r" with each series of decode rates normalized to its own fastest cap.}",
            r"\label{fig:mechanism}",
            r"\end{figure*}",
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("analysis", type=Path)
    args = p.parse_args()
    print(figure(args.analysis))
