"""Items 3 and 4: acceptance and speed against the acceptance slack delta and the buffer size K.

Draws every figure in this folder from the tables in data/ alone:
  - fig_delta_sweep.{pdf,png}   Item 3: K = 64, no risk cap, delta swept
  - fig_length_sweep.{pdf,png}  Item 9: output length relative to BF16, delta swept
  - fig_buffer_sweep.{pdf,png}  Item 4: K swept for exact, exact + risk cap, and delta = 1.0

The tables are written by tools/plot_exp34_sweeps.py from the raw sweep runs. Every number
(speedups, 95% paired bootstrap intervals, acceptance) is computed there; this file only draws.

    uv run --locked --with matplotlib python poster/exp34_sweeps/plot.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---- Size, type and colour (FIGURES.md). Change these to restyle every figure. ----
COLUMN, PAGE = 3.25, 6.75  # figure widths in inches: one column, full page
PANEL_HEIGHT = 2.0
STYLE = {
    "ours": {"color": "#D55E00", "marker": "o"},
    "dflash": {"color": "#0072B2", "marker": "s"},
}
EXACT, LOSSY, RISK_CAP = "-", "--", ":"
REFERENCE = {"color": "0.6", "linewidth": 0.6, "zorder": 0}
LINE_STYLE = {"Exact": EXACT, "Exact + risk cap": RISK_CAP, "Lossy (δ=1.0)": LOSSY}
LINE_LABEL = {"Exact": "exact", "Exact + risk cap": "exact + risk cap", "Lossy (δ=1.0)": r"$\delta=1$"}
RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "errorbar.capsize": 1.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}
PNG_DPI = 300

# ---- Reading the tables ----
TEXT_COLUMNS = {"run", "arm", "kind", "delta_label", "line"}


def _value(key: str, text: str):
    if key in TEXT_COLUMNS:
        return text
    if text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        return int(text)
    except ValueError:
        return float(text)


def read_table(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return [{k: _value(k, v) for k, v in row.items()} for row in csv.DictReader(f)]


# ---- Drawing ----
def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RC)
    return plt


def _save(plt, fig, path: Path) -> list[Path]:
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=PNG_DPI)
    plt.close(fig)
    return [path.with_suffix(".pdf"), path.with_suffix(".png")]


def _err(rows: list[dict], key: str) -> list[list[float]]:
    return [[r[key] - r[f"{key}_lo"] for r in rows], [r[f"{key}_hi"] - r[key] for r in rows]]


def _plain_log_ticks(ax, ticks) -> None:
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter

    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())


def _legend_order(handles, labels, first="Ours"):
    pairs = sorted(zip(handles, labels), key=lambda hl: not hl[1].startswith(first))
    return [h for h, _ in pairs], [l for _, l in pairs]


def plot_delta(rows: list[dict], out: Path) -> list[Path]:
    """Item 3: acceptance, acceptance length and speedup against delta (K = 64, no risk cap).

    Ties kept (delta = 1e-4) is left out of the plot (it stays in the table): BF16 logits near the
    top value move in steps of 0.125, so delta = 0.1 already keeps only ties, and the two runs
    produced the same tokens on every prompt.
    """
    plt = _pyplot()
    direct = {r["delta"]: r for r in rows if r["kind"] == "direct"}
    curve = sorted((r for r in rows if r["kind"] == "hier" and r["delta_label"] != "ties"),
                   key=lambda r: r["delta"])
    series = (("ours", "Ours", curve), ("dflash", "DFlash", [direct[r["delta"]] for r in curve]))

    fig, axes = plt.subplots(1, 3, figsize=(PAGE, PANEL_HEIGHT))
    for key, label, line in series:
        xs = [r["delta"] for r in line]
        st = STYLE[key]
        axes[0].plot(xs, [r["acceptance_pct"] for r in line], label=label, **st)
        axes[1].plot(xs, [r["tokens_per_check"] for r in line], **st)
        axes[2].errorbar(xs, [r["vs_bf16"] for r in line], yerr=_err(line, "vs_bf16"), elinewidth=0.8, **st)
    axes[1].set_yscale("log")
    _plain_log_ticks(axes[1], [2, 4, 8, 16, 32, 64])
    axes[1].set_ylim(3, 72)
    axes[2].axhline(1, **REFERENCE)
    axes[2].set_ylim(bottom=0.8)
    axes[0].set_ylabel("Draft tokens BF16 accepts (%)")
    axes[1].set_ylabel("Tokens per BF16 pass (log scale)")
    axes[2].set_ylabel(r"Speedup over BF16 ($\times$)")
    for ax in axes:
        ax.set_xlabel(r"Acceptance slack $\delta$")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout(w_pad=2.0)
    return _save(plt, fig, out / "fig_delta_sweep")


def plot_length(rows: list[dict], out: Path, name: str = "fig_length_sweep", note: str | None = None) -> list[Path]:
    """Item 9: mean output length relative to BF16 on the same prompts, against delta.

    One line per method with its 95% paired bootstrap interval as a light band. Ties kept
    (delta = 1e-4) is left out, as in plot_delta: delta = 0.1 produced the same tokens. The y
    range is fixed at +-10% around 1 so a real change would show and noise is not magnified.
    """
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(COLUMN, PANEL_HEIGHT))
    for key, label, kind in (("ours", "Ours", "hier"), ("dflash", "DFlash", "direct")):
        pts = sorted((r for r in rows if r["kind"] == kind and r["delta_label"] != "ties"
                      and r.get("length_vs_bf16") is not None), key=lambda r: r["delta"])
        if not pts:
            continue
        xs = [r["delta"] for r in pts]
        ax.fill_between(xs, [r["length_vs_bf16_lo"] for r in pts], [r["length_vs_bf16_hi"] for r in pts],
                        color=STYLE[key]["color"], alpha=0.12, linewidth=0, zorder=1)
        ax.plot(xs, [r["length_vs_bf16"] for r in pts], label=label, zorder=3 if key == "ours" else 2,
                **STYLE[key])
    ax.axhline(1, **REFERENCE)
    ax.set_ylim(0.9, 1.1)
    ax.set_yticks([0.9, 0.95, 1.0, 1.05, 1.1])
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel(r"Acceptance slack $\delta$")
    ax.set_ylabel(r"Output length vs. BF16 ($\times$)")
    ax.legend(loc="upper left", ncol=2, frameon=False)
    if note:
        fig.text(1.0, -0.02, note, ha="right", va="top", fontsize=6, color="0.4")
    fig.tight_layout()
    return _save(plt, fig, out / name)


def plot_buffer(lines: dict[str, list[dict]], out: Path) -> list[Path]:
    """Item 4: acceptance length, acceptance and speedup against the buffer K."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, PANEL_HEIGHT))
    dflash_drawn = set()
    for name, rows in lines.items():
        hier = sorted((r for r in rows if r["kind"] == "hier"), key=lambda r: r["buffer"])
        ks = [r["buffer"] for r in hier]
        ls = LINE_STYLE[name]
        st = {**STYLE["ours"], "linestyle": ls}
        axes[0].plot(ks, [r["tokens_per_check"] for r in hier], label=f"Ours, {LINE_LABEL[name]}", **st)
        axes[1].plot(ks, [r["acceptance_pct"] for r in hier], **st)
        axes[2].errorbar(ks, [r["vs_bf16"] for r in hier], yerr=_err(hier, "vs_bf16"), elinewidth=0.8, **st)
        d = next(r for r in rows if r["kind"] == "direct")
        if d["delta_label"] not in dflash_drawn:  # one DFlash line per delta (the risk cap is ours only)
            dflash_drawn.add(d["delta_label"])
            dl = {"color": STYLE["dflash"]["color"], "linestyle": ls, "linewidth": 1.0}
            axes[0].axhline(d["tokens_per_check"], label=f"DFlash, {LINE_LABEL[name]}", **dl)
            axes[2].axhline(d["vs_bf16"], **dl)
    axes[2].axhline(1, **REFERENCE)
    axes[2].set_ylim(bottom=0.8)
    axes[0].set_ylabel("Tokens per BF16 pass")
    axes[1].set_ylabel("Draft tokens BF16 accepts (%)")
    axes[2].set_ylabel(r"Speedup over BF16 ($\times$)")
    ks = sorted({r["buffer"] for rows in lines.values() for r in rows if r["kind"] == "hier"})
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlabel(r"Buffer size $K$")
    handles, labels = _legend_order(*axes[0].get_legend_handles_labels())
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout(w_pad=2.0)
    return _save(plt, fig, out / "fig_buffer_sweep")


def draw(data: Path = HERE / "data", out: Path = HERE) -> list[Path]:
    """Draw every figure whose table is present in `data`, into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    if (data / "table_delta_sweep.csv").exists():
        rows = read_table(data / "table_delta_sweep.csv")
        written += plot_delta(rows, out)
        written += plot_length(rows, out)
    if (data / "table_buffer_sweep.csv").exists():
        lines: dict[str, list[dict]] = {}
        for r in read_table(data / "table_buffer_sweep.csv"):
            lines.setdefault(r["line"], []).append(r)
        written += plot_buffer(lines, out)
    return written


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args(argv)
    for path in draw(args.data, args.out):
        print(path)


if __name__ == "__main__":
    main()
