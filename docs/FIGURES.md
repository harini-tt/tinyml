# Figures

How we draw figures for the paper. The aim is plain, exact figures that read well when
printed at column width in an MLSys paper. If a figure only makes sense after reading the
caption twice, change the figure.

## Size and type

- Draw at the printed size. MLSys uses two columns: one column is 3.25 in wide, the full
  page 6.75 in. Use `figsize=(COLUMN, 2.2)` or `figsize=(PAGE, 2.2)` and include the PDF
  with `width=\columnwidth` or `width=\textwidth`, so nothing is rescaled.
- Text is 8 pt (axis labels) and 7 pt (ticks, legend), in a Times-like serif to match the
  paper. STIX ships with matplotlib, so the figure looks the same on every machine.
- Write symbols in math type: `$\delta$`, `$K$`, `$\tau$`, `$\times$`. Don't type unicode
  Greek or symbols into labels.
- Save a PDF for the paper, with fonts embedded as TrueType (`pdf.fonttype = 42`; some
  submission checkers reject Type 3 fonts), and a 300 dpi PNG for slides and notes.

## Colour and markers

Each method has one colour and one marker, the same in every figure:

| Method | Colour | Marker |
| --- | --- | --- |
| Ours (hierarchy) | `#D55E00` vermillion | circle |
| Tuned DFlash (W8/INT8) | `#0072B2` blue | square |
| Stock DFlash (BF16) | `#56B4E9` sky blue | open square |
| QuantSpec | `#009E73` green | triangle up |
| Unchecked 4-bit + DFlash | `#CC79A7` purple | triangle down |
| BF16 | black | none: a reference line |

These are Okabe-Ito colours, picked to stay distinct under colour blindness. Purple and
green are close for deuteranopes, which is why every method also has its own marker. Don't
let colour be the only cue.

- Different settings of one method (exact or lossy, with or without the risk cap) keep the
  method's colour and change the line style: solid for exact, dashed for $\delta > 0$,
  dotted with the risk cap.
- When a parameter has many values drawn as separate lines, use one hue from light to
  dark, never a rainbow.
- Colour follows the method, not its position. Removing a series never recolours the rest.
- Text stays black. Don't colour a label or number to match its line.

## Axes

- Label each axis with the quantity and its unit, in sentence case: "Speedup over BF16
  ($\times$)", "Throughput (tokens/s)", "Buffer size $K$".
- Speedup axes include 1, with a thin grey line there. Bar charts start at 0.
- Put ticks at the values that were measured (for example $K$ = 16, 32, 48, 64, 96, 128),
  on a log2 axis when the values double.
- Use a log scale only when values span more than about 10x, and say "(log scale)" in the
  label.
- Use one y-axis per panel. Two quantities with different units go in two panels, never a
  twin axis.
- Panels that are compared share their y range (`sharey=True`).
- No grid. Top and right spines off, ticks outward.

## Marks

- Lines 1.2 pt, markers 3.5 pt, error bars 0.8 pt with small caps.
- Every speedup shows its 95% confidence interval as error bars, from the paired,
  stratified bootstrap in `tools/engaging_stats.py` (`comparison`: 2,000 resamples, both
  arms on the same GPU). If a point has no interval, the caption says why.
- Print at most the one or two numbers the text refers to, such as the headline speedup.
  Don't label every point.
- No titles, suptitles, text boxes, shadows, gradients, 3D or emoji.

## Panels and legends

- Name panels (a), (b), ... in the caption. If the figure needs them on it, put a small
  regular-weight "(a)" at the top left of each panel. Panel titles are not bold.
- At most four panels across the full page, two across one column.
- One legend per figure, without a frame, in an empty corner or above the panels
  (`fig.legend(ncol=..., loc="upper center", frameon=False)`), in the same order as the
  lines.

## Captions

The figure has no title, so the caption says what it shows:

1. What is plotted, in one sentence.
2. The setup: model, GPU, prompt set and size, batch size, and what was held fixed.
3. What the error bars are.
4. The takeaway, if the text needs one.

For example: *Figure 4. Speedup over BF16 of the hierarchy and of DFlash as the acceptance
slack $\delta$ grows (Qwen3-8B, L40S, standard_v1 with 464 prompts, batch size 1, buffer
$K$ = 64, no risk cap). At each $\delta$ both methods run in the same job on the same GPU;
error bars are 95% paired bootstrap intervals.*

## Fair comparisons

- Compare lossy with lossy at the same $\delta$, and only arms measured in the same job on
  the same GPU.
- Never drop prompts, runs or points without saying so in the caption.
- Figures from unfinished runs are for us, not the paper: put `interim` in the file name
  and on the figure.

## Files

- One script per family of figures in `tools/`, named for what it plots (for example
  `tools/plot_exp2_mlsys.py`). It reads runs from `.results/RUN/` and prints which runs it
  used.
- Figures go to `.results/<suite>/fig_<name>.pdf` and `.png`. The numbers behind each
  figure go next to it as `table_<name>.csv`, with a tracked copy in `experiments/tables/`.
- Matplotlib is a locked development dependency. Run the paper plotting script
  from the repository root with `uv run --locked python -m tools.plot_exp2_mlsys`.

## Style block

Put this at the top of a plotting script.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLUMN, PAGE = 3.25, 6.75  # inches: one column, full page (MLSys two-column template)

STYLE = {  # method -> colour and marker (Okabe-Ito)
    "ours": {"color": "#D55E00", "marker": "o"},
    "dflash": {"color": "#0072B2", "marker": "s"},
    "dflash_stock": {"color": "#56B4E9", "marker": "s", "markerfacecolor": "white"},
    "quantspec": {"color": "#009E73", "marker": "^"},
    "unchecked": {"color": "#CC79A7", "marker": "v"},
}
EXACT, LOSSY, RISK_CAP = "-", "--", ":"  # line styles for settings of one method
REFERENCE = {"color": "0.6", "linewidth": 0.6, "zorder": 0}  # the line at 1x

plt.rcParams.update({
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
})


def save(fig, path):
    """Write path.pdf for the paper and path.png for slides."""
    fig.savefig(f"{path}.pdf")
    fig.savefig(f"{path}.png", dpi=300)
    plt.close(fig)
```

A one-column speedup plot then looks like this:

```python
fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
ax.errorbar(deltas, ours, yerr=ours_err, elinewidth=0.8, label="Ours", **STYLE["ours"])
ax.errorbar(deltas, dflash, yerr=dflash_err, elinewidth=0.8, label="DFlash", **STYLE["dflash"])
ax.axhline(1, **REFERENCE)
ax.set_xlabel(r"Acceptance slack $\delta$")
ax.set_ylabel(r"Speedup over BF16 ($\times$)")
ax.legend(loc="upper left")
save(fig, ".results/exp34_sweeps/fig_delta_speedup")
```

`yerr` takes a 2 x N array of distances below and above each point:
`[est - low, high - est]`.

## Before a figure goes into the paper

- At the printed size, can every label be read?
- In greyscale, can the series still be told apart?
- Does every speedup have an interval and a same-GPU baseline?
- Does the caption give the setup?
- Is the CSV behind it saved?
