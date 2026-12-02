# Poster figures

This folder collects every figure that could go on the final research poster, along with the
code that draws it. After all experiments are done, one agent will read this folder, choose the
figures, restyle them to match each other at poster size, and lay out the poster. That only
works if the agent can rerun every script here without access to your machine or your runs,
so everyone has to follow the same layout and rules below.

[`exp34_sweeps/`](exp34_sweeps/) is a complete example. Copy its shape.

## Layout

Make one folder per experiment. Name it in lowercase letters, digits and underscores (for
example `a6000_replica` or `middle_precision`), so other scripts can import it as
`poster.<folder>.plot`.

```
poster/
  exp34_sweeps/
    README.md              owner, status, claim, setup, source, one line per figure
    plot.py                draws every figure in this folder from data/ only
    data/                  the small tables plot.py reads (CSV or JSON)
      table_delta_sweep.csv
    fig_delta_sweep.pdf    the current rendered figures, always as both PDF and PNG
    fig_delta_sweep.png
```

## Rules

1. **`plot.py` reads only from its own `data/` folder.** It must not read `.results/`, call
   Modal or Engaging, use the network, or import anything from this repository. It may
   import only the Python standard library, matplotlib and numpy.
2. **Compute the numbers before `data/`, not in `plot.py`.** Speedups, bootstrap intervals,
   acceptance rates and accuracies belong in the table. `plot.py` only draws them, so the
   agent can change how a figure looks without any risk of changing a result.
3. **Make the tables self-describing.** Every column `plot.py` needs (method, setting, which
   curve a row belongs to, the `_lo` and `_hi` interval ends) must be in the table, not
   hard-coded from run names.
4. **Put sizes, fonts and colours in constants at the top of `plot.py`.** Follow
   [FIGURES.md](../FIGURES.md) for now. The agent will resize everything for the poster.
5. **Give each method the colour and marker from the table in FIGURES.md**, so it looks the
   same in every panel. For example, ours is always vermillion `#D55E00` with circles. If
   your method is missing from that table, add a row there instead of picking your own.
6. **Keep `data/` small.** A few MB at most. Commit summary tables, not records or traces.
7. **Commit the figures too**, regenerated from the committed `data/`, so the agent can see
   what each one looks like before rerunning anything.
8. **Only edit your own folder.** Add a row to the index below when you add one.

## If your plotting script reads raw runs

Split it in two, as `tools/plot_exp34_sweeps.py` and `poster/exp34_sweeps/plot.py` do:

- The script in `tools/` keeps everything that reads `.results/` and computes numbers. It
  writes the finished tables into `poster/<folder>/data/` and then calls
  `poster.<folder>.plot.draw()`.
- `poster/<folder>/plot.py` holds the style constants and the drawing functions, plus a
  `draw(data, out)` function and a `main()` that defaults to its own `data/` and folder.

Check that the regenerated tables match your old ones before you delete anything.

## Folder README

Keep it short. The agent reads it to decide whether a figure goes on the poster and where.

```
# <Experiment name>

Owner: <name>
Status: draft | final
Claim: <the result the figures support, with the headline numbers>
Setup: <model, GPU, benchmark and prompt count, batch size>
Source: <run names, and the tools/ script that wrote data/>

| Figure | Shows |
|---|---|
| fig_<name> | <one line> |

## Data

- `data/<table>.csv`: <what one row is, and what the columns that need explaining mean>
```

Set `Status: final` only when the numbers will not change.

## Before you commit

Run your `plot.py` from a copy of your folder outside the repository. This proves it
needs nothing but `data/`:

```
f=<folder>; tmp=$(mktemp -d) && cp -R "poster/$f" "$tmp/" && rm -f "$tmp/$f"/fig_* \
  && uv run --no-project --with matplotlib python -I "$tmp/$f/plot.py" && ls "$tmp/$f"
```

Then check:

- [ ] Every `fig_*` in the folder came back as both `.pdf` and `.png`.
- [ ] The folder README has Owner, Status, Claim, Setup and Source, and a row per figure.
- [ ] Your folder is in the index below.

## Index

| Folder | Owner | Figures | Status |
|---|---|---|---|
| [exp34_sweeps](exp34_sweeps/) | Videet | δ sweep, output length, buffer K sweep (Qwen3-8B, L40S) | draft |
| [a6000_replica](a6000_replica/) | Ani | A6000 speedup by benchmark, hardware transfer and batch scaling (Qwen3-8B) | draft |
| [middle_precision](middle_precision/) | Ani | Four middle formats on GSM8K, throughput, speedup, round latency and BF16 agreement (Qwen3-8B, L40S) | final for GSM8K ablation |
| [middle_precision_standard](middle_precision_standard/) | Ani | Four middle formats across Standard against matched DFlash (Qwen3-8B, L40S) | final |
