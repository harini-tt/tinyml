# Poster figures

This folder collects every figure that could go on the final research poster, along with the
code that draws it. After all experiments are done, one agent will read this folder, choose the
figures, restyle them to match each other at poster size, and lay out the poster. That only
works if the agent can rerun every script here without access to your machine or your runs.

## Add your figures

Make one folder per experiment, named for what it measures:

```
poster/
  exp34_sweeps/          example: delta and buffer sweeps
    README.md            what the figure shows, who owns it, where the numbers came from
    plot.py              draws every figure in this folder from data/ only
    data/                the small tables plot.py reads (CSV or JSON)
    fig_delta_sweep.pdf  the current rendered figures, PDF and PNG
    fig_delta_sweep.png
```

Run your script from the repository root:

```
uv run --locked --with matplotlib python poster/<folder>/plot.py
```

## Rules

1. **`plot.py` reads only from its own `data/` folder.** It must not read `.results/`, call
   Modal or Engaging, or use the network. The poster agent will not have your raw runs. If
   your current script builds its numbers from raw runs, leave that part in `tools/`, have it
   write the finished table into `data/` here, and put only the drawing code in `plot.py`.
2. **Compute the numbers before `data/`, not in `plot.py`.** Speedups, bootstrap intervals and
   acceptance rates belong in the table. `plot.py` only draws them, so the agent can change
   how a figure looks without any risk of changing a result.
3. **Put size, fonts and colours in constants at the top of `plot.py`.** Follow
   [FIGURES.md](../FIGURES.md) for now. The agent will resize everything for the poster.
4. **Use the same colour for a method everywhere**, using the palette in FIGURES.md, so
   "Ours" and "DFlash" look the same in every panel.
5. **Keep `data/` small.** A few MB at most. Commit summary tables, not records or traces.
6. **Only edit your own folder.** Add a row to the index below when you add one.

## Folder README

Keep it short. The agent reads it to decide whether and where a figure goes.

```
# <Experiment name>

Owner: <name>
Status: draft | final
Claim: <one sentence the figure supports, with the headline number>
Setup: <model, GPU, benchmark, batch size>
Source: <run names, commit, and the tools/ script that wrote data/>

| Figure | Shows |
|---|---|
| fig_<name> | <one line> |
```

## Index

| Folder | Owner | Figures | Status |
|---|---|---|---|
