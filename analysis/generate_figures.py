"""Render paper charts from aggregate CSVs without writing to the poster tree."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments._tables import DATA

POSTER = DATA.parent


def generate(output: Path, data: Path = DATA):
    # Both plotters share an isolated font cache and a fixed PDF timestamp.
    with TemporaryDirectory() as cache:
        env = {**os.environ, "MPLCONFIGDIR": cache, "XDG_CACHE_HOME": cache,
               "SOURCE_DATE_EPOCH": "0"}
        subprocess.run(
            [sys.executable, POSTER / "scripts/plot_figures.py", "--data", data, "--output", output],
            env=env, check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "analysis._plot_extra", data.resolve(), output.resolve()],
            cwd=Path(__file__).resolve().parents[1], env=env, check=True,
        )


def architecture(destination: Path):
    """Rasterize the standalone vector diagram (requires Poppler, not TeX)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["pdftoppm", "-singlefile", "-scale-to", "1800", "-png",
         POSTER / "figures/decoder-token-diagram.pdf"],
        stdout=subprocess.PIPE, check=True,
    )
    with destination.open("xb") as stream:
        stream.write(result.stdout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Directory of aggregate CSVs")
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--output", type=Path, help="New directory for the rendered charts")
    targets.add_argument("--architecture", type=Path, help="New PNG path for the decoder diagram")
    args = parser.parse_args()
    if args.architecture:
        architecture(args.architecture)
    else:
        generate(args.output, args.data)
