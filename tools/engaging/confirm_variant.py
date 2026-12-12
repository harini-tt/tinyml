"""Confirm a development-selected replica against its parent and DFlash on a frozen evaluation panel."""

import argparse
import json
from pathlib import Path

from steve.utils import read_jsonl, write_json
from tools.engaging.development import invoke
from tools.engaging_bench import METHODS, check_records, digest, identity, panel
from tools.engaging_stats import comparison, summarize

# Counterbalance the affected methods. The three BF16-target controls are shared.
ORDER = (
    ("variant", "dflash"),
    ("base", "hier-exact"),
    ("variant", "hier-exact"),
    ("variant", "replica-dflash"),
    ("base", "replica-dflash"),
    ("variant", "bf16"),
    ("base", "hier-relaxed"),
    ("variant", "hier-relaxed"),
    ("variant", "dflash-relaxed"),
)
COMMON = ("bf16", "dflash", "dflash-relaxed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--variant", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panel", choices=("evaluation", "confirmation"), default="confirmation")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True)
    paths = {"base": args.base.resolve(), "variant": args.variant.resolve()}
    proofs = {}
    folders = {}
    for label, path in paths.items():
        run = out / label
        run.mkdir()
        invoke(
            ["tools.engaging_bench", "smoke", "--replica", str(path), "--out", str(run)],
            run / "smoke.log",
        )
        proofs[label] = json.loads((run / "gpu-smoke-passed.json").read_text())["identity"]
        if proofs[label] != identity(path):
            raise ValueError("Matched smoke no longer describes the allocation and checkpoint")
        folders[label] = run / args.panel
        folders[label].mkdir()
        write_json(folders[label] / "identity.json", proofs[label])
    if (
        proofs["base"]["replica"] == proofs["variant"]["replica"]
        or proofs["base"]["uuid"] != proofs["variant"]["uuid"]
    ):
        raise ValueError("Expected different checkpoints measured on the same GPU")
    write_json(
        out / "design.json",
        dict(
            order=ORDER,
            common_controls=COMMON,
            panel=args.panel,
            script_sha256=digest(Path(__file__)),
        ),
    )
    ids = [r["prompt_id"] for r in panel(args.panel)]
    tables = {"base": {}, "variant": {}}
    for label, method in ORDER:
        dest = folders[label]
        log = dest / f"{method}.log"
        invoke(
            [
                "tools.engaging_bench",
                "one",
                "--method",
                method,
                "--stage",
                args.panel,
                "--replica",
                str(paths[label]),
                "--gpu",
                proofs[label]["gpu"],
                "--out",
                str(dest),
            ],
            log,
        )
        rows = read_jsonl(dest / method / "records.jsonl")
        check_records(rows, ids)
        activated = [
            s
            for s in log.read_text().splitlines()
            if " constructed over " in s and "tinyml_sglang:" in s
        ]
        mode = METHODS[method][1]
        if (mode == "off" and activated) or (
            mode != "off" and not any(f"(mode={mode})" in s for s in activated)
        ):
            raise ValueError(f"Unexpected plugin activation for {method}")
        tables[label][method] = rows
    for method in COMMON:
        (folders["base"] / method).symlink_to(
            Path("../../variant") / args.panel / method, target_is_directory=True
        )
        tables["base"][method] = tables["variant"][method]
    for label in paths:
        write_json(folders[label] / "paired.json", summarize(tables[label]))
    matched = {
        m: comparison(tables["base"][m], tables["variant"][m]) for m in METHODS if m not in COMMON
    }
    write_json(out / "device-matched.json", matched)


if __name__ == "__main__":
    main()
