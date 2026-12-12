"""Plan an SGLang replica export. Only --execute loads weights and writes a checkpoint."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sglang_engine.prepare import add_replica_arguments, export_checkpoint, plan_from_args
from steve.config import load_study


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--study", default="experiments/studies/study.exp2.l40s.toml")
    parser.add_argument("--root", default="checkpoints/sglang")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Run in the separate GPU quantization environment")
    mode.add_argument("--dry-run", action="store_true", help="Print the plan only (default)")
    add_replica_arguments(parser)
    args = parser.parse_args(argv)
    study = load_study(args.study)
    if args.model not in study["models"]:
        parser.error(f"Unknown model; choose from {', '.join(study['models'])}")
    try:
        plan = plan_from_args(args, study)
    except ValueError as exc:
        parser.error(str(exc))
    if args.execute and plan.calibration and not Path(plan.calibration).is_file():
        parser.error("Calibration JSONL not found")
    return export_checkpoint(plan, dry_run=not args.execute)


if __name__ == "__main__":
    main()
