"""Run a finite list of arms in fresh processes, validating each before proceeding.

No cloud API, GPU provisioning, background jobs or scheduler. Re-running the same
command skips previously validated outputs only when the complete arguments match.
"""

from pathlib import Path
import argparse, json, random, re, subprocess, sys, time
from .run_arm import arguments, selection, configure, dump, ARMS
from .panels import read
from .validate import validate

STOCK = {"replica_dflash", "direct_d0"}
MATCH = ["bf16", "direct_d1", "hier_d1", "replica_dflash"]
SEEDS = (17, 43, 109)
STAGES = (
    "smoke-sampling",
    "smoke-long",
    "smoke-reason",
    "pilot-reason",
    "reason",
    "smoke-width",
    "pilot-width",
    "width",
    "smoke-audit",
    "pilot-standard",
    "pilot-long",
    "sample",
    "long",
    "kl",
    "screen",
    "greedy-replay",
)


def plan(args):
    root = Path(args.root)
    smoke = args.stage.startswith("smoke-")
    panel = (
        "smoke"
        if smoke
        else ("math500" if args.stage in ("long", "pilot-long", "reason", "pilot-reason") else "standard")
    )

    def add(name, arm, temp, *opts):
        command = [
            "--out",
            str(root / name),
            "--panel",
            panel,
            "--arm",
            arm,
            "--temp",
            str(temp),
            "--seed",
            str(args.seed),
            "--inputs",
            str(args.inputs),
            *map(str, opts),
        ]
        if args.parts:
            command += ["--parts", args.parts]
        if args.limit:
            command += ["--limit", str(args.limit)]
        if args.stage == "pilot-standard" and not args.limit:
            command += ["--limit", "8"]
        if args.stage == "pilot-long" and not args.limit:
            command += ["--limit", "2"]
        if args.stage in ("smoke-long", "smoke-reason"):
            command.append("--long")
        if args.stage == "pilot-reason":
            # One moderate and one easy problem, independent of pilot scores.
            assert not args.limit and not args.parts
            command += ["--limit", "6", "--parts", "2/3"]
        if args.stage == "reason":
            assert not args.limit and args.seed == 17
            command += ["--limit", "128"]
        return name, command

    def sampled(arm):
        opts = ["--stock"] if arm in STOCK and not args.custom else []
        return add(arm, arm, 1, *opts)

    def kl(path):
        return [
            add("shared", "hier_d1", 0, "--teacher", path, "--kl"),
            add("native", "hier_d1", 0, "--teacher", path, "--kl", "--native"),
            add("direct", "direct_d1", 0, "--teacher", path, "--kl"),
        ]

    if args.stage in ("smoke-width", "pilot-width", "width"):
        assert not (args.custom or args.parts or args.limit or args.teacher)
        if args.stage == "width":
            assert args.seed in (43, 109)
        else:
            assert args.seed == 17
        opts = ["--limit", "8"] if args.stage == "pilot-width" else []
        return [add("hier_d0", "hier_d0", 1, "--short-buffer", *opts)]
    if args.stage == "smoke-sampling":
        # Exercise difficult code paths early in the gate.
        return [
            sampled(arm)
            for arm in (
                "bf16",
                "hier_d1",
                "direct_d1",
                "hier_d0",
                "direct_d0",
                "replica_dflash",
                "hier_d05",
                "direct_d05",
            )
        ]
    if args.stage == "smoke-audit":
        if args.teacher is None:
            raise ValueError("supply BF16 smoke file for causal replay")
        return [add("screen", "hier_d1", 0, "--screen"), *kl(args.teacher)]
    if args.stage == "pilot-standard":
        return [sampled(a) for a in MATCH]
    if args.stage == "sample":
        assert args.seed in SEEDS
        arms = list(ARMS)
        random.Random(args.seed).shuffle(arms)
        return [sampled(arm) for arm in arms]
    if args.stage in ("smoke-long", "pilot-long", "long"):
        arms = MATCH.copy()
        if args.stage == "long":
            random.Random(211 + int((args.parts or "0/1").split("/")[0])).shuffle(arms)
        return [add(arm, arm, 0) for arm in arms]
    if args.stage in ("smoke-reason", "pilot-reason", "reason"):
        assert not args.custom
        arms = MATCH.copy()
        if args.stage == "reason":
            random.Random(211 + int((args.parts or "0/1").split("/")[0])).shuffle(arms)
        return [add(a, a, 0.6, *(["--stock"] if a in STOCK else [])) for a in arms]
    if args.stage == "kl":
        assert args.teacher
        return kl(args.teacher)
    if args.stage == "screen":
        return [add(arm, arm, 0, "--screen") for arm in ("hier_d1", "hier_d0")]
    if args.stage == "greedy-replay":
        return [
            add(arm, "hier_d1", 0, "--teacher", args.inputs / f"greedy-{arm}.jsonl")
            for arm in MATCH
        ]
    raise ValueError(args.stage)


def main(args, planner=plan):
    assert __debug__
    root = args.root
    all_plans = planner(args)
    if args.only:
        selected = args.only.split(",")
        assert set(selected) <= {name for name, _ in all_plans}
        all_plans = [next(p for p in all_plans if p[0] == x) for x in selected]
    assert all_plans
    if not args.dry:
        preflight = json.loads(Path("runs/preflight.json").read_text())
        code = Path("build.sha256").read_text().strip()
        assert preflight["code"] == code
        if args.stage in ("sample", "long", "reason", "width", "screen", "kl", "greedy-replay"):
            assert args.gate, "verify the smoke and pilot summaries first"
            required = {
                "sample": {"smoke-sampling", "pilot-standard"},
                "long": {"smoke-long", "pilot-long"},
                "reason": {"smoke-reason", "pilot-reason"},
                "width": {"smoke-width", "pilot-width"},
                "screen": {"smoke-audit"},
                "kl": {"smoke-audit"},
                "greedy-replay": {"smoke-audit"},
            }
            seen = set()
            for path in args.gate:
                gate = json.loads((path / "validated.json").read_text())
                assert gate["complete"] and gate["gpu"] == preflight["gpu"]
                assert gate["code"] == code, "smoke and production code differ"
                if args.stage == "sample":
                    assert gate["args"]["custom"] == args.custom
                seen.add(gate["stage"])
            assert required[args.stage] <= seen, (seen, args.stage)
        (root / "logs").mkdir(parents=True, exist_ok=True)
    summary = []
    start = time.time()
    for name, cmd in all_plans:
        parsed = arguments(cmd)
        assert name and re.fullmatch("[a-zA-Z0-9_]+", name)
        items, eos, lock = selection(parsed)
        argv, env, role, cfg = configure(parsed, check=not args.dry)
        print(
            "PLAN",
            args.stage,
            name,
            parsed.temp,
            parsed.seed,
            "n",
            len(items),
            "first",
            items[0]["prompt_id"],
            "last",
            items[-1]["prompt_id"],
            "role",
            role,
            "native_sampling",
            parsed.stock,
            flush=True,
        )
        if args.dry:
            continue
        output = root / name
        log = root / "logs" / (name + ".txt")
        if not (output / "complete.json").exists():
            if output.exists():
                raise ValueError(
                    f"Interrupted: move {output} and {log} aside before resuming"
                )
            with log.open("x") as f:
                child = subprocess.run(
                    [sys.executable, "-u", "-m", "experiments.acl2027.run_arm", *cmd],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            if child.returncode:
                print("FAILED", name, child.returncode, flush=True)
                raise SystemExit(1)
        config = json.loads((output / "configuration.json").read_text())
        assert config["args"] == json.loads(json.dumps(vars(parsed), default=str))
        assert (
            config["inputs"] == lock and config["env"] == env and config["argv"] == argv
        )
        assert config["gpu"] == preflight["gpu"] and config["git"] == code
        data = read(output / "records.jsonl")
        assert [r["prompt_id"] for r in data] == [r["prompt_id"] for r in items]
        assert all(
            len(x["input_ids"]) == r["prompt_tokens"] and x["cap"] == r["cap"]
            for x, r in zip(items, data, strict=True)
        )
        result = validate(output, log)
        summary.append(dict(name=name, **result))
        print(
            "VALIDATED",
            name,
            "elapsed",
            round(time.time() - start, 2),
            result,
            flush=True,
        )
    if not args.dry:
        dump(
            root / "validated.json",
            dict(
                stage=args.stage,
                results=summary,
                code=code,
                gpu=preflight["gpu"],
                complete=len(all_plans) == len(planner(args)),
                args=vars(args),
            ),
        )
        print("STAGE COMPLETE", args.stage, time.time() - start, flush=True)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, default=Path("acl-inputs"))
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--parts")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--teacher", type=Path)
    ap.add_argument("--only")
    ap.add_argument(
        "--custom",
        action="store_true",
        help="use same independent categorical implementation for exact DFlash and replica",
    )
    ap.add_argument("--gate", type=Path, nargs="+")
    ap.add_argument("--dry", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    main(parse())
