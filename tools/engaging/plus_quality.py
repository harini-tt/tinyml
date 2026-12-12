"""Grade unchanged timed programs with pinned HumanEval+ and MBPP+ additional tests."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from steve.utils import read_jsonl, write_json
from tools.engaging_bench import MAN, METHODS, check_records, digest, panel
from tools.engaging_grade import container_command, evaluate
from tools.engaging_data import SOURCES
from tools.engaging_stats import comparison

ASSETS = {
    "evaluation": (
        "HumanEvalPlus-OriginFmt.jsonl.gz",
        "daa7661c8189924068069b0872a440b491edb60f8bdf431d5957adc88d18bae5",
        "https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10",
    ),
    "confirmation": (
        "MbppPlus-OriginFmt.jsonl.gz",
        "7a5aec547b134fa297ee6c45f829298aa3f58de02547b8d8a5c3d85d9cb10efc",
        "https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0",
    ),
}
WHEEL = "numpy-2.2.6-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
WHEEL_HASH = "fd83c01228a688733f1ded5201c678f0c53ecc1006ffbc404db9f7a899ac6249"
NUMPY_SETUP = (
    "import os,sys\n"
    "os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')\n"
    "sys.path.insert(0,'/opt/eval-numpy')\n"
)


HUMANEVAL_NATIVE_SHA = (
    "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"
)
SPECIAL_ORACLE_VERSION = "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"


def native_test_parts(assets):
    # The OriginFmt find_zero test tries to unpack a scalar root. Use the official
    # evaluator's abs(poly(coefficients, root)) <= atol on all released inputs.
    # Shard the million-number strings to give each group the same isolated CPU limit.
    path = assets / "HumanEvalPlus.jsonl.gz"
    if digest(path) != HUMANEVAL_NATIVE_SHA:
        raise ValueError("Wrong native-format HumanEval+ data")
    with gzip.open(path, "rt") as stream:
        selected = {
            r["task_id"]: r
            for r in map(json.loads, stream)
            if r["task_id"] in ("HumanEval/15", "HumanEval/32")
        }
    output = {}
    for pid, row in selected.items():
        inputs = row["base_input"] + row["plus_input"]
        assertion = (
            "        assert candidate(n) == ' '.join(map(str, range(n + 1)))"
            if pid == "HumanEval/15"
            else f"        x = candidate(n)\n        assert abs(sum(c*math.pow(x,i) for i,c in enumerate(n))) <= {row['atol']!r}"
        )
        step = 8 if pid == "HumanEval/15" else 64
        output[pid] = [
            "import math\ndef check(candidate):\n    for n, in "
            + repr(inputs[i : i + step])
            + ":\n"
            + assertion
            + "\n"
            for i in range(0, len(inputs), step)
        ]
    return output


def shard_power_sum(test):
    """Preserve each released input and expected result under the per-process CPU limit."""
    tree = ast.parse(test)
    loop = tree.body[-1]
    arrays = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in ("inputs", "results")
    }
    if (
        not isinstance(loop, ast.For)
        or set(arrays) != {"inputs", "results"}
        or len(arrays["inputs"]) != len(arrays["results"])
        or not arrays["inputs"]
        or "zip(inputs, results)" not in ast.unparse(loop.iter)
    ):
        raise ValueError("Unexpected pinned MBPP/271 test loop")
    lines = test.splitlines(keepends=True)
    pos = loop.lineno - 1
    return [
        "".join(lines[:pos])
        + f"inputs=inputs[{i}:{i + 4}]\nresults=results[{i}:{i + 4}]\n"
        + "".join(lines[pos:])
        for i in range(0, len(arrays["inputs"]), 4)
    ]


def sources(phase, assets, manifest=None):
    name, sha, _ = ASSETS[phase]
    if digest(assets / name) != sha:
        raise ValueError("Test suite differs from pinned public release")
    with gzip.open(assets / name, "rt") as stream:
        plus = {
            r["task_id"] if phase == "evaluation" else f"mbpp/{r['task_id']}": r
            for r in map(json.loads, stream)
        }
    tasks = {
        p["prompt_id"]: p for p in panel(manifest or phase) if p["dataset"] != "gsm8k"
    }
    raw = (
        MAN.parent
        / "raw"
        / ("humaneval.jsonl" if phase == "evaluation" else "mbpp.jsonl")
    )
    if digest(raw) != SOURCES["humaneval" if phase == "evaluation" else "mbpp"][1]:
        raise ValueError("Original canonical source differs from the pinned dataset")
    originals = {
        r["task_id"] if phase == "evaluation" else f"mbpp/{r['task_id']}": r
        for r in read_jsonl(raw)
    }
    special = native_test_parts(assets) if phase == "evaluation" else {}
    included, excluded = {}, {}
    for pid, p in tasks.items():
        if pid not in plus:
            excluded[pid] = "not_in_release"
            continue
        record = plus[pid]
        entry = p["entry_point"]
        if phase == "evaluation":
            compatible = record["entry_point"] == entry
            ref = record["prompt"] + record["canonical_solution"]
            orig = originals[pid]["prompt"] + originals[pid]["canonical_solution"]
        else:
            used = {
                n.func.id
                for n in ast.walk(ast.parse(record["test"]))
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            }
            compatible = entry in used
            ref = record["code"]
            orig = originals[pid]["code"]
        if compatible:
            if pid == "mbpp/271":
                special[pid] = shard_power_sum(record["test"])
            included[pid] = (special.get(pid, [record["test"]]), entry, ref, orig)
        else:
            excluded[pid] = "entry_point_changed"
    return included, excluded


def test_program(solution, test, entry, phase):
    # The tests may import numpy or math. Keep these names out of the sampled solution's globals.
    code = (
        NUMPY_SETUP
        + "solution_scope={'__name__':'__main__'}\n"
        + f"exec(compile({solution!r},'<solution>','exec'), solution_scope)\n"
        + f"candidate=solution_scope[{entry!r}]\n"
        + f"tests={{'__name__':'__main__',{entry!r}:candidate}}\n"
        + f"exec(compile({test!r},'<tests>','exec'), tests)\n"
    )
    return code + ("tests['check'](candidate)\n" if phase == "evaluation" else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        metavar=("NAME", "PHASE", "DIR"),
        required=True,
    )
    parser.add_argument(
        "--variable-methods",
        action="store_true",
        help="Read comparisons and timed method names from the study's paired.json",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    wheel = args.assets / WHEEL
    if digest(wheel) != WHEEL_HASH:
        raise ValueError("Wrong NumPy wheel")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("APPTAINER", "SINGULARITY"))
    }
    docs = {
        phase: sources(
            "confirmation" if phase == "extension" else phase, args.assets, phase
        )
        for _, phase, _ in args.run
    }
    if len(set(k for k, _, _ in args.run)) != len(args.run):
        raise ValueError("Duplicate panel label")
    with TemporaryDirectory(dir=args.out) as tmp:
        dest = Path(tmp) / "numpy"
        dest.mkdir()
        with ZipFile(wheel) as archive:
            archive.extractall(dest)
        cmd = container_command(args.image.resolve())
        cmd[
            cmd.index(str(args.image.resolve())) : cmd.index(str(args.image.resolve()))
        ] = [
            "-B",
            f"{dest}:/opt/eval-numpy:ro",
        ]

        def evaluate_program(program):
            return evaluate(cmd, program, tmp, env)

        pos = (
            NUMPY_SETUP
            + "import socket,numpy as np\nassert np.__version__=='2.2.6'\nassert not os.path.exists("
            + repr(str(args.out))
            + ")\nassert {n for _,n in socket.if_nameindex()}<={'lo'}\n"
        )
        if not evaluate_program(pos) or evaluate_program(NUMPY_SETUP + "assert False"):
            raise ValueError("Isolated expanded grader controls failed")

        def passes(parts):
            return all(evaluate_program(part) for part in parts)

        nworkers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
        with ThreadPoolExecutor(max_workers=nworkers) as pool:
            references = {}
            for phase, (cases, excluded) in docs.items():

                def check(item):
                    pid, (test, entry, ref, orig) = item
                    return pid, dict(
                        expanded=passes(
                            test_program(ref, part, entry, phase) for part in test
                        ),
                        original=passes(
                            test_program(orig, part, entry, phase) for part in test
                        ),
                    )

                references[phase] = dict(pool.map(check, cases.items()))
            write_json(args.out / "reference-controls.json", references)
            for phase, m in references.items():
                if not m or sum(v["expanded"] for v in m.values()) < 0.95 * len(m):
                    raise ValueError(
                        f"Expanded canonical pass rate low for {phase}; inspect references"
                    )
            results = {}
            memo = {}
            for name, phase, folder in args.run:
                path = Path(folder)
                tasks = {p["prompt_id"]: p for p in panel(phase)}
                cases, excluded = docs[phase]
                eligible = {pid for pid in cases if references[phase][pid]["expanded"]}
                complete = list(tasks)
                if not (path / "graded/paired.json").is_file():
                    raise ValueError(f"Missing original grades for {name}")
                scores = {}
                proof = {}
                contrasts_to_score = [
                    ("hier-exact", "bf16"),
                    ("hier-relaxed", "bf16"),
                    ("hier-exact", "dflash"),
                    ("hier-relaxed", "dflash-relaxed"),
                ]
                method_names = list(METHODS)
                if args.variable_methods:
                    timed = json.loads((path / "paired.json").read_text())
                    contrasts_to_score = [name.split("_vs_") for name in timed]
                    method_names = sorted(
                        {m for pair in contrasts_to_score for m in pair}
                    )
                for method in method_names:
                    raw = (
                        path / phase / method / "method"
                        if args.variable_methods
                        else path / method
                    ) / "records.jsonl"
                    graded = path / "graded" / (method + ".jsonl")
                    before = read_jsonl(raw)
                    original_grades = read_jsonl(graded)
                    for rows in (before, original_grades):
                        check_records(rows, complete)
                    pairs = {}
                    todo = {}
                    for r, g in zip(before, original_grades, strict=True):
                        pid = r["prompt_id"]
                        if (
                            any(
                                r[k] != g[k]
                                for k in (
                                    "prompt_id",
                                    "token_ids",
                                    "completion",
                                    "latency_s",
                                )
                            )
                            or type(g["correct"]) is not bool
                        ):
                            raise ValueError("Wrong original graded result")
                        if pid not in eligible:
                            continue
                        solution = tasks[pid]["prompt"] + r["completion"]
                        h = hashlib.sha256(solution.encode()).hexdigest()
                        key = (phase, pid, h)
                        pairs[pid] = (g, key)
                        if key not in memo:
                            todo[key] = [
                                test_program(solution, part, cases[pid][1], phase)
                                for part in cases[pid][0]
                            ]
                    values = list(pool.map(passes, todo.values()))
                    memo.update(zip(todo, values, strict=True))
                    scores[method] = [
                        dict(
                            prompt_id=pid,
                            dataset=g["dataset"],
                            status="ok",
                            token_ids=g["token_ids"],
                            completion_tokens=g["completion_tokens"],
                            cap_hit=g["cap_hit"],
                            latency_s=g["latency_s"],
                            plus=memo[k],
                            original=g["correct"],
                            correct=(memo[k] and g["correct"]),
                            code_sha256=k[2],
                        )
                        for pid, (g, k) in pairs.items()
                    ]
                    proof[method] = dict(timed=digest(raw), graded=digest(graded))
                summaries = {
                    k: dict(
                        covered=len(rows),
                        original=sum(r["original"] for r in rows),
                        expanded=sum(r["plus"] for r in rows),
                        joint=sum(r["correct"] for r in rows),
                    )
                    for k, rows in scores.items()
                }
                contrasts = {
                    f"{m}_vs_{ref}": comparison(scores[ref], scores[m])["all"]
                    for m, ref in contrasts_to_score
                }
                item_rows = {
                    k: [
                        {
                            f: r[f]
                            for f in (
                                "prompt_id",
                                "code_sha256",
                                "original",
                                "plus",
                                "correct",
                            )
                        }
                        for r in rows
                    ]
                    for k, rows in scores.items()
                }
                results[name] = dict(
                    phase=phase,
                    input_sha256=proof,
                    per_method=summaries,
                    paired_joint=contrasts,
                    cases=item_rows,
                    excluded=excluded,
                    expanded_canonical_failed=sorted(cases.keys() - eligible),
                )
                print(name, summaries, flush=True)
    write_json(
        args.out / "plus-quality.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            sources=ASSETS,
            native_humaneval_sha256=HUMANEVAL_NATIVE_SHA,
            special_oracle_revision=SPECIAL_ORACLE_VERSION,
            script_sha256=digest(Path(__file__)),
            image_sha256=digest(args.image),
            wheel_sha256=WHEEL_HASH,
            reference_sha256=digest(args.out / "reference-controls.json"),
            unique_programs=len(memo),
            results=results,
        ),
    )


if __name__ == "__main__":
    main()
