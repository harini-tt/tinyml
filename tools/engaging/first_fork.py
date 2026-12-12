"""Force one of two observed tokens at a shared history and finish both branches with plain BF16."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from benchmarks.datasets import format_prompt, grade
from steve.utils import read_jsonl, write_json
from tools.engaging_bench import check_records, configuration, digest, identity, panel

def load_studies():
    raw = os.environ.get("TINYML_FIRST_FORK_STUDIES")
    if raw:
        return {
            gpu: tuple((str(job), str(phase), int(rot)) for job, phase, rot in entries)
            for gpu, entries in json.loads(raw).items()
        }
    return {
        "l40s": (
            (os.environ.get("TINYML_L40S_EVAL_JOB", "l40s-eval"), "evaluation", 0),
            (os.environ.get("TINYML_L40S_CONFIRM_JOB", "l40s-confirm"), "confirmation", 3),
        ),
        "a6000": (
            (os.environ.get("TINYML_A6000_EVAL_JOB", "a6000-eval"), "evaluation", 0),
        ),
    }


STUDIES = load_studies()


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def choose(base, hier, method, label):
    chosen = []
    controls = defaultdict(list)
    for pid, original in base.items():
        other = hier[pid]
        pos = first_difference(original["token_ids"], other["token_ids"])
        if pos is None:
            if (
                original["token_ids"] != other["token_ids"]
                or original["correct"] != other["correct"]
            ):
                raise ValueError("Unexplained termination or grade difference")
            continue
        key = (pid, pos)
        if original["correct"] != other["correct"]:
            chosen.append((key, "discordant"))
        else:
            signature = hashlib.sha256(
                f"tinyml-fork-v1/{label}/{method}/{pid}".encode()
            ).hexdigest()
            controls[original["dataset"], original["correct"]].append((signature, key))
    return sorted(
        chosen
        + [(min(items)[1], "matched-grade control") for items in controls.values()]
    )


def generate(args):
    import sglang
    from sglang.srt.server_args import prepare_server_args
    from sglang_engine import launch
    from sglang_engine.runtime import SGLangRuntime
    from sglang_engine.client import (
        fill_request,
        parse_fill,
        score_request,
        parse_score,
    )

    out = args.out.resolve()
    out.mkdir(parents=True)
    rep = args.replica.resolve()
    ident = identity(rep)
    study, trial = configuration("bf16", "smoke", rep, ident["gpu"], out)
    rt = SGLangRuntime(trial.experiment, study)
    spec = rt._server_spec("target", None)
    argv = launch.argv(spec)
    os.environ.update(launch.environment(spec))
    engine = sglang.Engine(server_args=prepare_server_args(argv))
    eos = rt.eos_token_ids
    records = {}
    controls = []

    from tools.engaging.cold_request import cold_generate
    cold_receipts = []

    def cold(request, kind):
        response, _, retries = cold_generate(engine, request)
        cold_receipts.append(dict(kind=kind, cached_tokens=response["meta_info"]["cached_tokens"],
                                  retries=retries, prefix_tokens=len(request["input_ids"])))
        return response

    def fill(hist, n):
        return list(
            parse_fill(cold(fill_request(tuple(hist), n, eos), "fill"), eos).tokens
        )

    def score(hist, tokens):
        scored = parse_score(
            cold(score_request(tuple(hist), tuple(tokens), 5), "score"),
            tuple(hist),
            tuple(tokens),
        )
        # The final distribution predicts the next token, which has no supplied candidate.
        rows = scored.rows[:-1]
        if len(rows) != len(tokens) or any(row.candidate_logprob is None for row in rows):
            raise ValueError("Fork scorer returned incomplete candidate log probabilities")
        return rows

    def score_one(hist, token):
        r = score(hist, [token])[0]
        best, top = max(r.top, key=lambda a: a[1])
        return dict(
            gap=max(0.0, top - r.candidate_logprob),
            argmax=best,
            top5=list(r.top),
            candidate_logprob=r.candidate_logprob,
        )

    try:
        for job, phase, rotation in STUDIES[args.gpu]:
            orig = args.state / "runs" / job
            src = orig / f"{phase}-{rotation}"
            old = json.loads((src / "identity.json").read_text())
            if any(
                old[k] != ident[k]
                for k in (
                    "gpu",
                    "model_revisions",
                    "source",
                    "replica",
                    "torch",
                    "cuda",
                    "panels",
                )
            ):
                raise ValueError("Hardware, weights, or benchmark source changed")
            if not controls:
                guard = {p["prompt_id"]: p for p in panel("smoke")}
                raw = read_jsonl(orig / "smoke/bf16/records.jsonl")
                check_records(raw, list(guard))
                for rec in raw:
                    pref = list(
                        rt.encode(format_prompt(guard[rec["prompt_id"]]), False)
                    )
                    ids = fill(pref, rec["generation_budget"])
                    rows = score(pref, ids)
                    maximum = max(
                        max(lp for _, lp in r.top) - r.candidate_logprob for r in rows
                    )
                    if (
                        maximum > 0.2501
                        or not ids
                        or len(ids) > rec["generation_budget"]
                    ):
                        raise ValueError("BF16 positive control failed")
                    controls.append(
                        dict(
                            prompt_id=rec["prompt_id"],
                            tokens=len(ids),
                            max_gap=maximum,
                            identical=ids == rec["token_ids"],
                        )
                    )
                bad = (ids[0] + 71001) % 151600
                negative = score_one(pref, bad)
                if negative["gap"] <= 1.25:
                    raise ValueError("Perturbed token control failed")
                write_json(
                    out / "bf16-fork-smoke.json",
                    dict(controls=controls, negative=negative, identity=ident),
                )
            problems = {r["prompt_id"]: r for r in panel(phase)}
            data = {}
            for m in ("bf16", "hier-exact", "hier-relaxed"):
                rows = read_jsonl(src / "graded" / (m + ".jsonl"))
                check_records(rows, list(problems))
                data[m] = {r["prompt_id"]: r for r in rows}
            cache = {}

            def branch(hist, common, fork_token, budget):
                key = (tuple(hist), tuple(common), fork_token, budget)
                if key not in cache:
                    ids = list(common) + [fork_token]
                    rest = budget - len(ids)
                    if rest > 0 and fork_token not in eos:
                        ids += fill(hist + ids, rest)
                    if any(t in eos for t in ids[:-1]) or (
                        len(ids) != budget and ids[-1] not in eos
                    ):
                        raise ValueError("Illegal termination on a branch")
                    cache[key] = dict(
                        tokens=ids,
                        completion=rt.decode(tuple(ids)),
                        score=score_one(hist + list(common), fork_token),
                    )
                return cache[key]

            events = []
            for m in ("hier-exact", "hier-relaxed"):
                for (pid, pos), kind in choose(data["bf16"], data[m], m, job):
                    left, right = data["bf16"][pid], data[m][pid]
                    prompt = list(rt.encode(format_prompt(problems[pid]), False))
                    common = left["token_ids"][:pos]
                    if (
                        len(prompt) != left["prompt_tokens"]
                        or common != right["token_ids"][:pos]
                        or left["generation_budget"] != right["generation_budget"]
                    ):
                        raise ValueError("Different prompt, prefix or budget")
                    sides = {}
                    for name, r in (("bf16", left), ("hierarchy", right)):
                        tok = r["token_ids"][pos]
                        result = branch(prompt, common, tok, r["generation_budget"])
                        sides[name] = dict(
                            token=tok,
                            token_text=rt.tokenizer.decode(
                                [tok], skip_special_tokens=False
                            ),
                            original_correct=r["correct"],
                            same_full_output=r["token_ids"] == result["tokens"],
                            **result,
                        )
                    events.append(
                        dict(
                            method=m,
                            prompt_id=pid,
                            dataset=problems[pid]["dataset"],
                            position=pos,
                            selection=kind,
                            budget=left["generation_budget"],
                            branches=sides,
                        )
                    )
            records[job] = dict(
                phase=phase,
                rotation=rotation,
                methods={m: digest(src / "graded" / (m + ".jsonl")) for m in data},
                unique_branches=len(cache),
                events=events,
            )
    finally:
        engine.shutdown()
    write_json(
        out / "branches.json",
        dict(
            job=ident["job"],
            gpu=ident["gpu"],
            panels=records,
            cold_receipts=cold_receipts,
            cold_helper_sha256=digest(Path(__file__).with_name("cold_request.py")),
            script_sha256=digest(Path(__file__)),
        ),
    )


def evaluate_branches(args):
    from tools.engaging_grade import container_command, evaluate

    source = args.out / "branches.json"
    result = json.loads(source.read_text())
    cmd = container_command(args.image.resolve())
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("APPTAINER", "SINGULARITY"))
    }
    with TemporaryDirectory() as tmp:
        if not evaluate(
            cmd,
            f"import os,socket\nassert not os.path.exists({str(args.state)!r})\nassert {{n for _,n in socket.if_nameindex()}}<={{'lo'}}",
            tmp,
            env,
        ) or evaluate(cmd, "assert False", tmp, env):
            raise ValueError("Isolated grader controls failed")
        for job, v in result["panels"].items():
            tasks = {p["prompt_id"]: p for p in panel(v["phase"])}
            src = args.state / "runs" / job / f"{v['phase']}-{v['rotation']}" / "graded"
            original = {}
            for m, h in v["methods"].items():
                f = src / (m + ".jsonl")
                if digest(f) != h:
                    raise ValueError("Original grades changed")
                original[m] = {r["prompt_id"]: r for r in read_jsonl(f)}
            todo = {}

            def key(pid, completion):
                return pid, hashlib.sha256(completion.encode()).hexdigest()

            for e in v["events"]:
                pid = e["prompt_id"]
                for alias, m in (("bf16", "bf16"), ("hierarchy", e["method"])):
                    old = original[m][pid]
                    for text in (e["branches"][alias]["completion"], old["completion"]):
                        todo[key(pid, text)] = text

            def test(item):
                (pid, h), text = item
                p = tasks[pid]
                if p["dataset"] == "gsm8k":
                    return (pid, h), grade(p, text)
                program = (
                    p["prompt"]
                    + text
                    + "\n\n"
                    + p["test"]
                    + "\ncheck("
                    + p["entry_point"]
                    + ")\n"
                )
                return (pid, h), evaluate(cmd, program, tmp, env)

            with ThreadPoolExecutor(
                max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
            ) as ex:
                scores = dict(ex.map(test, todo.items()))
            for e in v["events"]:
                for alias, m in (("bf16", "bf16"), ("hierarchy", e["method"])):
                    r = original[m][e["prompt_id"]]
                    b = e["branches"][alias]
                    if (
                        scores[key(e["prompt_id"], r["completion"])] != r["correct"]
                        or r["correct"] != b["original_correct"]
                    ):
                        raise ValueError("Original grade failed to reproduce")
                    b["correct"] = scores[key(e["prompt_id"], b["completion"])]
                left, right = e["branches"]["bf16"], e["branches"]["hierarchy"]
                e["bf16_grade_reproduced"] = left["correct"] == left["original_correct"]
                e["fork_changes_grade"] = left["correct"] != right["correct"]
                e["reproduced_both_grades"] = (
                    e["bf16_grade_reproduced"]
                    and right["correct"] == right["original_correct"]
                )
            v["counts"] = {
                m: dict(
                    Counter(
                        "reproduced_difference"
                        if e["reproduced_both_grades"]
                        else "bf16_branch_changed_grade"
                        if not e["bf16_grade_reproduced"]
                        else "both_finish_same_grade"
                        for e in v["events"]
                        if e["selection"] == "discordant" and e["method"] == m
                    )
                )
                for m in ("hier-exact", "hier-relaxed")
            }
    write_json(
        args.out / "fork-graded.json",
        dict(
            **result,
            grader_job=os.environ["SLURM_JOB_ID"],
            source_sha256=digest(source),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("generate", "grade"))
    p.add_argument("--gpu", choices=STUDIES)
    p.add_argument("--replica", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--state", type=Path, required=True)
    args = p.parse_args()
    (generate if args.stage == "generate" else evaluate_branches)(args)


if __name__ == "__main__":
    main()
