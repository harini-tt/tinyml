"""Apply lm-evaluation-harness scorers to the exact completions saved by SGLang."""

import argparse
import json
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import lm_eval
import numpy as np
import yaml
from lm_eval.api.metrics import exact_match_fn
from lm_eval.filters import build_filter_ensemble
from tools.engaging_stats import binomial_upper

GSM_CONFIG = Path(lm_eval.__file__).parent / "tasks/gsm8k/gsm8k.yaml"


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def grade_math(docs, records):
    settings = yaml.safe_load(GSM_CONFIG.read_text())
    metric = settings["metric_list"][0]
    options = {
        key: metric[key]
        for key in ("ignore_case", "ignore_punctuation", "regexes_to_ignore")
    }
    instances = [
        SimpleNamespace(resps=[r["completion"]], doc=d, filtered_resps={})
        for d, r in zip(docs, records, strict=True)
    ]
    for pipeline in settings["filter_list"]:
        components = [
            (f["function"], {k: v for k, v in f.items() if k != "function"})
            for f in pipeline["filter"]
        ]
        build_filter_ensemble(pipeline["name"], components).apply(instances)
    return [
        {
            name: bool(
                exact_match_fn(
                    predictions=[value], references=[doc["answer"]], **options
                )["exact_match"]
            )
            for name, value in inst.filtered_resps.items()
        }
        for doc, inst in zip(docs, instances, strict=True)
    ]


def grade_instructions(docs, records):
    import random

    from langdetect import DetectorFactory
    from lm_eval.tasks.ifeval.utils import process_results

    DetectorFactory.seed = 0
    scored = []
    for doc, r in zip(docs, records, strict=True):
        random.seed(doc["key"])
        scored.append(process_results(doc, [r["completion"]]))
    return scored


def difference(reference, candidate):
    keys = list(reference)
    if set(keys) != set(candidate):
        raise ValueError("Unpaired task IDs")
    a = np.array([reference[k] for k in keys], dtype=float)
    b = np.array([candidate[k] for k in keys], dtype=float)
    delta = b - a
    rng = np.random.default_rng(88420)
    draws = rng.integers(0, len(keys), size=(10000, len(keys)))
    wins = int(np.sum(delta > 0))
    losses = int(np.sum(delta < 0))
    n = len(keys)
    lower = 1 - binomial_upper(n - wins, n) - binomial_upper(losses, n)
    family_tail = 0.05 / (2 * 4)
    lower4 = (
        1
        - binomial_upper(n - wins, n, family_tail)
        - binomial_upper(losses, n, family_tail)
    )
    return dict(
        one_sided_lower_95=lower,
        lower_95_adjusted_four_thresholds=lower4,
        difference=float(delta.mean()),
        paired_95pct=np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        wins=wins,
        losses=losses,
    )


def score(task, manifest, files):
    docs = read(manifest)
    if task == "ifeval":
        ids = {"ifeval/" + str(d["key"]): d for d in docs}
        if len(ids) != 541:
            raise ValueError("Expected the complete IFEval release")
    else:
        ids = {d["prompt_id"]: d for d in docs if d["dataset"] == "gsm8k"}
    all_grades = {}
    summaries = {}
    hashes = {}
    capped = {}
    for file in files:
        key = (
            file.parent.parent.name
            if file.parent.name == "method"
            else file.parent.name
        )
        if key in all_grades:
            raise ValueError(f"Repeated arm {key}")
        records = [r for r in read(file) if r["dataset"] == task]
        order = [r["prompt_id"] for r in records]
        if (
            set(order) != set(ids)
            or len(order) != len(ids)
            or any(r["status"] != "ok" for r in records)
        ):
            raise ValueError(f"Incomplete {task} outputs in {file}")
        samples = (grade_math if task == "gsm8k" else grade_instructions)(
            [ids[k] for k in order], records
        )
        if task == "ifeval":
            capped[key] = {r["prompt_id"] for r in records if r["cap_hit"]}
            for prompt_id, metrics in zip(order, samples, strict=True):
                expected = len(ids[prompt_id]["instruction_id_list"])
                if any(
                    len(metrics[name]) != expected
                    for name in ("inst_level_strict_acc", "inst_level_loose_acc")
                ):
                    raise ValueError(f"Incomplete instruction-level grades for {prompt_id}")
        all_grades[key] = dict(zip(order, samples, strict=True))
        summaries[key] = {
            m: float(
                np.mean(
                    [
                        v
                        for s in samples
                        for v in (s[m] if isinstance(s[m], list) else [s[m]])
                    ]
                )
            )
            for m in samples[0]
        }
        hashes[key] = sha256(file.read_bytes()).hexdigest()
    ref = next(
        (
            k
            for k in ("target", "bf16", "direct-d0", "direct-0", "dflash")
            if k in all_grades
        ),
        None,
    )
    primary = "strict-match" if task == "gsm8k" else "prompt_level_strict_acc"
    pair = {}
    if ref:
        primary_grades = {
            k: {pid: v[primary] for pid, v in vals.items()}
            for k, vals in all_grades.items()
        }
        for k, vals in primary_grades.items():
            references = [ref]
            if k.startswith("hier-d"):
                references.append(k.replace("hier-", "direct-", 1).removesuffix("-k48"))
            elif k.startswith("hier-k") and k[6:].isdigit():
                references.extend(("direct-1", "hier-k64"))
            elif k.startswith("hier-") and k != "hier-exact48":
                references.append(k.replace("hier-", "direct-", 1))
            elif k == "hier-exact48":
                references.append("direct-0")
            elif k.startswith(("int4-", "int8-", "fp8-", "nvfp4-", "bf16-")):
                precision, policy = k.split("-", 1)
                gap = policy.split("-", 1)[0].removeprefix("d")
                references.extend(("direct-0", "direct-" + gap, "int8-" + policy))
                if precision in {"int4", "bf16"}:
                    references.append("nvfp4-" + policy)
            # The fixed-width comparison isolates the outer gap within hierarchy.
            if k in {"hier-d025", "hier-d05", "hier-d1"}:
                references.append("hier-d0")
            elif k in {"hier-0.25", "hier-0.5", "hier-1"}:
                references.append("hier-0")
            for other in dict.fromkeys(references):
                if other in primary_grades and other != k:
                    baseline = primary_grades[other]
                    stats = difference(baseline, vals)
                    if task == "ifeval":
                        ids_at_cap = capped[other] | capped[k]
                        stats["wins_with_either_response_capped"] = sum(
                            vals[pid] and not baseline[pid] for pid in ids_at_cap
                        )
                        stats["losses_with_either_response_capped"] = sum(
                            baseline[pid] and not vals[pid] for pid in ids_at_cap
                        )
                    pair[k + "_vs_" + other] = stats
    return dict(
        task=task,
        harness_revision="d6de81643928d653435c431bae19945d41d32520",
        installed=metadata.version("lm_eval"),
        evaluation="official scoring of native timed completions",
        task_sha256=sha256(manifest.read_bytes()).hexdigest(),
        prompt_count=len(ids),
        **(
            {"instruction_count": sum(len(doc["instruction_id_list"]) for doc in docs)}
            if task == "ifeval"
            else {}
        ),
        primary=primary,
        input_hashes=hashes,
        summary=summaries,
        paired=pair,
        per_prompt=all_grades,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["gsm8k", "ifeval"])
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("records", nargs="+", type=Path)
    args = p.parse_args()
    result = score(args.task, args.manifest, args.records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    path = args.out.with_suffix(".tmp")
    path.write_text(json.dumps(result, indent=2) + "\n")
    path.replace(args.out)
