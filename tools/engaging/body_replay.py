"""Reuse existing independent scores on identical histories, and score new trained-drafter histories."""

import argparse
import json
import os
from pathlib import Path

import torch
import transformers
from steve.utils import read_jsonl, write_json, write_jsonl
from sglang_engine import CHECKPOINTS
from tools.engaging.fidelity import load_reference, score_logits, summarize_row
from tools.engaging_bench import MAN, TARGET, panel, check_records, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "body", "previous", "reference"):
        parser.add_argument("--" + name, required=True, type=Path)
    a = parser.parse_args()
    read = lambda p: json.loads(p.read_text())
    a.out.mkdir(parents=True, exist_ok=False)
    if torch.cuda.get_device_name() != "NVIDIA L40S":
        raise ValueError("Require a matched L40S oracle")
    old = read(a.reference / "summary.json")
    src = read(a.previous / "identity.json")
    proof = read(a.body / "gpu-smoke-passed.json")["identity"]
    for k in ("gpu", "model_revisions", "panels", "replica"):
        if proof[k] != src[k]:
            raise ValueError("Different workload, checkpoint or generation server")
    if (
        old["device"] != proof["gpu"]
        or old["source"] != TARGET
        or old["revision"] != CHECKPOINTS[TARGET]
        or old["torch"] != str(torch.__version__)
        or old["transformers"] != transformers.__version__
    ):
        raise ValueError("Different reference GPU, target or software")
    sig = ("prompt_id", "prompt_tokens", "generation_budget", "token_ids")
    source = read_jsonl(a.reference / "details.jsonl")
    index = {(r["method"], r["prompt_id"]): r for r in source}
    if len(source) != len(index):
        raise ValueError("Duplicate native replay details")
    choices = read(a.body / "selection.json")
    methods = {}
    for name, engine in [
        ("dflash", "dflash"),
        ("dflash-relaxed", "dflash"),
        ("hier-exact", "hier-exact"),
        ("hier-relaxed", "hier-exact"),
    ]:
        for prec in {choices[engine]["selected"], "bf16"}:
            methods[name + "-" + prec] = name
    tasks = {r["prompt_id"]: r for r in panel("confirmation")}
    manifests = {}
    tables = {}
    previous = {}
    for name, role in sorted(methods.items()):
        f = a.body / "confirmation" / name / "method/records.jsonl"
        rows = read_jsonl(f)
        check_records(rows, list(tasks))
        g = a.previous / role / "records.jsonl"
        if digest(g) != old["input_sha256"][role]:
            raise ValueError("Historical scoring source changed")
        previous[role] = {r["prompt_id"]: r for r in read_jsonl(g)}
        tables[name] = {r["prompt_id"]: r for r in rows}
        manifests[name] = digest(f)
    model, eos, prefix_for, replay = load_reference(TARGET)
    control = read_jsonl(a.body / "smoke/bf16/records.jsonl")
    smoke = {r["prompt_id"]: r for r in panel("smoke")}
    check_records(control, list(smoke))
    details = []
    with torch.inference_mode():
        checked = []
        for row in control:
            pre = prefix_for(smoke[row["prompt_id"]])
            checked.append(
                summarize_row(*replay(pre, row["token_ids"]), row, "bf16", eos)
            )
        if any(
            r["above_policy_and_numerical_tolerance"] or r["stopping_errors"]
            for r in checked
        ):
            raise ValueError("Positive reference control failed")
        logits = model(
            input_ids=torch.tensor([pre], device="cuda"), use_cache=False
        ).logits[0, -1:]
        gap = score_logits(logits, logits.argmin(dim=-1), eos)[0].item()
        if gap <= 1.25:
            raise ValueError("Wrong-token control failed")
        write_json(a.out / "controls.json", dict(positive=checked, wrong_token_gap=gap))
        for pid, p in tasks.items():
            pre = prefix_for(p)
            cache = {}
            for name, role in methods.items():
                r = tables[name][pid]
                prior = previous[role][pid]
                if len(pre) != r["prompt_tokens"]:
                    raise ValueError("Prompt tokenization changed")
                if all(r[k] == prior[k] for k in sig):
                    detail = dict(index[role, pid])
                    if len(r["token_ids"]) != detail["scored_tokens"]:
                        raise ValueError("Old score is misaligned")
                    detail["from_job"] = old["job"]
                else:
                    ids = tuple(r["token_ids"])
                    if ids not in cache:
                        cache[ids] = replay(pre, list(ids))
                    detail = summarize_row(*cache[ids], r, role, eos)
                    detail["from_job"] = os.environ["SLURM_JOB_ID"]
                details.append(dict(detail, method=name))
    write_jsonl(a.out / "details.jsonl", details)
    write_json(
        a.out / "summary.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            generation_job=proof["job"],
            old_job=old["job"],
            source=TARGET,
            revision=old["revision"],
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            inputs=manifests,
            reference=digest(a.reference / "details.jsonl"),
            manifest=digest(MAN / "confirmation.jsonl"),
            script=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
