"""Lock intact long news/report prompts and measure exact direct and hierarchical decoding."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
from steve.utils import read_jsonl, write_json, write_jsonl
from tools.engaging.context_sweep import input_hash, scenario, server
from tools.engaging.development import invoke
from tools.engaging_bench import digest, identity
from sglang_engine.client import fill_request, parse_fill, parse_score, score_request
from tools.engaging_stats import comparison

ARCHIVE = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
TEMPLATES = "56d22ad4f382169c2b8a11ff4c982a4a1bea096c8152b0f0b85b64686b157c30"
TOK = "b968826d9c46dd6066d109eabc6255188de91218"
WHEEL = "rouge-1.0.1-py3-none-any.whl"
WHEEL_HASH = "28d118536e8c774dc47d1d15ec266479b4dd0914c4672ce117d4002789bdc644"
SIX_WHEEL = "six-1.17.0-py2.py3-none-any.whl"
SIX_HASH = "4721f391ed90541fddacab5acf947aa0d3dc7d27b2e1e8eda2be8970586c3274"
CAP = 512


def freeze(args):
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if (
        digest(args.assets / "data.zip") != ARCHIVE
        or digest(args.assets / "dataset2prompt.json") != TEMPLATES
    ):
        raise ValueError("Wrong public LongBench release")
    templates = json.loads((args.assets / "dataset2prompt.json").read_text())
    names = ("multi_news", "gov_report")
    selected = []
    with ZipFile(args.assets / "data.zip") as z:
        for ds in names:
            group = []
            for line in z.read("data/" + ds + ".jsonl").splitlines():
                r = json.loads(line)
                pid = ds + "/" + r["_id"]
                prompt = templates[ds].format(**r)
                ids = t.apply_chat_template(
                    [dict(role="user", content=prompt)],
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                if not 2048 <= len(ids) <= 4096:
                    continue
                group.append(
                    dict(
                        dataset=ds,
                        prompt_id=pid,
                        token_ids=ids,
                        input_sha256=input_hash(ids),
                        references=r["answers"],
                        source_row_sha256=hashlib.sha256(line).hexdigest(),
                    )
                )
            group.sort(
                key=lambda r: hashlib.sha256(
                    ("tinyml-long-docs-v1/" + r["prompt_id"]).encode()
                ).hexdigest()
            )
            selected += group[:32]
    selected.sort(
        key=lambda r: hashlib.sha256(
            ("tinyml-long-doc-order-v1/" + r["prompt_id"]).encode()
        ).hexdigest()
    )
    counts = dict(Counter(r["dataset"] for r in selected))
    if counts != {"multi_news": 32, "gov_report": 17}:
        raise ValueError("Unexpected locked sample counts")
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / "long-documents.jsonl"
    write_jsonl(file, selected)
    write_json(
        args.out / "lock.json",
        dict(
            sha256=digest(file),
            archive=ARCHIVE,
            template=TEMPLATES,
            counts=counts,
            model_revision=TOK,
            dataset_revision="5e628be450b7e67fb7ae6e201bd6d8f7056f7672",
            prompt_revision="2e00731f8d0bff23dc4325161044d0ed8af94c1e",
            tokenizer_sha256={
                k: digest(args.tokenizer / k)
                for k in ("tokenizer.json", "tokenizer_config.json")
            },
            cap=CAP,
        ),
    )


def subset_guard(rows):
    return [
        func([r for r in rows if r["dataset"] == ds], key=lambda x: len(x["token_ids"]))
        for ds in ("gov_report", "multi_news")
        for func in (min, max)
    ]


def horizon_rows(rows):
    def rank(r):
        return hashlib.sha256(("tinyml-summary-horizon/" + r["prompt_id"]).encode()).digest()
    chosen = [r for name in ("gov_report", "multi_news") for r in sorted(
        (r for r in rows if r["dataset"] == name), key=rank)[:8]]
    if len(chosen) != 16:
        raise ValueError("The diagnostic requires eight documents per workload")
    return sorted(chosen, key=rank)


def document_schedule(rows, stage, horizons):
    if stage == "guard":
        return [(r, 8) for r in subset_guard(rows)]
    plan = [(r, k) for r in rows for k in ((96, CAP) if horizons else (CAP,))]
    if horizons:
        plan.sort(key=lambda v: hashlib.sha256(
            f"tinyml-document-cap-order/{v[0]['prompt_id']}/{v[1]}".encode()).digest())
    return list(reversed(plan)) if stage == "reverse" else plan


def horizon_results(folder):
    table = {}
    for order in ("forward", "reverse"):
        arms = {}
        for method in ("direct", "seeded"):
            rows = read_jsonl(folder / order / method / "records.jsonl")
            arms[method] = {k: [r for r in rows if r["generation_budget"] == k] for k in (96,CAP)}
            if any(len(group) != 16 or len({r["prompt_id"] for r in group}) != 16 for group in arms[method].values()):
                raise ValueError("Incomplete horizon comparison")
        entry = {}
        for cap in (96, CAP):
            a, b = [arms[m][cap] for m in ("direct", "seeded")]
            entry[str(cap)] = comparison(a, b)
        prefix = {}
        for method, by in arms.items():
            keep = {r["prompt_id"]: r for r in by[CAP]}
            prefix[method] = sum(r["token_ids"] == keep[r["prompt_id"]]["token_ids"][:96] for r in by[96])
        table[order] = dict(paired=entry, identical_full_prefix=prefix)
    return table


def measure(args, rows, condition, stage):
    arm = "seeded" if condition == "seeded" else "ordinary"
    method = "dflash" if condition == "direct" else "hier-exact"
    d = args.out / stage / condition
    info = json.loads((args.out / arm / "gpu-smoke-passed.json").read_text())[
        "identity"
    ]
    if info["job"] != os.environ["SLURM_JOB_ID"]:
        raise ValueError("Allocation differs")
    os.environ["TINYML_PREFILL_STUDY_ARM"] = (
        "seeded-checked" if stage == "guard" and arm == "seeded" else arm
    )
    rt = scenario(method, args.replica, info["gpu"], d, CAP)
    eng = server(rt, "target_drafted" if method == "dflash" else "inner", CAP)
    res = []
    try:
        warm = tuple(rt.encode("Explain why a glass fogs up.", False))
        eng.generate(**fill_request(warm, 32, rt.eos_token_ids))
        for r, cap in document_schedule(rows, stage, bool(args.horizon_source)):
            ids = tuple(r["token_ids"])
            eng.flush_cache()
            req = fill_request(ids, cap, rt.eos_token_ids)
            start = perf_counter()
            output = eng.generate(**req)
            wall = perf_counter() - start
            out = parse_fill(output, rt.eos_token_ids)
            tokens = out.tokens
            if (
                out.cached_tokens != 0
                or not 0 < len(tokens) <= cap
                or set(tokens[:-1]) & rt.eos_token_ids
                or (len(tokens) < cap and tokens[-1] not in rt.eos_token_ids)
                or not out.first_token_s
                or out.first_token_s > wall + 0.01
            ):
                raise ValueError("Invalid cold document result")
            res.append(
                dict(
                    prompt_id=r["prompt_id"],
                    dataset=r["dataset"],
                    input_sha256=r["input_sha256"],
                    prompt_tokens=len(ids),
                    generation_budget=cap,
                    token_ids=list(tokens),
                    completion=rt.decode(tokens),
                    completion_tokens=len(tokens),
                    cap_hit=len(tokens) == cap,
                    ttft_s=out.first_token_s,
                    latency_s=wall,
                    request_id=out.request_id,
                    rounds=out.rounds,
                    status="ok",
                    correct=None,
                )
            )
    finally:
        eng.shutdown()
        rt.close()
    write_jsonl(d / "records.jsonl", res)


def oracle(args, rows, stages):
    info = json.loads((args.out / "ordinary/gpu-smoke-passed.json").read_text())[
        "identity"
    ]
    rt = scenario("bf16", args.replica, info["gpu"], args.out, CAP)
    eng = server(rt, "target", CAP)
    by = {r["prompt_id"]: r for r in rows}
    probes = {}
    try:
        for stage in stages:
            for f in (args.out / stage).glob("*/records.jsonl"):
                checked = []
                for r in read_jsonl(f):
                    hist = tuple(by[r["prompt_id"]]["token_ids"])
                    ids = tuple(r["token_ids"])
                    eng.flush_cache()
                    scored = parse_score(
                        eng.generate(**score_request(hist, ids, 5)), hist, ids
                    ).rows[:-1]
                    gaps = [
                        max(v for _, v in token.top) - token.candidate_logprob
                        for token in scored
                    ]
                    if len(gaps) != len(ids) or min(gaps) < -0.0001:
                        raise ValueError("Score rows misaligned")
                    checked.append(
                        dict(
                            prompt_id=r["prompt_id"],
                            scored=len(gaps),
                            max_gap=max(gaps),
                            over_quarter=sum(v > 0.2501 for v in gaps),
                        )
                    )
                probes[stage + "/" + f.parent.name] = dict(
                    rows=checked, raw_sha256=digest(f)
                )
    finally:
        eng.shutdown()
        rt.close()
    if stages == ["guard"] and any(
        e["over_quarter"] for group in probes.values() for e in group["rows"]
    ):
        raise ValueError("Document smoke exceeds exact tolerance")
    write_json(
        args.out
        / (
            "document-guard.json"
            if stages == ["guard"]
            else "native-document-replay.json"
        ),
        probes,
    )


def analyze(args, rows):
    import sys
    import numpy as np

    wheel = args.assets / WHEEL
    if digest(wheel) != WHEEL_HASH:
        raise ValueError("Unexpected ROUGE implementation")
    six_wheel = args.assets / SIX_WHEEL
    if digest(six_wheel) != SIX_HASH:
        raise ValueError("Unexpected ROUGE dependency")
    sys.path[:0] = [str(wheel), str(six_wheel)]
    from rouge import Rouge

    rouge = Rouge()
    refs = {r["prompt_id"]: r["references"] for r in rows}

    def score(pred, references):
        if not pred.strip():
            return 0.0
        return max(
            rouge.get_scores([pred], [ref], avg=True)["rouge-l"]["f"]
            for ref in references
        )

    checks = rouge.get_scores(["hello world"], ["hello world"], avg=True)["rouge-l"][
        "f"
    ]
    if abs(checks - 1) > 1e-6 or score("abc", ["pqrs"]) != 0:
        raise ValueError("ROUGE controls")
    timed = {}
    quality = {}
    paired_rouge = {}
    for stage in ("forward", "reverse"):
        tables = {}
        for f in (args.out / stage).glob("*/records.jsonl"):
            rs = read_jsonl(f)
            if {r["prompt_id"] for r in rs} != set(refs) or len(rs) != len(refs):
                raise ValueError("Incomplete long-document set")
            tables[f.parent.name] = rs
            for r in rs:
                r["rouge_l_f"] = score(r["completion"], refs[r["prompt_id"]])
            quality[stage + "/" + f.parent.name] = {
                ds: float(
                    np.mean(
                        [
                            r["rouge_l_f"]
                            for r in rs
                            if ds == "all" or r["dataset"] == ds
                        ]
                    )
                )
                for ds in ("all", "multi_news", "gov_report")
            }
            write_jsonl(f.parent / "scored.jsonl", rs)
        timed[stage] = {
            a + "_vs_" + b: comparison(tables[b], tables[a])
            for a, b in [
                ("ordinary", "direct"),
                ("seeded", "ordinary"),
                ("seeded", "direct"),
            ]
            if a in tables
        }
        for key in timed[stage]:
            a, b = key.split("_vs_")
            left = {r["prompt_id"]: r for r in tables[a]}
            right = {r["prompt_id"]: r for r in tables[b]}
            by = {}
            for ds in ("gov_report", "multi_news", "all"):
                strata = [
                    np.array(
                        [
                            left[k]["rouge_l_f"] - right[k]["rouge_l_f"]
                            for k in sorted(left)
                            if left[k]["dataset"] == name
                        ]
                    )
                    for name in ("gov_report", "multi_news")
                    if ds == "all" or ds == name
                ]
                rng = np.random.default_rng(42)
                draws = np.concatenate(
                    [rng.choice(s, size=(2000, len(s)), replace=True) for s in strata],
                    axis=1,
                ).mean(axis=1)
                by[ds] = dict(
                    mean_difference=float(np.concatenate(strata).mean()),
                    paired_95pct=np.quantile(draws, [0.025, 0.975]).tolist(),
                )
            paired_rouge[stage + "/" + key] = by
    write_json(
        args.out / "long-document-results.json",
        dict(
            job=json.loads((args.out / "ordinary/gpu-smoke-passed.json").read_text())[
                "identity"
            ]["job"],
            quality=quality,
            paired_rouge_l=paired_rouge,
            paired=timed,
            manifest=digest(args.assets / "long-documents.jsonl"),
            rouge_wheel=WHEEL_HASH,
            six_wheel=SIX_HASH,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--horizon-source", type=Path)
    p.add_argument("action", choices=("freeze", "panel", "score"))
    for k in ("assets", "out", "tokenizer", "pilot", "replica"):
        p.add_argument("--" + k, type=Path, required=k in ("assets", "out"))
    p.add_argument("--worker", nargs=2)
    p.add_argument("--oracle", nargs="+")
    args = p.parse_args()
    if args.action == "freeze":
        freeze(args)
        return
    lock = json.loads((args.assets / "lock.json").read_text())
    if digest(args.assets / "long-documents.jsonl") != lock["sha256"]:
        raise ValueError("Document source differs")
    rows = read_jsonl(args.assets / "long-documents.jsonl")
    if len(rows) != 49 or any(
        r["input_sha256"] != input_hash(r["token_ids"])
        or not 2048 <= len(r["token_ids"]) <= 4096
        for r in rows
    ):
        raise ValueError("Document lock failed")
    if args.horizon_source:
        source = json.loads(args.horizon_source.read_text())
        if (source["manifest"] != lock["sha256"] or not all(
                source["paired"][o]["seeded_vs_direct"]["all"]["completion_time_speedup"]["estimate"] < .95
                for o in ("forward","reverse"))):
            raise ValueError("The full long-document experiment did not trigger the horizon diagnostic")
        rows = horizon_rows(rows)
    if args.action == "score":
        analyze(args, rows)
        return
    if args.worker:
        measure(args, rows, *args.worker)
        return
    if args.oracle:
        oracle(args, rows, args.oracle)
        return
    pilot = json.loads(args.pilot.read_text())
    promote = all(
        v["4096-cold"]["seeded_vs_ordinary"]["completion"]["all"][
            "completion_time_speedup"
        ]["estimate"]
        >= 1.10
        and min(
            v[k]["seeded_vs_ordinary"]["completion"]["all"]["completion_time_speedup"][
                "estimate"
            ]
            for k in ("natural-cold", "natural-primed")
        )
        >= 0.95
        for v in pilot.values()
    )
    args.out.mkdir(parents=True)
    arms = ["ordinary", "seeded"] if promote else ["ordinary"]
    base = [
        "tools.engaging.long_documents",
        "panel",
        "--out",
        str(args.out),
        "--assets",
        str(args.assets),
        "--replica",
        str(args.replica),
        "--pilot",
        str(args.pilot),
        *(["--horizon-source", str(args.horizon_source)] if args.horizon_source else []),
    ]
    write_json(
        args.out / "design.json",
        dict(
            arms=arms,
            pilot_sha256=digest(args.pilot),
            horizon_source=digest(args.horizon_source) if args.horizon_source else None,
            horizon_ids=[r["prompt_id"] for r in rows] if args.horizon_source else None,
            lock=lock,
            script_sha256=digest(Path(__file__)),
        ),
    )
    for arm in arms:
        d = args.out / arm
        d.mkdir()
        os.environ["TINYML_PREFILL_STUDY_ARM"] = "seeded-checked" if arm == "seeded" else arm
        invoke(
            [
                "tools.engaging_bench",
                "smoke",
                "--out",
                str(d),
                "--replica",
                str(args.replica),
            ],
            d / "gate.log",
        )
        if json.loads((d / "gpu-smoke-passed.json").read_text())[
            "identity"
        ] != identity(args.replica):
            raise ValueError("Smoke and document GPU differ")
    order = ["direct", "seeded"] if args.horizon_source else ["direct", *arms]
    for stage in ("guard", "forward", "reverse"):
        for c in reversed(order) if stage == "reverse" else order:
            d = args.out / stage / c
            d.mkdir(parents=True)
            invoke([*base, "--worker", c, stage], d / "run.log")
            active = "tinyml shared BF16 prefill active" in (d / "run.log").read_text()
            if active != (c == "seeded"):
                raise ValueError("Unexpected prefill route")
        if stage == "guard":
            invoke([*base, "--oracle", "guard"], args.out / "document-guard.log")
    invoke([*base, "--oracle", "forward", "reverse"], args.out / "native-replay.log")
    if args.horizon_source:
        write_json(args.out / "horizon-results.json", horizon_results(args.out))
    write_json(
        args.out / "timing-ready.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            replay_sha256=digest(args.out / "native-document-replay.json"),
            lock_sha256=lock["sha256"],
        ),
    )


if __name__ == "__main__":
    main()
