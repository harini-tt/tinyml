"""Time one versus two branches through native SGLang at observed exact rejections."""
import argparse
import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from data import read_jsonl, write_json
from sglang_engine import launch
from sglang_engine.runtime import SGLangRuntime
from tools.engaging_bench import MODEL, configuration, identity, panel


def branch_points(out, tokenizer):
    from data import format_prompt
    prompts = {r["prompt_id"]: r for r in panel("smoke")}
    records = read_jsonl(out / "smoke/hier-exact/records.jsonl")
    groups = defaultdict(list)
    for c in read_jsonl(out / "smoke/hier-exact-trace.jsonl"):
        groups[c["request"]].append(c)
    examples = []
    for row in records:
        text = format_prompt(prompts[row["prompt_id"]])
        prompt = tokenizer.apply_chat_template([{"role":"user","content":text}], tokenize=True,
                         return_dict=False, add_generation_prompt=True, enable_thinking=False)
        visible = list(row["token_ids"][:1])
        for c in groups[row["request_ids"][0]]:
            if c["accepted"] < c["drafted"] and c.get("rejected_token") is not None and c["second"]:
                examples.append(dict(prompt_id=row["prompt_id"], prefix=prompt + visible + c["emitted"][:-1],
                                     seeds=[c["rejected_token"],c["emitted"][-1]]))
            visible += c["emitted"]
    if not examples:
        raise ValueError("No observed runner-up correction in this smoke trace; collect a longer calibration trace")
    return examples[:8]


def measure(engine, prefix, branches, output_tokens):
    engine.flush_cache()
    engine.generate(input_ids=prefix, sampling_params={"temperature":0, "max_new_tokens":1})
    params = {"temperature":0, "max_new_tokens":output_tokens, "ignore_eos":True}
    start = perf_counter()
    result = engine.generate(input_ids=[prefix + tail for tail in branches], sampling_params=params)
    elapsed_ms = (perf_counter() - start) * 1000
    if isinstance(result, dict):
        result = [result]
    if len(result) != len(branches) or any(len(r["output_ids"]) != output_tokens for r in result):
        raise ValueError("Lane or token count mismatch in branch probe")
    return elapsed_ms, [r["output_ids"] for r in result], [
        {k:r["meta_info"].get(k) for k in ("cached_tokens","spec_verify_ct")} for r in result]


def probe(role, replica, out):
    from transformers import AutoTokenizer
    from sglang_engine import CHECKPOINTS
    key = "Qwen/Qwen3-8B"
    dest = out / "branches"
    if role == "inner":
        tokenizer = AutoTokenizer.from_pretrained(key, revision=CHECKPOINTS[key])
        cases = branch_points(out, tokenizer)
    else:
        cases = json.loads((dest / "drafts.json").read_text())
    name = "replica-dflash" if role == "inner" else "bf16"
    study, trial = configuration(name, "smoke-fast", replica, "branch probe", dest)
    rt = SGLangRuntime(trial.experiment, study)
    spec = rt._server_spec(role, 16 if role == "inner" else None)
    argv = launch.argv(spec)
    argv[argv.index("--max-running-requests") + 1] = "2"
    os.environ.update(launch.environment(spec))
    import sglang
    from sglang.srt.server_args import prepare_server_args
    engine = sglang.Engine(server_args=prepare_server_args(argv))
    try:
        rows = []
        for c in cases:
            tails = [[seed] for seed in c["seeds"]] if role == "inner" else c["tails"]
            output = 16 if role == "inner" else 1
            # Discard both graph-warming calls. Reset and re-prime the shared prefix every time.
            measure(engine, c["prefix"], tails[:1], output)
            _, generated, _ = measure(engine, c["prefix"], tails, output)
            if role == "inner":
                c["tails"] = [seed + ids for seed, ids in zip(tails, generated)]
            for rep in range(4):
                trial_ms = {}
                cache = {}
                for lanes in ((1,2) if rep % 2 == 0 else (2,1)):
                    elapsed, _, metrics = measure(engine, c["prefix"], tails[:lanes], output)
                    trial_ms[lanes], cache[lanes] = elapsed, metrics
                rows.append(dict(prompt_id=c["prompt_id"], prefix_tokens=len(c["prefix"]), repetition=rep,
                                 ms=trial_ms, added_ms=trial_ms[2]-trial_ms[1], metrics=cache))
        write_json(dest / f"{role}.json", {"cases":len(cases), "records":rows,
                   "median_added_ms_per_branch_event":statistics.median(r["added_ms"] for r in rows)})
        if role == "inner":
            write_json(dest / "drafts.json", cases)
    finally:
        engine.shutdown()
        rt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replica", type=Path, required=True)
    parser.add_argument("--role", choices=["inner","target"])
    args = parser.parse_args()
    out, replica = args.out.resolve(), args.replica.resolve()
    marker = json.loads((out / "gpu-smoke-passed.json").read_text())
    if marker["identity"] != identity(replica):
        raise RuntimeError("Branch probe needs the matched allocation smoke")
    if args.role:
        probe(args.role, replica, out)
        return
    (out / "branches").mkdir()
    for role in ("inner","target"):
        subprocess.run([sys.executable, "-m", "tools.engaging_branches", "--out", str(out),
                        "--replica", str(replica), "--role", role], check=True)


if __name__ == "__main__":
    main()
