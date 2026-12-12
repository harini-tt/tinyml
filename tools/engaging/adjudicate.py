"""Replay the actual histories flagged by the independent full-panel fidelity audit."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from benchmarks.datasets import format_prompt
from steve.utils import read_jsonl, write_json
from sglang_engine import CHECKPOINTS
from sglang_engine.divergence import NEAR_TIE
from tools.engaging_bench import METHODS, check_records, configuration, digest, panel


def bound(method, chosen, best, eos):
    stop_diff = chosen != best and (chosen in eos or best in eos)
    return NEAR_TIE + (0 if stop_diff else METHODS[method][2])


def probe(chosen, best, gap, eos):
    if not 0 <= gap < float("inf"):
        raise ValueError(f"Invalid gap {gap} for {chosen}")
    return dict(argmax=int(best), gap=float(gap), stop_disagreement=bool(
        chosen != best and (chosen in eos or best in eos)))


def hf(args):
    import torch
    import transformers
    from tools.engaging.fidelity import score_logits, summarize_row

    prior = json.loads((args.fidelity / "summary.json").read_text())
    source = prior["source"]
    device = torch.cuda.get_device_name()
    if (CHECKPOINTS[source], device, str(torch.__version__), transformers.__version__) != (
        prior["revision"], prior["device"], prior["torch"], prior["transformers"]):
        raise ValueError("Prior fidelity audit and HF adjudicator differ in revision, hardware or software")
    args.out.mkdir(exist_ok=False, parents=True)
    tasks = {p["prompt_id"]: p for p in panel(args.panel)}
    timed = {}
    for method in METHODS:
        f = args.run / method / "records.jsonl"
        if digest(f) != prior["input_sha256"][method]:
            raise ValueError(f"Wrong timed inputs for {method}")
        rows = read_jsonl(f)
        check_records(rows, list(tasks))
        timed[method] = {r["prompt_id"]: r for r in rows}
    details = read_jsonl(args.fidelity / "details.jsonl")
    if len(details) != len(tasks) * len(METHODS) or len({(d["method"], d["prompt_id"]) for d in details}) != len(details):
        raise ValueError("Incomplete detail audit")
    flagged = [d for d in details if d.get("above_policy_and_numerical_tolerance", 0)]
    for m in METHODS:
        if sum(d["above_policy_and_numerical_tolerance"] for d in flagged if d["method"] == m) != prior["results"][m]["all"].get("above_policy_and_numerical_tolerance", 0):
            raise ValueError("Prior flag count differs from the saved sequence details")
    tok = transformers.AutoTokenizer.from_pretrained(source, revision=prior["revision"], local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        source, revision=prior["revision"], dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", local_files_only=True).eval()
    stop = model.generation_config.eos_token_id
    eos = {stop} if isinstance(stop, int) else set(stop)

    def encode(task):
        return tok.apply_chat_template([{"role": "user", "content": format_prompt(task)}],
            tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)

    def tensor(ids):
        return torch.tensor([ids], device="cuda")

    def score_at(hist, chosen, width):
        x = tensor(hist)
        if not width or len(hist) <= width:
            last = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1]
        else:
            pre = model(input_ids=x[:, :-width], use_cache=True, logits_to_keep=1)
            last = model(input_ids=x[:, -width:], past_key_values=pre.past_key_values,
                         use_cache=True, logits_to_keep=1).logits[0, -1]
        best = int(last.argmax())
        return probe(chosen, best, (last[best].float() - last[chosen].float()).item(), eos)

    events, drift = [], []
    with torch.inference_mode():
        first = next(iter(tasks))
        hist = encode(tasks[first])
        logits = model(tensor(hist), use_cache=False, logits_to_keep=1).logits[0, -1]
        controls = []
        for kind, i in (("positive", int(logits.argmax())), ("injected", int(logits.argmin()))):
            controls.append(dict(kind=kind, history=hist, chosen=i, hf=score_at(hist, i, 0)))
        for d in flagged:
            m, pid = d["method"], d["prompt_id"]
            row = timed[m][pid]
            ids = row["token_ids"]
            prefix = encode(tasks[pid])
            if len(prefix) != row["prompt_tokens"]:
                raise ValueError(f"Prompt length changed for {pid}")
            logits = model(tensor(prefix + ids[:-1]), use_cache=False).logits[0, -len(ids):]
            gaps, best, st = score_logits(logits, tensor(ids)[0], eos)
            del logits
            observed = summarize_row(gaps, best, st, row, m, eos)
            positions = [i for i in range(len(ids)) if float(gaps[i]) > bound(m, ids[i], int(best[i]), eos) + 1e-4]
            if observed != d:
                drift.append(dict(method=m, prompt_id=pid, previous=d, current=observed))
            if len(positions) != observed["above_policy_and_numerical_tolerance"]:
                raise ValueError("Flag enumeration differs from original scorer")
            # Preserve known original positions if recomputation on another unit differs.
            positions = sorted(set(positions) | {d["first_over_bound"]["position"]})
            if d["max_gap"] > METHODS[m][2] + NEAR_TIE + 1e-4:
                positions = sorted(set(positions) | {d["max_at"]["position"]})
            for i in positions:
                chosen = ids[i]
                hist = prefix + ids[:i]
                shapes = dict(full_sequence=probe(chosen, int(best[i]), float(gaps[i]), eos))
                for label, width in (("prefix", 0), ("cached_one", 1), ("cached_16", 16),
                                     ("cached_48", 48), ("cached_64", 64)):
                    shapes[label] = score_at(hist, chosen, width)
                same = {other: rec[pid]["token_ids"][i] for other, rec in timed.items()
                        if len(rec[pid]["token_ids"]) > i and rec[pid]["token_ids"][:i] == ids[:i]}
                events.append(dict(method=m, prompt_id=pid, position=i, chosen=chosen, history=hist,
                                   same_history=same, hf=shapes))
    if controls[0]["hf"]["gap"] != 0 or controls[1]["hf"]["gap"] <= 10:
        raise ValueError("HF control failed")
    write_json(args.out / "hf-shapes.json", dict(
        job=os.environ["SLURM_JOB_ID"], uuid=str(torch.cuda.get_device_properties(0).uuid),
        device=device, source=source, revision=prior["revision"], eos=sorted(eos),
        source_fidelity_job=prior["job"], input_sha256=prior["input_sha256"],
        prior_summary_sha256=digest(args.fidelity / "summary.json"),
        prior_details_sha256=digest(args.fidelity / "details.jsonl"),
        script_sha256=digest(Path(__file__)), full_replay_drift=drift, controls=controls, events=events))


def native(args):
    import sglang
    import torch
    from sglang.srt.server_args import prepare_server_args
    from sglang_engine import launch
    from sglang_engine.client import fill_request, parse_fill, parse_score, score_request
    from sglang_engine.runtime import SGLangRuntime

    doc = json.loads((args.out / "hf-shapes.json").read_text())
    if (doc["job"] != os.environ["SLURM_JOB_ID"] or doc["device"] != torch.cuda.get_device_name()
            or doc["uuid"] != str(torch.cuda.get_device_properties(0).uuid)):
        raise ValueError("Expected both interpreters in the same allocation")
    study, trial = configuration("bf16", "smoke", None, doc["device"], args.out)
    rt = SGLangRuntime(trial.experiment, study)
    spec = rt._server_spec("target", None)
    argv = launch.argv(spec)
    # The original sequences fit 1024. Forced scoring includes a candidate and a bonus.
    if "--context-length" in argv:
        idx = argv.index("--context-length") + 1
        argv[idx] = str(max(int(argv[idx]), 1280))
    os.environ.update(launch.environment(spec))
    eos = rt.eos_token_ids
    if set(doc["eos"]) != eos:
        raise ValueError("Different EOS policies")
    engine = sglang.Engine(server_args=prepare_server_args(argv))

    def fill(hist):
        return parse_fill(engine.generate(**fill_request(hist, 1, eos)), eos).tokens[0]

    def score(hist, chosen):
        candidates = (chosen,)
        scored = parse_score(engine.generate(**score_request(hist, candidates, 5)), hist, candidates)
        row = scored.rows[0]
        best, lp = max(row.top, key=lambda pair: pair[1])
        p = probe(chosen, best, max(0., lp - row.candidate_logprob), eos)
        p["cached_tokens"] = scored.cached_tokens
        return p

    try:
        for event in [*doc["controls"], *doc["events"]]:
            hist, chosen = tuple(event["history"]), event["chosen"]
            engine.flush_cache()
            cold = score(hist, chosen)
            engine.flush_cache()
            native_argmax = fill(hist)
            engine.flush_cache()
            fill(hist[:-1])
            warm = score(hist, chosen)
            event["native"] = dict(cold_score=cold, primed_score=warm, greedy=native_argmax)
    finally:
        engine.shutdown()
    for event in doc["controls"]:
        positive = event["kind"] == "positive"
        for shape in ("cold_score", "primed_score"):
            gap = event["native"][shape]["gap"]
            if (positive and gap > NEAR_TIE + 1e-4) or (not positive and gap <= 10):
                raise ValueError(f"{shape} {event['kind']} control failed: {gap}")
    counts = {}
    for e in doc["events"]:
        c = counts.setdefault(e["method"], Counter())
        c["events"] += 1
        shapes = {**e["hf"], **{k: e["native"][k] for k in ("cold_score", "primed_score")}}
        flags = {k: v["gap"] > bound(e["method"], e["chosen"], v["argmax"], eos) + 1e-4 for k,v in shapes.items()}
        c.update({k: int(v) for k,v in flags.items()})
        c["outside_all_shapes"] += int(all(flags.values()))
        c["native_greedy_matched_chosen"] += int(e["native"]["greedy"] == e["chosen"])
        c["timed_bf16_chose_same"] += int(e["same_history"].get("bf16") == e["chosen"])
        e["outside"] = flags
    doc["counts"] = counts
    doc["native_torch"] = str(torch.__version__)
    doc["native_sglang"] = sglang.__version__
    doc["native_argv"] = argv
    write_json(args.out / "adjudication.json", doc)
    print(dict(counts), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("hf", "native"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fidelity", type=Path)
    p.add_argument("--run", type=Path)
    p.add_argument("--panel", choices=("evaluation", "confirmation", "extension"))
    args = p.parse_args()
    (hf if args.mode == "hf" else native)(args)


if __name__ == "__main__":
    main()
