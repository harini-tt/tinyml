"""Compare a live verifier decision with cold-prefix native replay and segmented Transformers KV."""

import argparse
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from tinyml_sglang.causality import prompt_key, row_scores
from tools.engaging.cold_request import cold_generate
from tools.engaging.development import invoke
from tools.engaging_bench import configuration, digest


def make_plan(causal, doc, method):
    root = causal.parent / method
    proof = json.loads(causal.read_text())["methods"][method]
    if digest(root / "windows.jsonl") != proof["windows_sha256"]:
        raise ValueError("Recorded windows changed")
    traces = read_jsonl(root / "cycles.jsonl")
    windows = {
        (w["request"], w["start"]): w["ids"] for w in read_jsonl(root / "windows.jsonl")
    }
    rows = {r["prompt_id"]: r for r in read_jsonl(root / "method/records.jsonl")}
    prefix = {
        e["prompt_id"]: e["history"][: rows[e["prompt_id"]]["prompt_tokens"]]
        for e in doc["events"]
        if e["method"] == method
    }
    plans = {}
    for e in proof["probes"]:
        if not e["actual_history"]:
            continue
        pid = e["prompt_id"]
        r = rows[pid]
        rid = r["request_ids"][0]
        plen = len(prefix[pid])
        start = e["start"]
        pos = e["position"]
        hist = prefix[pid] + r["token_ids"][: start - plen]
        if len(hist) != start:
            raise ValueError("Invalid replay prefix")
        key = prompt_key(hist)
        block = windows[rid, start]
        plan = plans.setdefault(
            key,
            dict(
                start=start,
                prompt_id=pid,
                hist=hist,
                initial=start == plen,
                clean_window=dict(ids=block, rows=[]),
            ),
        )
        if plan["clean_window"]["ids"] != block:
            raise ValueError("Multiple windows at identical cold prefix")
        focus = sorted(
            set(map(int, e["focus_scores"]))
            | set(e["top_two"])
            | {e["best"], r["token_ids"][pos]}
        )
        # All focus values used for direct comparison have an original native logit.
        old = dict(e["focus_scores"])
        old.update(
            {str(k): v for k, v in zip(e["top_two"], e["top_values"], strict=True)}
        )
        plan["clean_window"]["rows"].append(
            dict(
                cut=e["cut"],
                focus=focus,
                position=pos,
                chosen=r["token_ids"][pos],
                same_original_history=e["same_original_history"],
                old_best=e["best"],
                old_scores=old,
                original_flag=any(
                    f["method"] == method
                    and f["prompt_id"] == pid
                    and f["position"] == pos
                    for f in doc["events"]
                ),
            )
        )
    if not any(p["initial"] for p in plans.values()):
        raise ValueError("No first-cycle controls")
    return plans, rows, traces, windows, prefix


def native(plans, method, out, replica, gpu):
    import sglang
    from sglang.srt.server_args import prepare_server_args
    from sglang_engine import launch
    from sglang_engine.runtime import SGLangRuntime

    folder = out / method
    folder.mkdir()
    write_json(folder / "targets.json", plans)
    study, trial = configuration(method, "evaluation", replica, gpu, folder)
    study["sglang"]["extra_env"]["TINYML_CAUSAL_PROBE"] = str(folder / "targets.json")
    rt = SGLangRuntime(trial.experiment, study)
    ss = rt._server_spec("inner", 16)
    os.environ.update(launch.environment(ss))
    engine = sglang.Engine(server_args=prepare_server_args(launch.argv(ss)))
    cold_ids = {}
    try:
        for key, p in sorted(
            plans.items(), key=lambda item: (not item[1]["initial"], item[0])
        ):
            # The native server receives token IDs and skips tokenizer initialization.
            # ignore_eos keeps the sole verification step reachable without min_new_tokens.
            response, _, retries = cold_generate(
                engine,
                dict(
                    input_ids=p["hist"],
                    sampling_params=dict(
                        temperature=0, max_new_tokens=2, ignore_eos=True
                    ),
                ),
            )
            meta = response["meta_info"]
            if len(response["output_ids"]) != 2 or not meta.get("id"):
                raise ValueError(
                    "Expected a new cold request and one verification step"
                )
            cold_ids[key] = dict(
                request=meta["id"], cached_tokens=meta["cached_tokens"], retries=retries
            )
    finally:
        engine.shutdown()
    write_json(folder / "cold-receipts.json", cold_ids)
    replays = [
        r
        for r in read_jsonl(folder / "interventions.jsonl")
        if r["key"] in cold_ids and r["request"] == cold_ids[r["key"]]["request"]
    ]
    if {x["key"] for x in replays} != set(plans) or len(replays) != len(plans):
        raise ValueError(
            "Cold graph did not see every confirmed zero-hit request exactly once"
        )
    by = {x["key"]: x for x in replays}
    metrics = []
    for key, p in plans.items():
        event = by[key]
        for r, new in zip(p["clean_window"]["rows"], event["scores"], strict=True):
            delta = max(
                abs(new["focus_scores"][k] - v) for k, v in r["old_scores"].items()
            )
            metrics.append(
                dict(
                    prompt_id=p["prompt_id"],
                    initial=p["initial"],
                    cut=r["cut"],
                    position=r["position"],
                    new=new,
                    original=r,
                    old_vs_new_logit_delta=delta,
                    argmax_changed=new["best"] != r["old_best"],
                    gap=max(new["top_values"]) - new["focus_scores"][str(r["chosen"])],
                    repeat=event["duplicate"],
                    replays=event["graph_replays"],
                )
            )
    write_json(folder / "cold-replay.json", metrics)


def retain_cache_prefix(cache, keep):
    length = int(cache.get_seq_length())
    if not 0 <= keep <= length:
        raise ValueError("Requested KV prefix exceeds replayed window")
    if keep < length:
        cache.crop(keep - length)
    if int(cache.get_seq_length()) != keep:
        raise ValueError("Transformers KV rollback retained the wrong number of tokens")


def hf(args, doc, causal):
    import torch
    import transformers
    from sglang_engine import CHECKPOINTS

    key = "Qwen/Qwen3-8B"
    m = transformers.AutoModelForCausalLM.from_pretrained(
        key,
        revision=CHECKPOINTS[key],
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    report = {}
    with torch.inference_mode():
        for method in json.loads(causal.read_text())["methods"]:
            plans, rows, traces, windows, original = make_plan(causal, doc, method)
            selected = {(p["prompt_id"], p["start"]): p for p in plans.values()}
            events = []
            for pid, r in rows.items():
                keyrid = r["request_ids"][0]
                cache = m(
                    input_ids=torch.tensor([original[pid]], device="cuda"),
                    use_cache=True,
                    logits_to_keep=1,
                ).past_key_values
                for c in (t for t in traces if t["request"] == keyrid):
                    start = c["start"]
                    if cache.get_seq_length() != start:
                        raise ValueError("HF cached prefix discontinuity")
                    ids = torch.tensor([windows[keyrid, start]], device="cuda")
                    result = m(input_ids=ids, past_key_values=cache, use_cache=True)
                    cache = result.past_key_values
                    p = selected.get((pid, start))
                    if p:
                        for row in p["clean_window"]["rows"]:
                            scored = row_scores(
                                result.logits[0, row["cut"]], row["focus"]
                            )
                            events.append(
                                dict(
                                    prompt_id=pid,
                                    position=row["position"],
                                    initial=p["initial"],
                                    original_flag=row["original_flag"],
                                    same_original_history=row["same_original_history"],
                                    chosen=row["chosen"],
                                    native_argmax=row["old_best"],
                                    segmented=scored,
                                    gap=max(scored["top_values"])
                                    - scored["focus_scores"][str(row["chosen"])],
                                )
                            )
                    retain_cache_prefix(cache, start + c["committed"])
            if len(events) != sum(
                len(p["clean_window"]["rows"]) for p in plans.values()
            ):
                raise ValueError("Missing segmented replay row")
            report[method] = events
    write_json(args.out / "hf-segmented.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("native", "worker", "hf"))
    p.add_argument("--causal", required=True, type=Path)
    p.add_argument("--adjudication", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--replica", required=True, type=Path)
    p.add_argument("--method", choices=("hier-exact", "hier-relaxed"))
    args = p.parse_args()
    args.out = args.out.resolve()
    causal = args.causal
    spec = json.loads(causal.read_text())
    doc = json.loads(args.adjudication.read_text())
    if digest(args.adjudication) != spec["original_adjudication_sha256"]:
        raise ValueError("Different adjudication")
    if args.stage == "hf":
        import torch

        ident = json.loads((args.out / "gpu-smoke-passed.json").read_text())["identity"]
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        if (
            ident["uuid"].removeprefix("GPU-") != uuid.removeprefix("GPU-")
            or ident["job"] != os.environ["SLURM_JOB_ID"]
        ):
            raise ValueError("Native and HF replay did not share the same GPU")
        hf(args, doc, causal)
        write_json(
            args.out / "window-replay.json",
            dict(
                job=ident["job"],
                gpu=ident["gpu"],
                causal_sha256=digest(causal),
                hf_sha256=digest(args.out / "hf-segmented.json"),
                native={
                    m: digest(args.out / m / "cold-replay.json")
                    for m in spec["methods"]
                },
                script_sha256=digest(Path(__file__)),
            ),
        )
        return
    if args.stage == "worker":
        plans, *_ = make_plan(causal, doc, args.method)
        native(plans, args.method, args.out, args.replica, doc["device"])
        return
    args.out.mkdir(parents=True)
    invoke(
        [
            "tools.engaging_bench",
            "smoke",
            "--replica",
            str(args.replica),
            "--out",
            str(args.out),
        ],
        args.out / "gate.log",
    )
    ident = json.loads((args.out / "gpu-smoke-passed.json").read_text())["identity"]
    if ident["gpu"] != doc["device"] or ident["job"] != os.environ["SLURM_JOB_ID"]:
        raise ValueError("Wrong hardware")
    for m in spec["methods"]:
        invoke(
            [
                "tools.engaging.window_replay",
                "worker",
                "--causal",
                str(causal),
                "--adjudication",
                str(args.adjudication),
                "--out",
                str(args.out),
                "--replica",
                str(args.replica),
                "--method",
                m,
            ],
            args.out / (m + ".log"),
        )


if __name__ == "__main__":
    main()
