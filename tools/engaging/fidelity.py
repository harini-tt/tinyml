"""Teacher-force completed generations through an independent BF16 Transformers model."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import torch
import transformers
from steve.config import load_study
from benchmarks.datasets import format_prompt
from steve.utils import read_jsonl, write_json
from sglang_engine import CHECKPOINTS
from sglang_engine.divergence import NEAR_TIE
from tools.engaging_bench import BASE, MAN, METHODS, MODEL, check_records, digest, panel

TARGET = load_study(BASE)["models"][MODEL]["target"]


def score_logits(logits, tokens, eos):
    best, argmax = logits.max(dim=-1)
    selected = logits.gather(-1, tokens[:, None]).flatten()
    gaps = (best.float() - selected.float()).cpu()
    argmax = argmax.cpu()
    tokens = tokens.cpu()
    if not torch.isfinite(gaps).all():
        raise ValueError("Nonfinite BF16 logits")
    if not len(gaps) == len(tokens) or gaps.min().item() < 0:
        raise ValueError("Misaligned BF16 score rows")
    stop_diff = torch.zeros_like(gaps, dtype=torch.bool)
    for t in eos:
        stop_diff |= (argmax == t) | (tokens == t)
    stop_diff &= argmax != tokens
    return gaps, argmax, stop_diff


def summarize_row(gaps, best, stop, row, method, eos):
    ids = row["token_ids"]
    delta = None if method == "replica-dflash" else METHODS[method][2]
    tol = 1e-4
    clear = gaps > NEAR_TIE + tol
    counts = dict(
        scored_tokens=len(ids),
        positive_gaps=int((gaps > tol).sum()),
        above_quarter_nat=int(clear.sum()),
        above_one_nat=int((gaps > 1 + tol).sum()),
        stop_argmax_disagreements=int(stop.sum()),
        above_quarter_nat_at_stop=int((stop & clear).sum()),
        max_gap=float(gaps.max()),
    )
    idx = int(gaps.argmax())
    result = dict(
        method=method,
        prompt_id=row["prompt_id"],
        dataset=row["dataset"],
        **counts,
        max_at=dict(position=idx, token=ids[idx], bf16=int(best[idx])),
    )
    result["stopping_errors"] = int(
        any(t in eos for t in ids[:-1]) or (ids[-1] not in eos and len(ids) != row["generation_budget"])
    )
    if delta is not None:
        exceed = (gaps > delta + NEAR_TIE + tol) | (stop & clear)
        result["above_policy_and_numerical_tolerance"] = int(exceed.sum())
        if exceed.any():
            i = int(exceed.nonzero()[0, 0])
            result["first_over_bound"] = dict(
                position=i, token=ids[i], bf16=int(best[i]), gap=float(gaps[i])
            )
    return result


def load_reference(key):
    tok = transformers.AutoTokenizer.from_pretrained(
        key, revision=CHECKPOINTS[key], local_files_only=True
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        key,
        revision=CHECKPOINTS[key],
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    stop_ids = model.generation_config.eos_token_id
    eos = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids)

    def prefix_for(p):
        return tok.apply_chat_template(
            [{"role": "user", "content": format_prompt(p)}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def replay(prefix, ids):
        full = torch.tensor([prefix + ids[:-1]], device="cuda")
        logits = model(input_ids=full, use_cache=False).logits[0, -len(ids) :]
        return score_logits(logits, torch.tensor(ids, device="cuda"), eos)

    return model, eos, prefix_for, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--panel", choices=("smoke", "evaluation", "confirmation", "extension"))
    parser.add_argument("--prefill-panel", action="store_true", help="Replay the four native short-prompt prefill controls")
    args = parser.parse_args()
    if args.prefill_panel and (args.panel != "confirmation" or not args.run):
        parser.error("The short-prompt prefill experiment requires its full confirmation panel")
    if bool(args.run) != bool(args.panel):
        parser.error("--run and --panel must be provided together")
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise ValueError("Expected one allocated GPU")
    roles = {m: m for m in METHODS}
    if args.prefill_panel:
        from tools.engaging.prefill_panel import METHODS as prefill_roles
        roles = prefill_roles
        if not (args.run / "paired.json").is_file():
            raise ValueError("Incomplete prefill panel")
    args.out.mkdir(exist_ok=False, parents=True)
    key = TARGET
    if args.run:
        source = json.loads((args.run / "identity.json").read_text())
        if source["model_revisions"].get(key) != CHECKPOINTS[key]:
            raise ValueError("Reference checkpoint differs from the timed model")
    info = dict(
        job=os.environ["SLURM_JOB_ID"],
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        source=key,
        revision=CHECKPOINTS[key],
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        script_sha256=digest(Path(__file__)),
        control_sha256=digest(args.control_records),
        input_sha256={},
    )
    if args.panel == "extension":
        lock = json.loads((args.run / "extension-lock.json").read_text())
        manifest_sha = digest(MAN / "extension.jsonl")
        if lock["sha256"] != manifest_sha or set(lock["methods"]) != set(METHODS):
            raise ValueError("Replay extension differs from the timed manifest or methods")
        if any(digest(MAN / (s + ".jsonl")) != h for s, h in lock["prior"].items()):
            raise ValueError("Extension exclusions refer to a different prior panel")
        info["manifest_sha256"] = manifest_sha
        info["generation_job"] = source["job"]
    model, eos, prefix_for, replay = load_reference(key)

    with torch.inference_mode():
        smoke = {p["prompt_id"]: p for p in panel("smoke")}
        control = read_jsonl(args.control_records)
        check_records(control, list(smoke))
        controls = []
        for row in control:
            s = replay(prefix_for(smoke[row["prompt_id"]]), row["token_ids"])
            controls.append(summarize_row(*s, row, "bf16", eos))
        if any(r["above_policy_and_numerical_tolerance"] or r["stopping_errors"] for r in controls):
            raise RuntimeError(f"Reference replay failed: {controls}")
        prefix = prefix_for(next(iter(smoke.values())))
        logits = model(input_ids=torch.tensor([prefix], device="cuda"), use_cache=False).logits[0, -1:]
        bad = logits.argmin(dim=-1)
        negative = score_logits(logits, bad, eos)[0].item()
        if negative <= 1 + NEAR_TIE:
            raise RuntimeError("Perturbed-token control failed to expose the injected error")
        write_json(args.out / "controls.json", dict(positive=controls, injected_token_gap=negative))
        if not args.run:
            write_json(args.out / "summary.json", info)
            return

        if args.prefill_panel:
            info["generation_job"] = source["job"]
            info["manifest_sha256"] = digest(MAN / "confirmation.jsonl")
            info["roles"] = roles
        problems = {p["prompt_id"]: p for p in panel(args.panel)}
        rows_by_prompt = defaultdict(list)
        for method in roles:
            f = args.run / method / "records.jsonl"
            rows = read_jsonl(f)
            check_records(rows, list(problems))
            info["input_sha256"][method] = digest(f)
            for row in rows:
                rows_by_prompt[row["prompt_id"]].append((method, row))
        totals = defaultdict(lambda: defaultdict(int))
        maxima = defaultdict(float)
        with (args.out / "details.jsonl").open("x") as file:
            for pid, p in problems.items():
                prefix = prefix_for(p)
                cached = {}
                for method, row in rows_by_prompt[pid]:
                    if len(prefix) != row["prompt_tokens"]:
                        raise ValueError(f"Tokenizer mismatch on {pid}")
                    ids = tuple(row["token_ids"])
                    if ids not in cached:
                        cached[ids] = replay(prefix, list(ids))
                    detail = summarize_row(*cached[ids], row, roles[method], eos)
                    detail["method"] = method
                    file.write(json.dumps(detail, allow_nan=False) + "\n")
                    for group in ("all", row["dataset"]):
                        key = (method, group)
                        maxima[key] = max(maxima[key], detail["max_gap"])
                        totals[key]["prompts"] += 1
                        for field in (
                            "scored_tokens",
                            "positive_gaps",
                            "above_quarter_nat",
                            "above_one_nat",
                            "stop_argmax_disagreements",
                            "above_quarter_nat_at_stop",
                            "stopping_errors",
                            "above_policy_and_numerical_tolerance",
                        ):
                            if field in detail:
                                totals[key][field] += detail[field]
                file.flush()
        info["results"] = {
            method: {
                group: dict(totals[method, group], max_gap=maxima[method, group])
                for m, group in totals
                if m == method
            }
            for method in roles
        }
        write_json(args.out / "summary.json", info)


if __name__ == "__main__":
    main()
