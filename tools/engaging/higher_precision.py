"""Compare flagged emitted tokens against the same BF16 checkpoint evaluated using FP32 arithmetic."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch
import transformers
from steve.utils import write_json
from sglang_engine import CHECKPOINTS
from tools.engaging.adjudicate import bound, probe
from tools.engaging_bench import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("adjudication", nargs="+", type=Path)
    args = parser.parse_args()
    docs = [json.loads(f.read_text()) for f in args.adjudication]
    src = "Qwen/Qwen3-8B"
    if any(d["source"] != src or d["revision"] != CHECKPOINTS[src] for d in docs):
        raise ValueError("Expected the pinned source checkpoint for all inputs")
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise ValueError("Expected one allocated GPU")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = transformers.AutoModelForCausalLM.from_pretrained(
        src,
        revision=CHECKPOINTS[src],
        dtype=torch.float32,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Model parameter precision mismatch")
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)

    def forward(hist, chosen, cached):
        x = torch.tensor([hist], device="cuda")
        if cached:
            pre = model(input_ids=x[:, :-1], use_cache=True, logits_to_keep=1)
            last = model(
                input_ids=x[:, -1:],
                past_key_values=pre.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            ).logits[0, -1]
        else:
            last = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1]
        if last.dtype != torch.float32 or not torch.isfinite(last).all():
            raise ValueError("Invalid FP32 output")
        values, ids = last.topk(2)
        return dict(
            **probe(chosen, int(ids[0]), float(values[0] - last[chosen]), eos),
            runnerup=int(ids[1]),
            top_two_margin=float(values[0] - values[1]),
        )

    args.out.mkdir(parents=True)
    results = {}
    with torch.inference_mode():
        for file, d in zip(args.adjudication, docs, strict=True):
            if set(d["eos"]) != eos:
                raise ValueError("EOS IDs mismatch")
            controls = {}
            for c in d["controls"]:
                controls[c["kind"]] = forward(c["history"], c["chosen"], False)
            if controls["positive"]["gap"] > 0.25 or controls["injected"]["gap"] < 10:
                raise ValueError(f"Reference-control failure: {controls}")
            rows = []
            by_method = {}
            for e in d["events"]:
                hist, chosen = e["history"], e["chosen"]
                direct = forward(hist, chosen, False)
                cached = forward(hist, chosen, True)
                preceding = (
                    forward(hist[:-1], hist[-1], False) if e["position"] > 0 else None
                )
                flags = [
                    s["gap"] > bound(e["method"], chosen, s["argmax"], eos) + 1e-4
                    for s in (direct, cached)
                ]
                rows.append(
                    dict(
                        method=e["method"],
                        prompt_id=e["prompt_id"],
                        position=e["position"],
                        chosen=chosen,
                        full_prefix=direct,
                        cached_one=cached,
                        preceding_generated_token=preceding,
                        outside=flags,
                    )
                )
                counts = by_method.setdefault(e["method"], Counter())
                counts.update(
                    events=1,
                    full_prefix=int(flags[0]),
                    cached_one=int(flags[1]),
                    above_both=int(all(flags)),
                    native_high_precision_argmax_changed=int(
                        direct["argmax"] != cached["argmax"]
                    ),
                )
            results[d["device"]] = dict(
                adjudication_job=d["job"],
                adjudication_sha256=digest(file),
                by_method=by_method,
                cases=rows,
                controls=controls,
            )
    write_json(
        args.out / "fp32-diagnostic.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            gpu=torch.cuda.get_device_name(),
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            tf32=torch.backends.cuda.matmul.allow_tf32,
            checkpoint=src,
            revision=CHECKPOINTS[src],
            script_sha256=digest(Path(__file__)),
            panels=results,
        ),
    )


if __name__ == "__main__":
    main()
