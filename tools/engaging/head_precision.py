"""Screen lower-precision vocabulary projections at fixed BF16 hidden states on calibration prompts."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import random

import torch
import transformers
from steve.utils import read_jsonl, write_json
from sglang_engine import CHECKPOINTS
from tools.engaging_bench import MAN, digest


def round_fp4(x):
    magnitudes = x.abs()
    levels = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    midpoints = (levels[:-1] + levels[1:]) / 2
    index = torch.bucketize(magnitudes.contiguous(), midpoints)
    tie_up = (index < 7) & (index % 2 == 1) & (magnitudes == midpoints[index.clamp(max=6)])
    return levels[index + tie_up.long()] * x.sign()


def rounded_weights(w, mode):
    dest = torch.empty_like(w)
    global_scale = w.abs().amax().float() / (6 * 448)
    for start in range(0, len(w), 512):
        block = w[start : start + 512].float()
        if mode == "int8-row":
            scale = (block.abs().amax(dim=1, keepdim=True) / 127).to(torch.bfloat16).float()
            normalized = block / scale.clamp_min(1e-30)
            approx = normalized.round().clamp(-127, 127) * scale
        else:
            groups = block.reshape(len(block), -1, 16)
            local = groups.abs().amax(dim=2, keepdim=True) / (6 * global_scale).clamp_min(1e-30)
            scale = local.clamp(max=448).to(torch.float8_e4m3fn).float() * global_scale
            approx = (round_fp4(groups / scale.clamp_min(1e-30)) * scale).reshape_as(block)
        dest[start : start + len(block)].copy_(approx)
    return dest


def controls(device):
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 8.0, -1.5], device=device)
    expected = mid.new_tensor([0, 1, 1, 2, 2, 4, 4, 6, -1.5])
    if not torch.equal(round_fp4(mid), expected):
        raise ValueError("FP4 tie and saturation control failed")
    base = (
        torch.tensor([0.0, 1.0, -1.0], device=device, dtype=torch.bfloat16).unsqueeze(1).repeat(1, 128)
    )
    for mode in ("int8-row", "nvfp4-rtn"):
        if not torch.equal(rounded_weights(base, mode), base):
            raise ValueError(f"{mode} zero and constant controls failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise ValueError("Expected one allocated GPU")
    device = "cuda"
    controls(device)
    rows = {r["prompt_id"]: r for r in read_jsonl(args.tokens)}
    groups = defaultdict(list)
    for r in read_jsonl(MAN / "quantcal.jsonl"):
        groups[r["dataset"]].append(r["prompt_id"])
    if sorted(rows) != sorted(pid for v in groups.values() for pid in v):
        raise ValueError("Wrong calibration sequences")
    key = "Qwen/Qwen3-8B"
    with torch.inference_mode():
        model = transformers.AutoModelForCausalLM.from_pretrained(
            key,
            revision=CHECKPOINTS[key],
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        ).eval()
        W = model.get_output_embeddings().weight.detach()
        quant = {m: rounded_weights(W, m) for m in ("int8-row", "nvfp4-rtn")}
        eos = model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos)
        observations = []
        for dataset, ids in sorted(groups.items()):
            for pid in random.Random("tinyml-head-precision-42-" + dataset).sample(sorted(ids), 16):
                row = rows[pid]
                prefix, completion = row["prompt_ids"], row["completion_ids"]
                positions = (
                    torch.linspace(0, len(completion) - 1, min(32, len(completion)))
                    .round()
                    .long()
                    .unique()
                )
                tokens = torch.tensor([prefix + completion[:-1]], device=device)
                hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0]
                if not observations:
                    official = model(input_ids=tokens, use_cache=False).logits[0, -1].float()
                    independent = torch.nn.functional.linear(hidden[-1:], W)[0].float()
                    if (
                        int(official.argmax()) != int(independent.argmax())
                        or (official - independent).abs().max().item() > 0.5
                    ):
                        raise ValueError(
                            "Vocabulary projection disagrees with the model's official logits"
                        )
                states = hidden[positions.to(device) + len(prefix) - 1]
                reference = torch.nn.functional.linear(states, W).float()
                best, chosen = reference.max(dim=-1)
                p_log = reference.log_softmax(dim=-1)
                observed = torch.tensor(completion, device=device)[positions.to(device)]
                baseline_gap = best - reference.gather(1, observed[:, None]).flatten()
                for mode, weights in quant.items():
                    scores = torch.nn.functional.linear(states, weights).float()
                    alt = scores.argmax(dim=-1)
                    penalty = best - reference.gather(1, alt[:, None]).flatten()
                    kl = (p_log.exp() * (p_log - scores.log_softmax(dim=-1))).sum(dim=-1)
                    observations.append(
                        dict(
                            prompt_id=pid,
                            dataset=dataset,
                            mode=mode,
                            positions=positions.tolist(),
                            baseline_choice=chosen.tolist(),
                            candidate_choice=alt.tolist(),
                            baseline_rollout_gap=baseline_gap.tolist(),
                            gap_below_bf16_max=penalty.tolist(),
                            kl_nats=kl.tolist(),
                        )
                    )
        write_json(
            args.output,
            dict(
                job=os.environ["SLURM_JOB_ID"],
                gpu=torch.cuda.get_device_name(),
                model=key,
                revision=CHECKPOINTS[key],
                torch=str(torch.__version__),
                transformers=transformers.__version__,
                calibration_sha256=digest(args.tokens),
                script_sha256=digest(Path(__file__)),
                eos=sorted(eos),
                source_shape=list(W.shape),
                observations=observations,
            ),
        )


if __name__ == "__main__":
    main()
