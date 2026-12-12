#!/bin/bash
# Set Slurm partition at submission time, e.g. sbatch -p <gpu-partition>
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 00:15:00
set -euo pipefail
state=$1
export TINYML_DEVICE_MATCH="${2:-L40S}"
cd "$state/repo"
export HF_HOME="$state/hf" HF_HUB_OFFLINE=1
export TINYML_OUTPUT="$state/hf-reference-$SLURM_JOB_ID.json"
"${TINYML_REFERENCE_PYTHON:?set to an existing PyTorch and Transformers interpreter}" -u - <<'PY'
import os
from pathlib import Path
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from steve.config import generation_budget
from benchmarks.datasets import format_prompt
from steve.utils import write_json
from tools.engaging_bench import panel
from sglang_engine import CHECKPOINTS
from sglang_engine.divergence import NEAR_TIE
key = "Qwen/Qwen3-8B"
revision = CHECKPOINTS[key]
tokenizer = AutoTokenizer.from_pretrained(key, revision=revision, local_files_only=True)
assert torch.cuda.device_count() == 1 and os.environ["TINYML_DEVICE_MATCH"] in torch.cuda.get_device_name(0)
model = AutoModelForCausalLM.from_pretrained(key, revision=revision, dtype=torch.bfloat16, device_map={"":"cuda:0"}, attn_implementation="sdpa", local_files_only=True).eval()
eos = model.generation_config.eos_token_id
eos = {eos} if isinstance(eos, int) else set(eos)
records = []
with torch.inference_mode():
    for row in panel("smoke"):
        prefix = tokenizer.apply_chat_template([{"role":"user","content":format_prompt(row)}], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
        budget = generation_budget({"max_seq_len":1024,"max_new_tokens":96},len(prefix),row.get("max_new_tokens"))
        inputs = torch.tensor([prefix], device=model.device)
        out = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=budget, do_sample=False,
                             eos_token_id=sorted(eos), pad_token_id=tokenizer.eos_token_id, use_cache=True)
        completion = out[0,len(prefix):].tolist()
        assert completion and not eos.intersection(completion[:-1]) and (completion[-1] in eos or len(completion) == budget)
        logits = model(input_ids=out, use_cache=False).logits[0,len(prefix)-1:-1].float()
        gaps = (logits.max(dim=-1).values-logits.gather(-1,out[0,len(prefix):,None]).flatten()).tolist()
        rec = dict(prompt_id=row["prompt_id"],prompt_tokens=len(prefix),budget=budget,token_ids=completion,max_gap=max(gaps),positive_gaps=sum(g>0 for g in gaps))
        print(row["prompt_id"],len(completion),rec["max_gap"],flush=True)
        assert len(gaps)==len(completion) and max(gaps)<=NEAR_TIE+1e-4
        records.append(rec)
write_json(Path(os.environ["TINYML_OUTPUT"]),dict(job=os.environ["SLURM_JOB_ID"],gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),transformers=transformers.__version__,revision=revision,records=records))
PY
