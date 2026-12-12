"""Adjudicate frozen L4 smoke outputs at their original histories in independent precision/shape controls."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import torch
import transformers
from benchmarks.datasets import format_prompt
from steve.utils import read_jsonl, write_json
from sglang_engine import CHECKPOINTS
from tools.engaging.fidelity import score_logits,summarize_row
from tools.engaging_bench import TARGET,check_records,digest,panel

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if TARGET!="Qwen/Qwen3-4B" or torch.cuda.device_count()!=1 or "L4"!=torch.cuda.get_device_name().split()[-1]:
        raise ValueError("Expected one L4 and the pinned 4B model")
    out=a.out.resolve()
    out.mkdir(parents=True)
    tok=transformers.AutoTokenizer.from_pretrained(TARGET,revision=CHECKPOINTS[TARGET],local_files_only=True)
    problems={r["prompt_id"]:r for r in panel("smoke")}
    rows={}
    for label in ("bf16","dflash","dflash-relaxed","hier-exact","hier-relaxed","hier-exact-fast","hier-relaxed-fast"):
        method=label.removesuffix("-fast")
        folder=a.smoke/"uninstrumented" if label.endswith("-fast") else a.smoke
        file=folder/method/"records.jsonl"
        tab=read_jsonl(file)
        check_records(tab,list(problems))
        rows[label]=(method,tab,digest(file))
    histories={}
    for pid,task in problems.items():
        histories[pid]=tok.apply_chat_template([{"role":"user","content":format_prompt(task)}],tokenize=True,
            return_dict=False,add_generation_prompt=True,enable_thinking=False)
    output={}
    targets={}
    # Always examine the failed plain-BF16 prompt at every position; include all independent HF flags too.
    for precision,dtype in (("bf16",torch.bfloat16),("fp32",torch.float32)):
        model=transformers.AutoModelForCausalLM.from_pretrained(TARGET,revision=CHECKPOINTS[TARGET],local_files_only=True,
            dtype=dtype,device_map={"":"cuda:0"},attn_implementation="sdpa").eval()
        stops=model.generation_config.eos_token_id
        eos={stops} if isinstance(stops,int) else set(stops)
        def vector(history):
            inp=torch.tensor([history],device="cuda")
            return model(input_ids=inp,use_cache=False,logits_to_keep=1).logits[0,-1]
        with torch.inference_mode():
            test=vector(next(iter(histories.values())))
            bad=float((test.max()-test.min()).item())
            if bad<=1.25: raise ValueError("Failed negative wrong-token control")
            full={}
            if precision=="bf16":
                for label,(method,table,_) in rows.items():
                    records=[]
                    for row in table:
                        pid=row["prompt_id"]
                        pfx=histories[pid]
                        if row["prompt_tokens"]!=len(pfx):raise ValueError("Tokenizer differs")
                        ids=row["token_ids"]
                        inputs=torch.tensor([pfx+ids[:-1]],device="cuda")
                        logits=model(input_ids=inputs,use_cache=False,logits_to_keep=len(ids)).logits[0]
                        args=score_logits(logits,torch.tensor(ids,device="cuda"),eos)
                        d=summarize_row(*args,row,method,eos)
                        records.append(d)
                        for i,(gap,stop) in enumerate(zip(args[0].tolist(),args[2].tolist(),strict=True)):
                            bound=.25 if stop or "relaxed" not in method else 1.25
                            if gap>bound+.0001 or label=="bf16" and pid=="HumanEval/126":
                                targets[label,pid,i]=(ids[i],pfx+ids[:i],float(gap))
                        del logits,inputs
                    full[label]=records
            prefix=[]
            for (label,pid,pos),(chosen,hist,original) in targets.items():
                logits=vector(hist)
                top=int(logits.argmax())
                prefix.append(dict(method=label,prompt_id=pid,position=pos,chosen=chosen,argmax=top,
                    full_sequence_bf16_gap=original,gap=float(logits[top].float()-logits[chosen].float())))
            output[precision]=dict(negative_gap=bad,whole_sequences=full,same_history=prefix)
        del model,test,logits
        torch.cuda.empty_cache()
    write_json(out/"l4-smoke-adjudication.json",dict(job=os.environ["SLURM_JOB_ID"],gpu=torch.cuda.get_device_name(),
        revision=CHECKPOINTS[TARGET],device_uuid=str(torch.cuda.get_device_properties(0).uuid),
        source_hashes={s:z[2] for s,z in rows.items()},results=output,script_sha256=digest(Path(__file__))))

if __name__=="__main__":
    main()
