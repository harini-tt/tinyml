"""Separate causal suffix content, sequence length and output-head shape on frozen flagged histories."""

import argparse
import gc
import json
import os
from pathlib import Path

from steve.utils import read_jsonl, write_json
from sglang_engine import CHECKPOINTS
from tools.engaging_bench import digest


def cases(adjudication, run):
    doc = json.loads(adjudication.read_text())
    selected = []
    for method, count in (("hier-relaxed", 4), ("hier-exact", 2), ("bf16", 1), ("dflash-relaxed", 1)):
        raw = run / method / "records.jsonl"
        if digest(raw) != doc["input_sha256"][method]:
            raise ValueError("Different timed histories")
        rows = {r["prompt_id"]: r for r in read_jsonl(raw)}
        flags = sorted((e for e in doc["events"] if e["method"] == method),
                       key=lambda e: (-e["hf"]["full_sequence"]["gap"], e["prompt_id"], e["position"]))
        retained = 0
        for e in flags:
            record = rows[e["prompt_id"]]
            i, ids, hist = e["position"], record["token_ids"], e["history"]
            if len(hist) != record["prompt_tokens"] + i or hist[record["prompt_tokens"]:] != ids[:i] or e["chosen"] != ids[i]:
                raise ValueError("Misaligned adjudicated position")
            suffix = ids[i:-1]
            if not suffix:
                continue
            selected.append(dict(method=method, prompt_id=e["prompt_id"], position=i, history=hist, suffix=suffix,
                                 chosen=e["chosen"], full_reference=e["hf"]["full_sequence"], prefix_reference=e["hf"]["prefix"]))
            retained += 1
            if retained == count:
                break
    if len(selected)<4 or max(c["full_reference"]["gap"] for c in selected)<3:
        raise ValueError("The recorded large gap is a prerequisite")
    return doc, selected


def measure(model, history, suffix, chosen, check_api=False):
    import torch
    device = model.device
    def ids(tokens):
        return torch.tensor([tokens], dtype=torch.long, device=device)
    index = len(history) - 1
    def evaluate(seq):
        last = model.model(input_ids=ids(seq),use_cache=False).last_hidden_state
        full = model.lm_head(last)[0,index].float()
        single = model.lm_head(last[:,index:index+1,:].contiguous())[0,0].float()
        return last[0,index].float(), full, single
    def desc(logits):
        best=int(logits.argmax())
        return dict(argmax=best,gap=float(logits[best]-logits[chosen]))
    def diff(a,b):
        return float((a-b).abs().amax())
    original = history + suffix
    hidden, full, single = evaluate(original)
    short_hidden, short_full, short_single = evaluate(history)
    if check_api:
        api = model(input_ids=ids(original),use_cache=False).logits[0,index].float()
        api_prefix = model(input_ids=ids(history),use_cache=False,logits_to_keep=1).logits[0,-1].float()
        if not torch.equal(api,full) or not torch.equal(api_prefix,short_single):
            raise ValueError("Decomposed original or prefix graph disagreed with the actual HF model")
    perturbed = [(z+11939)%model.config.vocab_size for z in suffix]
    altered_h, altered, _ = evaluate(history+perturbed)
    repeated_h, repeated, _ = evaluate(original)
    # A change at the decision position is the positive control for dependency on input.
    changed=history.copy()
    changed[-1]=(changed[-1]+11939)%model.config.vocab_size
    _, changed_scores, _ = evaluate(changed+suffix)
    return dict(full=desc(full),full_single_head=desc(single),prefix_full_head=desc(short_full),prefix_single_head=desc(short_single),
                new_suffix=desc(altered),repeat=desc(repeated),suffix_max_logit_delta=diff(full,altered),
                suffix_max_hidden_delta=diff(hidden,altered_h),repeat_max_logit_delta=diff(full,repeated),
                repeat_max_hidden_delta=diff(hidden,repeated_h),prefix_max_hidden_delta=diff(hidden,short_hidden),
                decision_input_max_logit_delta=diff(full,changed_scores),
                common_hidden_max_head_delta=diff(full,single),prefix_common_hidden_max_head_delta=diff(short_full,short_single))


def main():
    import torch
    import transformers
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adjudication",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    doc, rows=cases(args.adjudication,args.run)
    gpu=torch.cuda.get_device_name()
    if gpu!=doc["device"] or gpu!="NVIDIA L40S" or CHECKPOINTS[doc["source"]]!=doc["revision"]:
        raise ValueError("Wrong GPU or target revision")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True)
    result=dict(job=os.environ["SLURM_JOB_ID"],gpu=gpu,uuid=str(torch.cuda.get_device_properties(0).uuid),
                revision=doc["revision"],source_sha256=digest(args.adjudication),script_sha256=digest(Path(__file__)),
                torch=str(torch.__version__),transformers=transformers.__version__,phases={})
    for dtype,attention in (("bfloat16","sdpa"),("bfloat16","eager"),("float32","eager")):
        model=transformers.AutoModelForCausalLM.from_pretrained(doc["source"],revision=doc["revision"],
                dtype=getattr(torch,dtype),device_map={"":"cuda:0"},attn_implementation=attention,local_files_only=True).eval()
        with torch.inference_mode():
            smoke=measure(model,[42,370,57,189],[710,360,220,349],42,check_api=True)
            if smoke["decision_input_max_logit_delta"]<1.0 or smoke["repeat_max_logit_delta"]!=0 or smoke["suffix_max_logit_delta"]!=0:
                raise ValueError(f"Failed dependency, repeatability or causal smoke: {smoke}")
            tag=dtype+"-"+attention
            write_json(args.out/(tag+"-smoke.json"),smoke)
            events=[]
            for i,c in enumerate(rows):
                v=measure(model,c["history"],c["suffix"],c["chosen"],check_api=(i==0))
                if v["repeat_max_logit_delta"]!=0 or v["decision_input_max_logit_delta"]<=0:
                    raise ValueError("Unstable or insensitive scored position")
                events.append({**{k:c[k] for k in ("method","prompt_id","position","chosen","full_reference","prefix_reference")},
                               "history_length":len(c["history"]),"suffix_length":len(c["suffix"]),**v})
            result["phases"][tag]=events
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write_json(args.out/"replay-shapes.json",result)


if __name__=="__main__":
    main()
