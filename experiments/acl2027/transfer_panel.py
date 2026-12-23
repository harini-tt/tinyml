"""Construct a disjoint panel for the follow-up sampling comparison.

Use only instructions from AlpacaEval, revision 2edc6fad8be6b14ea7230aabfd08188da6b8b814
on Hugging Face (tatsu-lab/alpaca_eval, CC BY-NC 4.0). No judge or output is used.
The panel stays local. Share the sampled IDs, input hashes and model results.
"""
import json
import hashlib
import unicodedata
from pathlib import Path
from collections import Counter
import argparse
from .panels import read, write, digest, STD, balanced_order, format_prompt


EXT = "3d3dadb62ff959f33091e5e33504edfbc9674bb247174b67050640f554c7a945"
EVAL = "d92b92c51e8f1962a21193abe74e6f727c2bc8286035f4041505ff38a7c3ae51"
EXCLUDE = {
    "calibration": "366caefc238e6969c80ac13758fefece6690ca30b8b85d5588c0b8ffdd8ecae6",
    "quantcal": "289f82585924864229554cb5c7200a6adc12a9f9cbfc362103d932ba2b7adb45",
    "quantcal2": "2113b9f7c6fc005d139876a5369e5689d3da616f981d92a8fe8509a4ec4ead1f",
    "confirmation": "71e8f6a13955a4207e9dac3a9050afe6fb8fb4539eb2a911bbf3071687a7efea",
    "standard_v1": STD,
}
COUNTS={"gsm8k":128, "mbpp":128,"alpaca":80}
SEED=2027
HELD="5feedbcc5330b01a7e97f6228de52cdb8ef95beb32d2de5c3cce3a5a3a7e23da"


def normalize(prompt):
    return "".join(c for c in unicodedata.normalize("NFKC",prompt).casefold() if c.isalnum())


def rank(row):
    return hashlib.sha256(("steve-transfer-20261223/" + row["prompt_id"]).encode()).hexdigest()


def encoded(tokenizer,model,item):
    key=item["prompt_id"]
    messages=[{"role":"user","content":format_prompt(item)}]
    kwargs={"date_string":"26 Jul 2024"} if model=="llama" else {"enable_thinking":False}
    ids=tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                      add_generation_prompt=True,**kwargs)
    assert tokenizer.decode(ids).endswith("assistant<|end_header_id|>\n\n" if model=="llama"
                                         else "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert not set(ids)&{tokenizer.unk_token_id}
    return dict(prompt_id=key,dataset=item["dataset"],input_ids=ids,cap=1024-len(ids),thinking=False)


def main(args):
    from transformers import AutoTokenizer
    pool,seen,used=[],set(),set()
    for file,h in EXCLUDE.items():
        src=args.source/(file+".jsonl")
        assert digest(src)==h
        for row in read(src):
            seen.add(row["prompt_id"])
            used.add(normalize(row["prompt"]))
    extension=args.source/"extension.jsonl"
    assert digest(extension)==EXT and digest(args.alpaca)==EVAL
    pool.extend(read(extension))
    aux=json.loads(args.alpaca.read_text())
    assert len(aux)==805
    for i,row in enumerate(aux):
        pool.append(dict(prompt_id=f"alpaca/{i}",dataset="alpaca",prompt=row["instruction"],
                         source=row["dataset"]))
    tokenizers={model:AutoTokenizer.from_pretrained(path,local_files_only=True)
                for model,path in [("qwen",args.qwen),("llama",args.llama)]}
    for model,tk in tokenizers.items():
        # Spotting even a single changed BOS, date string, or chat marker matters.
        std=read(args.source/"standard_v1.jsonl")
        old=read(args.inputs/model/"standard.jsonl")
        expected={r["prompt_id"]:r for r in old}
        assert len(expected)==len(old)==len(std)==464
        assert all(encoded(tk,model,row)==expected[row["prompt_id"]] for row in std)
    main,probe=[],[]
    counts=Counter()
    for row in sorted(pool,key=rank):
        ds=row["dataset"]
        norm=normalize(row["prompt"])
        if not norm or row["prompt_id"] in seen or norm in used or counts[ds]>COUNTS[ds]:
            continue
        tokens=[encoded(tk,m,row) for m,tk in tokenizers.items()]
        if min(x["cap"] for x in tokens)<256:continue
        seen.add(row["prompt_id"])
        used.add(norm)
        (main if counts[ds]<COUNTS[ds] else probe).append(row)
        counts[ds]+=1
    assert Counter(r["dataset"] for r in main)==COUNTS
    assert len(probe)==len(COUNTS)
    main=balanced_order(main,"dataset",20261223)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    write(out/"heldout.jsonl",main)
    assert digest(out/"heldout.jsonl")==HELD
    write(out/"pilot.jsonl",probe)
    assert {r["prompt_id"] for r in main}.isdisjoint(r["prompt_id"] for r in probe)
    print("selected",counts,"heldout",digest(out/"heldout.jsonl"))
    for model,tk in tokenizers.items():
        root=out/model
        root.mkdir(exist_ok=True)
        src=args.inputs/model
        lock=json.loads((src/"inputs.json").read_text())
        for file in lock["hashes"]:
            original=src/file
            assert digest(original)==lock["hashes"][file]
            (root/file).write_bytes(original.read_bytes())
        for panel,rows in [("heldout",main),("hpilot",probe)]:
            f=root/(panel+".jsonl")
            token_rows=[encoded(tk,model,r) for r in rows]
            write(f,token_rows)
            lock["hashes"][f.name]=digest(f)
            print(model,panel,len(rows),digest(f),min(r["cap"] for r in token_rows))
        lock.update(heldout=digest(out/"heldout.jsonl"),heldout_pilot=digest(out/"pilot.jsonl"),
                    heldout_seed=SEED,extension=EXT,alpaca_eval=EVAL)
        (root/"inputs.json").write_text(json.dumps(lock,indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for name in ("source","alpaca","inputs","qwen","llama","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    main(ap.parse_args())
