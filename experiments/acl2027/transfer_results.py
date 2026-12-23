"""Verify a full transfer panel against immutable prompts and recompute paired estimates."""
import argparse
import hashlib
from collections import Counter
from pathlib import Path
from .transfer_suite import ARMS, REPLAY, SEED, HELD, names, panel
from .transfer_panel import COUNTS
from .panels import read, digest
from .request_analysis import replay_rows, obj, summarize, write_csv, DRAWS
from .followup import marginal_paths
from .validate import validate
from .crosscheck import recompute


def review(root,inputs,stage,model):
    group=root/stage
    pf=obj(root/"preflight.json")
    lock=obj(inputs/"inputs.json")
    assert pf["inputs"]==lock and lock["heldout"]==HELD
    file=inputs/(panel(stage)+".jsonl")
    assert digest(file)==lock["hashes"][file.name]
    data=read(file)
    report=obj(group/"validated.json")
    assert report["complete"] and report["stage"]==stage and report["code"]==pf["code"]
    assert report["gpu"]==pf["gpu"] and report["args"]["seed"]==SEED
    assert report["args"]["model"]==model
    assert tuple(x["name"] for x in report["results"])==names(stage)
    assert set(names(stage))=={f.parent.name for f in group.glob("*/complete.json")}
    audit=[]
    for x in report["results"]:
        name=x["name"]
        folder=group/name
        cfg=obj(folder/"configuration.json")
        a=cfg["args"]
        assert cfg["gpu"]==pf["gpu"] and cfg["git"]==pf["code"] and cfg["inputs"]==lock
        assert a["model"]==model and a["panel"]==panel(stage) and a["seed"]==SEED
        assert not any(a.get(k) for k in ("ids","parts","limit","screen","score_replay","long",
                                         "standard_filter","duplex","draft4","route","allow_subset"))
        spec=ARMS[name]
        assert a["arm"]==spec[0]
        for k in ("stock","kl","native","marginal","full_draft","short_buffer","adaptive","shortcut"):
            assert bool(a.get(k))==("--"+k.replace("_","-") in spec)
        for k in ("budget","prefix_bound"):
            flag="--"+k.replace("_","-")
            assert a.get(k)==(float(spec[spec.index(flag)+1]) if flag in spec else None)
        assert x==dict(name=name,**validate(folder,group/"logs"/(name+".txt")))
        rows=read(folder/"records.jsonl")
        assert len(rows)==len(data)
        diag=name in (*REPLAY,"marginal")
        assert a["temp"]==int(not diag) and bool(a["teacher"])==diag
        if diag:
            ref=(group if stage=="hpilot" else root/"htime")/"bf16/records.jsonl"
            assert cfg["teacher_sha256"]==digest(ref)
            refrows=read(ref)
            assert len(rows)==len(refrows)
            assert all(r["prompt_id"]==q["prompt_id"] and r["token_ids"]==q["token_ids"]
                       for r,q in zip(rows,refrows,strict=True))
            reference={r["prompt_id"]:r for r in refrows}
            fn=marginal_paths(folder,reference) if name=="marginal" else replay_rows(folder,name,reference)
            assert len(list(fn))==len(rows)
        for r,d in zip(rows,data,strict=True):
            assert r["prompt_id"]==d["prompt_id"] and r["dataset"]==d["dataset"]
            assert r["prompt_tokens"]==len(d["input_ids"])
            assert r["n"]<=d["cap"] and r["cap"]==(r["n"] if diag else d["cap"])
            assert diag or r["seconds"]>0
        audit.append(dict(model="llama" if model=="llama31_8b" else "qwen",seed=SEED,arm=name,
            gpu_sha=hashlib.sha256(x["gpu"].encode()).hexdigest()[:10],source=x["sha"],
            code=x["code"],requests=x["records"],tokens=x["tokens"],memory_mib=x["memory_mib"],
            role="replay" if diag else "timed",grade_sha=""))
        print(model,stage,name,x["records"],x["tokens"],x["tps"],x["cap"])
    return audit


def collect(meta):
    model=meta["model"]
    assert model in ("llama","qwen")
    model_key="llama31_8b" if model=="llama" else "qwen3_8b"
    root,inputs,grade=map(Path,(meta["root"],meta["inputs"],meta["grade"]))
    data,audit={},[]
    ref={r["prompt_id"]:r for r in read(root/"htime/bf16/records.jsonl")}
    assert len(ref)==336
    def entry(pid,name):
        return data.setdefault((pid,name),dict(model=model,seed=SEED,method=name,
                                   task=ref[pid]["dataset"],prompt_id=pid))
    for stage in ("htime","hkl","hmarginal","hcontrol"):
        if stage in ("hmarginal","hcontrol") and not meta.get(stage):continue
        for item in review(root,inputs,stage,model_key):
            audit.append(item)
            name=item["arm"]
            folder=root/stage/name
            if stage=="hkl":
                for pid,metrics in replay_rows(folder,name,ref):
                    for method,m in metrics.items():
                        if method in ("sb05","sb5","mixB2","mix20"):continue
                        entry(pid,method).update(m)
                continue
            if stage=="hmarginal":
                for pid,md,pt in marginal_paths(folder,ref):
                    entry(pid,"fd1").update(md)
                    entry(pid,"fdpoint").update(pt)
                continue
            files=list((grade/stage).glob("*-"+name+".json"))
            assert len(files)==1
            g=obj(files[0])
            assert g["manifest"]==HELD and g["source"]==item["source"]
            item["grade_sha"]=digest(files[0])
            scores={s["prompt_id"]:float(s["pass"]) for s in g["samples"]}
            assert len(scores)==len(g["samples"])==256
            assert set(scores)=={p for p,r in ref.items() if r["dataset"]!="alpaca"}
            assert set(scores.values())<={0.,1.}
            for row in read(folder/"records.jsonl"):
                pid=row["prompt_id"]
                q=entry(pid,name)
                q.update(seconds=row["seconds"],tokens=row["n"],cap=float(row["cap_hit"]),
                         checks=row["checks"] or 0,prompt_tokens=row["prompt_tokens"])
                if pid in scores:q["accuracy"]=scores[pid]
                if name in ("direct0","fd0","bf16"):q["kl"]=0.
    for pid in ref:
        for m,source in (("inner1","s1"),("dbfast","db"),("adapt","sb")):
            if (pid,m) not in data:continue
            r=data[pid,source]
            entry(pid,m).update(kl=r["kl"],ref_n=r["ref_n"])
    assert len({x["gpu_sha"] for x in audit})==1
    for name in {m for _,m in data}:
        assert Counter(r["task"] for (_,m),r in data.items() if m==name)==COUNTS
    return [data[k] for k in sorted(data)],audit


def main(a):
    allrows,checks=[],[]
    for meta in obj(a.manifest):
        rows,audit=collect(meta)
        allrows.extend(rows)
        checks.extend(audit)
    a.out.mkdir(parents=True,exist_ok=True)
    write_csv(a.out/"per_prompt.csv",allrows)
    write_csv(a.out/"audit.csv",checks)
    summarize(a.out,allrows,DRAWS)
    recompute(a.out)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    main(ap.parse_args())
