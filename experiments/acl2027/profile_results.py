"""Analyze the paired model-specific temperature sensitivity on a single card per model."""
from pathlib import Path
import argparse
import hashlib
import json
from .request_analysis import obj, summarize, write_csv
from .followup import grades, describe
from .inference import entries
from .preset_suite import ARMS
from .panels import digest,STD
from .request_suite import SPECS
from tinyml_sglang.presets import PROFILES


def collect(model,root,grading):
    pf=obj(root.parent/"preflight.json")
    data=entries(root)
    assert len(data)==len(ARMS) and set(data)==set(ARMS)
    ids=set()
    results,audit=[],[]
    expected="qwen3_8b" if model=="qwen" else "llama31_8b"
    t,p,k=PROFILES[expected]
    for name in ARMS:
        report,cfg,rows=data[name]
        assert cfg["gpu"]==pf["gpu"] and cfg["git"]==pf["code"]
        assert cfg["inputs"]==pf["inputs"] and cfg["inputs"]["standard"]==STD
        args=cfg["args"]
        assert args["model"]==expected and args["seed"]==43 and args["panel"]=="standard"
        assert args["arm"]==SPECS[name][0] and args["stock"]==("--stock" in SPECS[name])
        assert args["standard_filter"] and args["temp"]==t and not args["teacher"]
        assert not any(args.get(f) for f in ("screen","long","short_buffer","adaptive","shortcut",
                                            "draft4","budget","prefix_bound","full_draft"))
        assert len(rows)==464
        keyset={(r["prompt_id"],r["dataset"],r["prompt_tokens"],r["cap"]) for r in rows}
        assert len(keyset)==464 and (not ids or ids==keyset)
        ids=keyset
        labels=list(grading.glob("*-"+name+".json"))
        assert len(labels)==1
        scores=grades(labels[0],root/name/"records.jsonl",rows)
        for r in rows:
            assert r["n"]>0 and r["prompt_tokens"]+r["cap"]==1024
            assert (r["temperature"],r["top_p"],r["top_k"])==(t,p,k or -1)
            row=dict(model=model,seed=43,method=name,prompt_id=r["prompt_id"],task=r["dataset"],
                     prompt_tokens=r["prompt_tokens"],tokens=r["n"],seconds=r["seconds"],
                     cap=float(r["cap_hit"]),checks=r["checks"] or 0.)
            if r["prompt_id"] in scores:row["accuracy"]=scores[r["prompt_id"]]
            results.append(row)
        audit.append(dict(model=model,seed=43,arm=name,gpu_sha=hashlib.sha256(cfg["gpu"].encode()).hexdigest()[:10],
                          source=report["sha"],code=pf["code"],requests=464,tokens=report["tokens"],
                          memory_mib=report["memory_mib"],role="timed",grade_sha=digest(labels[0]),
                          temperature=t,top_p=p,top_k=k or -1))
    return results,audit


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    data,audit=[],[]
    for r in json.loads(a.manifest.read_text()):
        assert r["model"] in ("llama","qwen")
        x,y=collect(r["model"],Path(r["timed"]),Path(r["grade"]))
        data+=x
        audit+=y
    write_csv(a.out/"per_prompt.csv",data)
    write_csv(a.out/"audit.csv",audit)
    write_csv(a.out/"requests_summary.csv",describe(data))
    summarize(a.out,data,10000)


if __name__=="__main__":main()
