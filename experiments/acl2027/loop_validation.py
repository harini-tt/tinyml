"""Validate gate decisions, causal acceptance and the token stream returned by SGLang."""
from collections import defaultdict
from .panels import read
import math

def check_loop_log(root,rows,args):
    gate=args["loop_gate"]
    data=defaultdict(list)
    for r in read(root/"loop.jsonl"):
        data[r["rid"]].append(r)
    assert set(data)<={r['rid'] for r in rows}|{'warmup0','warmup1'}
    audit=args["panel"]=="smoke" or bool(args["ids"])
    extended=0
    for row in rows:
        records=data[row["rid"]]
        pos=1
        assert len(records)==(row["checks"] or 0)
        for r in records:
            s=r["scores"]
            assert all(math.isfinite(v) and v<=1e-6 for v in s)
            assert 1<=len(s)==r["stages"]<=17 and 1+15*len(s)<=r["w"]<=256
            assert all(v>=gate for v in s[:-1])
            assert len(s)==17 or s[-1]<gate or gate==0 and len(s)==1
            extended+=len(s)>1
            if audit:
                ids,pred=r["ids"],r["pred"]
                assert len(ids)==len(pred)==1+15*len(s)
                assert r["start"]==row["prompt_tokens"]+pos-1
                assert ids[0]==row["token_ids"][pos-1]
                n=next((k for k in range(1,len(ids)) if ids[k]!=pred[k-1]),len(ids))
                assert n==r["commit"]
                k=min(n,row["n"]-pos)
                assert row["token_ids"][pos:pos+k]==pred[:k]
                pos+=k
        if audit:assert pos==row["n"]
    if gate==-1000:assert extended>0
    if gate==0:assert extended==0
