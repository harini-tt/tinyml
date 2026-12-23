"""Follow-up analysis. No imputation, hardware pooling across arms, or token-level resampling.

To reproduce from raw data, use --runs MODEL:SEED:TIMED:DIAGNOSTIC:GRADES:REF for
each complete GPU block. The numeric release can also be analyzed with --csv.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import hashlib
from itertools import chain

import numpy as np
from .panels import digest, read, STD
from .validate import validate

TASKS = ("gsm8k", "humaneval", "mbpp", "chat")
SEED = 20261223
DRAWS = 10000
ROUTES = {"mix20": .2, "mixB2": math.exp(-2)}
ARM_MAP = {
    "direct1":"direct_d1", "db":"direct_d1", "d4":"direct_d1", "d4b":"direct_d1",
    "direct0":"direct_d0", "bf16":"bf16", "s1":"hier_d1", "sb":"hier_d1",
    "sb05":"hier_d1", "sb5":"hier_d1", "s0":"hier_d0", "replica":"replica_dflash",
    "shared":"hier_d1", "native":"hier_d1", "directkl":"direct_d1", "d4kl":"direct_d1",
}
BUDGET = {"sb":2., "db":2., "d4b":2., "sb05":.5,"sb5":5.}
REPLAY = {"shared":{"s1.0":"s1", "sB2":"sb", "sB0.5":"sb05", "sB5":"sb5", "r":"shared4"},
          "native":{"r":"replica"}, "directkl":{"d1.0":"direct1","dB2":"db"},
          "d4kl":{"d1.0":"d4", "dB2":"d4b"}}
# The reference p is evaluated on BF16-sampled histories in separate processes.
# First position uses p (zero KL) except native 4-bit prefill.
COMPARE = [
    ("s1","direct1"), ("s1","d4"), ("s1","replica"), ("s1","direct0"),
    ("sb","db"), ("sb","d4b"), ("sb","direct0"), ("sb","s1"),
    ("sb","replica"), ("s0","direct0"), ("s1","bf16"), ("sb","bf16"),
    ("s1","shared4"), ("shared4","replica"), ("d4","direct1"),
    ("sb","mix20"), ("sb","mixB2"), ("d4b","db"), ("db","direct0"),
    ("sb05","direct0"), ("sb5","direct0"), ("s1","s0"),
    ("sb","s0"), ("s1","mix20"), ("s1","mixB2"),
    ("direct1","direct0"), ("replica","bf16"), ("d4","bf16"), ("direct1","bf16"),
    ("s0","bf16"), ("direct0","bf16"), ("db","bf16"), ("s1","db"),
    ("sb05","sb"), ("sb5","sb"), ("sb05","db"), ("sb5","db"),
    ("s1","fd1"), ("s1","fd0"), ("s0","fd0"), ("s0","fd1"),
    ("sb","fd0"), ("sb","fdb"), ("fd0","direct0"), ("fd1","direct1"),
    ("fdb","db"), ("dbfast","db"), ("s64","sb"), ("s32","sb"),
    ("s32","s64"), ("s32","s0"), ("s32","direct0"), ("s32","dbfast"),
    ("adapt","s64"), ("adapt","s32"), ("adapt","sb"), ("adapt","dbfast"),
    ("adapt","fdb"), ("adapt","direct0"), ("adapt","fd0"), ("adapt","s0"),
    ("adapt","s1"), ("adapt","bf16"), ("adapt","db"), ("s32","fdb"),
    ("s64","dbfast"), ("adapt","direct1"), ("adapt","d4b"),
    ("s64","fd0"), ("s64","fdb"), ("s32","fd0"), ("s32","db"),
    ("fd0","bf16"), ("fd1","bf16"), ("fdb","bf16"), ("s32","bf16"),
    ("s1","d4b"), ("sb","fd1"), ("sb","dbfast"), ("s1","direct0"),
    ("sg","dg"), ("sg","s1"), ("sg","adapt"), ("sg","s0"),
    ("sg","direct0"), ("sg","fd0"), ("sg","fd1"), ("sg","fdb"),
    ("sg","dbfast"), ("sg","s32"), ("sg","bf16"), ("sg","replica"),
    ("sg","mixS"), ("dg","mixD"), ("sg","mixD"), ("dg","direct0"),
    ("dg","direct1"), ("dg","dbfast"), ("mixS","mixD"), ("mixS","mixB2"),
    ("adapt","mixS"), ("adapt","mixD"), ("s1","mixS"), ("s1","dg"),
    ("mixS","s0"), ("mixD","direct0"), ("s1","s32"), ("sg","sb"),
    ("sg","mixB2"), ("sg","d4"), ("sg","direct1"), ("s0","d4"),
    ("s1","fdb"), ("s1","dbfast"), ("adapt","fd1"),
    ("s1","fdpoint"), ("fd1","fdpoint"), ("fdpoint","direct1"),
    ("fd1","replica"), ("fd1","shared4"), ("sg","fdpoint"),
    ("s1","direct0"), ("d4","direct0"), ("direct1","d4"),
]
COMPARE += [
    ("inner1","point1"), ("inner0","point0"), ("point1","s1"), ("point0","s0"),
    ("point1","fd1"), ("point0","fd0"), ("inner0","fd0"), ("inner1","fd1"),
    ("inner0","direct0"), ("inner1","direct1"), ("inner1","s1"), ("inner0","s0"),
    ("routeS","routeD"), ("routeS","routeF"), ("routeS","mixS"), ("routeD","mixD"),
    ("routeS","adapt"), ("routeS","sb"), ("routeS","direct0"), ("routeS","fd0"),
    ("routeS","direct1"), ("routeS","fd1"), ("routeS","point1"), ("routeS","sg"),
    ("routeS","s0"), ("routeS","bf16"), ("routeD","db"), ("routeF","fdb"),
    ("routeD","direct0"), ("routeF","fd0"), ("routeF","fd1"),
    ("inner1","direct0"), ("inner1","fd0"), ("inner1","bf16"), ("inner1","replica"),
    ("inner1","shared4"), ("inner0","bf16"), ("s0","replica"),
    ("sg","routeS"), ("sg","routeF"), ("sg","inner0"), ("s32","inner0"),
]
COMPARE = list(dict.fromkeys(COMPARE))


def write_csv(file, rows):
    rows=list(rows)
    if not rows:
        return
    keys=list(dict.fromkeys(k for x in rows for k in x))
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def obj(p):
    return json.loads(p.read_text())


def est_mix(log_r, alpha):
    # Full trajectory log likelihood ratio. A sum of conditional KLs is not equivalent.
    return -float(np.logaddexp(math.log(alpha),math.log1p(-alpha)+log_r))


def replay_rows(folder, tag, reference):
    """Map token-conditional metrics to trajectories. Validate archived tokens."""
    stats=defaultdict(list)
    for row in read(folder/'diagnostics.jsonl'):
        stats[row['rid']].append(row)
    for r in read(folder/'records.jsonl'):
        pid=r['prompt_id']
        assert r['token_ids']==reference[pid]['token_ids']
        signals=stats[r['rid']]
        pos=int('direct' in tag or tag=='d4kl')
        for v in signals:
            assert pos==v['start']
            pos+=v['n']
        assert pos==r['n']
        metrics={}
        for key,label in REPLAY[tag].items():
            # The common first BF16 draw costs zero. Native 4-bit prefill is scored separately.
            k=math.fsum(v['sums'][key][0] for v in signals if not (v.get('prefill') and 'B' in key))
            assert k>=-1e-7 and math.isfinite(k)
            metrics[label]={'kl':max(k,0.),'ref_n':r['n']}
            if label in BUDGET:
                assert k<=BUDGET[label]+1e-6
        if tag=='native':
            llr=math.fsum(v['llr'] for v in signals)
            assert math.isfinite(llr)
            metrics['replica'].update(llr=llr,
                outside=math.fsum(v['ratio_outside'] for v in signals),
                stop_abs=math.fsum(v['stop_abs'] for v in signals))
            for lab,alpha in ROUTES.items():
                metrics[lab]=dict(kl=est_mix(llr,alpha),ref_n=r['n'])
        if tag=='shared':
            assert metrics['s1']['kl']<=metrics['shared4']['kl']+1e-7
            for label in ('sb','sb05','sb5'):
                assert metrics[label]['kl']<=metrics['s1']['kl']+1e-7
        yield pid,metrics


def block(model, seed, timed, diag, grade, ref, *, partial=False):
    seed=int(seed)
    target='llama31_8b' if model=='llama' else 'qwen3_8b'
    assert model in ('llama','qwen')
    device=set()
    evidence=defaultdict(dict)
    ids={}
    paths=[]
    if ref:
        assert ref.is_file()
        reference={r['prompt_id']:r for r in read(ref)}
        assert len(reference)==464 and all(r['arm']=='bf16' and r['temperature']==1 and r['seed']==seed for r in reference.values())
    else:
        reference=None
    for root in (timed,diag):
        if not root or not root.exists():
            continue
        for cfile in sorted(root.glob('*/complete.json')):
            f=cfile.parent
            tag=f.name
            assert tag in ARM_MAP
            replay=tag in REPLAY
            assert replay==(root==diag)
            cfg=obj(f/'configuration.json')
            a=cfg['args']
            ok=validate(f,root/'logs'/(tag+'.txt'))
            device.add(ok['gpu'])
            assert a['seed']==seed and a['model']==target and a['panel']=='standard'
            assert cfg['inputs']['standard']==STD and a['arm']==ARM_MAP[tag]
            assert bool(a['teacher'])==replay and a['temp']==int(not replay)
            assert a.get('budget')==BUDGET.get(tag)
            assert a['draft4']==(tag in ('d4','d4b','d4kl'))
            assert a['stock']==(tag in ('direct0','replica'))
            assert a['native']==(tag=='native') and not a['screen']
            assert a['short_buffer']==(tag=='s0')
            rows=read(f/'records.jsonl')
            assert len(rows)==464
            for r in rows:
                pid=r['prompt_id']
                v=(r['dataset'],r['prompt_tokens'])
                assert ids.setdefault(pid,v)==v
            if replay:
                assert reference and cfg['teacher_sha256']==digest(ref)
                for pid,vals in replay_rows(f,tag,reference):
                    for label,record in vals.items():
                        evidence[(pid,label)].update(record)
            else:
                labels=list(grade.glob('*-'+tag+'.json')) if grade is not None else []
                assert len(labels)<=1
                scores={}
                if labels:
                    s=obj(labels[0])
                    assert s['source']==ok['sha'] and s['manifest']==STD
                    scores={x['prompt_id']:float(x['pass']) for x in s['samples']}
                    assert set(scores)=={r['prompt_id'] for r in rows if r['dataset']!='chat'}
                    assert len(scores)==384
                elif not partial:raise ValueError(f'Missing grades for {f}')
                for r in rows:
                    pid=r['prompt_id']
                    item=dict(seconds=r['seconds'],tokens=r['n'],cap=float(r['cap_hit']),checks=r['checks'] or 0.,
                              prompt_tokens=r["prompt_tokens"])
                    if tag in ('bf16','s0','direct0'):
                        item['kl']=0.
                    if pid in scores:item['accuracy']=scores[pid]
                    evidence[(pid,tag)].update(item)
            paths.append(dict(model=model,seed=seed,arm=tag,gpu_sha=hashlib.sha256(ok['gpu'].encode()).hexdigest()[:10],
                              source=ok['sha'],code=ok['code'],requests=ok['records'],tokens=ok['tokens'],
                              memory_mib=ok["memory_mib"],role="replay" if replay else "timed",
                              grade_sha=digest(labels[0]) if not replay and labels else ""))
    assert len(device)==1 and len(ids)==464
    for pid,(dataset,_) in ids.items():
        if (pid,'direct0') in evidence and (pid,'replica') in evidence:
            exact=evidence[pid,'direct0']
            low=evidence[pid,'replica']
            for label,alpha in ROUTES.items():
                for k in ('seconds','tokens','accuracy','cap'):
                    if k in exact and k in low:
                        evidence[pid,label][k]=alpha*exact[k]+(1-alpha)*low[k]
    data=[dict(model=model,seed=seed,task=ids[pid][0],prompt_id=pid,method=tag,**metrics)
          for (pid,tag),metrics in sorted(evidence.items())]
    return data,paths


def compare(rows,draws=DRAWS):
    """Bootstraps share the same prompt resamples across all methods in a stratum."""
    totals,paired=[],[]
    for model in sorted({r['model'] for r in rows}):
        sub=[r for r in rows if r['model']==model]
        variants=sorted({r['method'] for r in sub})
        task_names=sorted({r["task"] for r in sub})
        assert set(task_names)<=set(TASKS)|{"alpaca"}
        for task in ('all',*task_names,'graded'):
            filtered=[r for r in sub if task in ('all',r['task']) or (task=='graded' and r['task'] not in ('chat','alpaca'))]
            labels={r['prompt_id']:r['task'] for r in filtered}
            pids=sorted(labels)
            n=len(pids)
            if n==0: continue
            rng=np.random.default_rng(SEED)
            weights=np.zeros((draws+1,n),dtype=np.float64)
            weights[0]=1/n
            for group in sorted(set(labels.values())):
                ix=[i for i,pid in enumerate(pids) if labels[pid]==group]
                weights[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=draws)/n
            dist={}
            slots=defaultdict(dict)
            for r in filtered:
                k=(r['seed'],r['prompt_id'])
                assert k not in slots[r['method']]
                slots[r['method']][k]=r
            for meth in variants:
                d=slots[meth]
                seeds=sorted({s for s,p in d})
                if not d:continue
                assert len(d)==len(seeds)*n
                keys=set.intersection(*(set(v) for v in d.values()))-{'seed','method','task','model','prompt_id'}
                vals={k:np.asarray([[d[s,p][k] for p in pids] for s in seeds],float) for k in sorted(keys)}
                assert all(np.isfinite(v).all() for v in vals.values())
                res={k:weights@v.mean(0) for k,v in vals.items()}
                if 'seconds' in res:
                    res['tps']=res['tokens']/res['seconds']
                    if 'checks' in res and res['checks'][0]>0:
                        res['tau']=res['tokens']/res['checks']
                        res['decode_tau']=(res['tokens']-1)/res['checks']
                if 'ref_n' in res:
                    res['kl_per_token']=res['kl']/res['ref_n']
                    if 'outside' in res:
                        res['outside_mass']=res['outside']/res['ref_n']
                        res['stop_abs_per_token']=res['stop_abs']/res['ref_n']
                base=dict(model=model,task=task,method=meth,prompts=n,seed_set='/'.join(map(str,seeds)))
                dist[meth]=(res,seeds)
                totals.append(dict(**base,**{k:float(v[0]) for k,v in res.items()}))
                for metric in ('kl','accuracy','tps','seconds','tokens','cap','tau','decode_tau','outside_mass','stop_abs_per_token','sample_kl','switch','max_log_ratio','share_open'):
                    if metric in res:
                        z=res[metric]
                        lo,hi=np.quantile(z[1:],[.025,.975])
                        paired.append(dict(**base,ref='self',metric=metric,value=z[0],lo=lo,hi=hi))
            for method,reference in COMPARE:
                if method not in dist or reference not in dist:continue
                m,s1=dist[method]
                b,s2=dist[reference]
                # Missing or incomplete blocks may be inspected individually,
                # but a paired result may never mix disjoint seed sets.
                if s1!=s2:continue
                for k,kind in [('seconds','speed'),('tokens','length_ratio'),('tps','tps_ratio'),('kl','kl_diff'),
                               ('accuracy','accuracy_pp'),('cap','cap_pp'),('kl','kl_ratio')]:
                    if not k in m or not k in b:continue
                    if kind=='speed':z=b[k]/m[k]
                    elif kind.endswith('_ratio'):
                        if (b[k]<=0).any(): continue
                        z=m[k]/b[k]
                    else:z=(m[k]-b[k])*(100 if kind.endswith('_pp') else 1)
                    assert np.isfinite(z).all()
                    lo,hi=np.quantile(z[1:],[.025,.975])
                    paired.append(dict(model=model,task=task,method=method,ref=reference,
                        prompts=n,seed_set='/'.join(map(str,s1)),metric=kind,value=z[0],lo=lo,hi=hi))
    return totals,paired


def summarize(out,rows,draws):
    totals,paired=compare(rows,draws)
    write_csv(out/'aggregate.csv',totals)
    write_csv(out/'paired.csv',paired)
    single=[]
    for seed in sorted({r['seed'] for r in rows}):
        ts,_=compare([r for r in rows if r['seed']==seed],draws=100)
        single.extend(ts)
    write_csv(out/'seeds.csv',single)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--runs',action='append')
    p.add_argument('--csv',type=Path)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--draws',type=int,default=DRAWS)
    a=p.parse_args()
    if a.csv:
        assert not a.runs
        rows=[{k:(v if k in ('model','task','method','prompt_id') else int(v) if k=='seed' else float(v))
               for k,v in r.items() if v!=''} for r in csv.DictReader(a.csv.open())]
    else:
        rows=[]
        paths=[]
        for s in a.runs:
            m,b,*dirs=s.split(':')
            timed,diag,grade,ref=[Path(x) if x else None for x in dirs]
            data,traces=block(m,b,timed,diag,grade,ref,partial=a.partial)
            rows.extend(data)
            paths.extend(traces)
        write_csv(a.out/'audit.csv',paths)
        write_csv(a.out/'per_prompt.csv',rows)
    summarize(a.out,rows,a.draws)


if __name__=='__main__':main()
