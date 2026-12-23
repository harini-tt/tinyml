"""Compute completion speed, task metrics and paired intervals from numeric prompt rows."""
import csv
import numpy as np

def write(p,rows):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('w') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(data,arms,dest):
    rng=np.random.default_rng(1232026)
    key=lambda x:(x['task'],x['prompt'],x['seed'])
    d={a:sorted([r for r in data if r['method']==a],key=key) for a in arms}
    base=d[arms[0]]
    assert all(list(map(key,g))==list(map(key,base)) for g in d.values())
    seeds=sorted(set(x['seed'] for x in base))
    n=len(seeds)
    assert len(base)==464*n
    assert all([v['seed'] for v in base[i:i+n]]==seeds and len({v['prompt'] for v in base[i:i+n]})==1 for i in range(0,len(base),n))
    task=np.array([x['task'] for x in base[::n]])
    assert len(set(task))==4
    result=[];paired=[]
    for t in ['all','graded',*sorted(set(task))]:
        ix=np.where(np.ones(len(task),bool) if t=='all' else (task!='chat' if t=='graded' else task==t))[0]
        sample=np.concatenate([rng.choice(c,(5000,len(c))) for c in (np.where(task[ix]==ds)[0] for ds in sorted(set(task[ix])))],axis=1)
        sm={}
        for a in arms:
            metrics={}
            for k in ('seconds','tokens','checks','cap','passed','forward_kl','ref_tokens'):
                x=np.array([float(r[k]) if r[k]!='' else np.nan for r in d[a]]).reshape(-1,n)[ix].mean(axis=1)
                if np.isfinite(x).all():metrics[k]=np.r_[x.mean(),x[sample].mean(axis=1)]
            metrics['tps']=metrics['tokens']/metrics['seconds']
            metrics['tokens_per_check']=(metrics['tokens']-1)/metrics['checks']
            if 'forward_kl' in metrics:metrics['kl_per_token']=metrics['forward_kl']/metrics['ref_tokens']
            sm[a]=metrics
            result.append(dict(task=t,method=a,prompts=len(ix),seeds=' '.join(map(str,seeds)),**{k:float(metrics[k][0]) if k in metrics else '' for k in ['seconds','tokens','checks','cap','passed','forward_kl','ref_tokens','tps','tokens_per_check','kl_per_token']}))
        for a,b in ([('hier','eagle'),('relaxed','eagle'),('eagle4','eagle'),('exact','eagle'),('hier','eagle4'),('relaxed','eagle4'),('hier','exact'),('early','hier'),('early','eagle'),('early','exact')] if 'eagle' in sm else [(a,b) for a in ('steve','int8') for b in ('int8','int4') if a!=b] if 'dloop' not in sm else [('exact','dloop'),('dloop','one'),('dloop','direct'),('exact','direct'),('steve','dloop'),('steve','int8'),('int8','int4')]):
            m={'completion':sm[b]['seconds']/sm[a]['seconds'],'tps_ratio':sm[a]['tps']/sm[b]['tps']}
            for k in ['passed','forward_kl','kl_per_token']:
                if k in sm[a]:m[k+'_difference']=sm[a][k]-sm[b][k]
            for k,v in m.items():
                lo,hi=np.quantile(v[1:],[.025,.975])
                paired.append(dict(task=t,method=a,baseline=b,metric=k,estimate=v[0],low=lo,high=hi))
    for file,rows in [('aggregate',result),('paired',paired),('per_prompt',data)]:write(dest/(file+'.csv'),rows)
    for x in result:
        if x['task']=='all':print(x['method'],{k:round(v,5) for k,v in x.items() if isinstance(v,float)})
    for x in paired:
        if x['task']=='all' and x['metric']=='completion':print(x)
