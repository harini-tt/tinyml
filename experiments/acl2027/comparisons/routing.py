"""One coin per request, estimated from trajectory likelihoods on the same BF16 histories."""
import numpy as np
from pathlib import Path
import csv, sys
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def run(folder):
    data=read(folder/'per_prompt.csv')
    diag=read(folder/'trajectory.csv')
    key=lambda r:(r['task'],r['prompt'],int(r['seed']))
    refs=sorted(diag,key=key)
    ns=len({key(r)[-1] for r in refs})
    assert len(refs)==ns*464==len(set(map(key,refs)))
    for i in range(0,len(refs),ns):
        assert len({key(r)[:2] for r in refs[i:i+ns]})==1
    task=np.array([r['task'] for r in refs[::ns]])
    def col(rows,k):
        return np.array([float(r[k]) if r[k]!='' else np.nan for r in rows])
    rng=np.random.default_rng(1232026)
    boot=np.concatenate([rng.choice(x,(5000,len(x))) for x in (np.where(task==t)[0] for t in sorted(set(task)))],axis=1)
    def agg(raw):
        x=raw.reshape(-1,ns).mean(axis=1)
        return np.r_[np.nanmean(x),np.nanmean(x[boot],axis=1)]
    def interval(x):
        return dict(estimate=x[0],low=np.quantile(x[1:],.025),high=np.quantile(x[1:],.975))
    out=[]; pairs=[]; summary=[]
    for arm,tag in (('int8','8'),('int4','4'),('steve','steve')):
        rows=sorted([r for r in data if r['method']==arm],key=key)
        assert list(map(key,rows))==list(map(key,refs))
        assert np.allclose(col(rows,'forward_kl'),col(refs,'kl_'+tag),atol=1e-8,rtol=1e-7)
        assert np.array_equal(col(rows,'ref_tokens'),col(refs,'ref_tokens'))
        for r,v in zip(refs,rows):
            r['time_'+tag]=v['seconds']
            r['pass_'+tag]=v['passed']
    S={k:agg(col(refs,k)) for k in refs[0] if k.startswith(('kl_', 'time_', 'pass_', 'stop_abs_', 'ratio_outside_', 'ref_tokens'))}
    S['gain_vs_4']=1-S['kl_steve']/S['kl_4']
    S['gain_vs_shared4']=1-S['kl_steve']/S['kl_shared4']
    S['gain_shared4_vs_4']=1-S['kl_shared4']/S['kl_4']
    for tag in ('4','8'):
        S['ratio_outside_mass_'+tag]=S['ratio_outside_'+tag]/S['ref_tokens']
        S['stop_abs_per_token_'+tag]=S['stop_abs_'+tag]/S['ref_tokens']
    for k,v in S.items():summary.append(dict(metric=k,**interval(v)))
    for a in (.25,.50,.75):
        kl=agg(-np.logaddexp(np.log(a)+col(refs,'llr_8'),np.log1p(-a)+col(refs,'llr_4')))
        upper=-np.logaddexp(np.log(a)-S['kl_8'],np.log1p(-a)-S['kl_4'])
        time=a*S['time_8']+(1-a)*S['time_4']
        accuracy=a*S['pass_8']+(1-a)*S['pass_4']
        speed=S['time_steve']/time
        for metric,v in [('seconds',time),('speed_vs_steve',speed),('KL_MC',kl),('KL_bound_plugin',upper),
                         ('KL_MC_minus_steve',kl-S['kl_steve']),('KL_bound_minus_steve',upper-S['kl_steve']),
                         ('pass',accuracy),('pass_minus_steve',accuracy-S['pass_steve'])]:
            out.append(dict(int8_fraction=a,metric=metric,**interval(v)))
    write(folder/'routing.csv',out)
    write(folder/'decomposition.csv',summary)
    print('Divergence',[(k,round(v[0],5)) for k,v in S.items() if k.startswith(('kl_','gain_'))])
    for x in out:
        if x['metric'] in ('speed_vs_steve','KL_MC','KL_bound_plugin','pass_minus_steve'):
            print(x['int8_fraction'],x['metric'],*[round(x[k],5) for k in ('estimate','low','high')])
if __name__=='__main__':run(Path(sys.argv[1]))
