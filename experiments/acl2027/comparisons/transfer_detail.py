"""Post-hoc paired output and elapsed-time accounting. Pure Python, no model execution."""
from pathlib import Path
from itertools import combinations
import csv, sys

def write(path, data):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0].keys()))
        w.writeheader()
        w.writerows(data)

def details(base,dest):
    dest.mkdir(exist_ok=True,parents=True)
    with (base/'output_groups.csv').open() as f:
        groups={r['prompt']:r for r in csv.DictReader(f)}
    data={k:[] for k in ['eagle','hier','early','relaxed','exact','eagle4']}
    with (base/'per_prompt.csv').open() as f:
        for x in csv.DictReader(f):
            arm=x['method']
            data[arm].append(dict(prompt_id=x['prompt'], dataset=x['task'], seconds=float(x['seconds']),
                                  checks=int(x['checks']), n=int(x['tokens']), group=groups[x['prompt']][arm]))
    items=[]
    for ref,arm in combinations(data,2):
        pairs=list(zip(data[ref],data[arm],strict=True))
        assert len(pairs)==464 and all(x['prompt_id']==y['prompt_id'] for x,y in pairs)
        for ds in ('all','graded','gsm8k','humaneval','mbpp','chat'):
            p=[(x,y) for x,y in pairs if ds=='all' or x['dataset']==ds or ds=='graded' and x['dataset']!='chat']
            same=[(x,y) for x,y in p if x['group']==y['group']]
            a=sum(x['seconds'] for x,y in p)
            b=sum(y['seconds'] for x,y in p)
            items.append(dict(baseline=ref,method=arm,task=ds,n=len(p),same_tokens=len(same),
                method_faster=sum(y['seconds']<x['seconds'] for x,y in p),baseline_seconds=a,method_seconds=b,
                seconds_saved=a-b,completion_speedup=a/b,
                baseline_tokens=sum(x['n'] for x,y in p),method_tokens=sum(y['n'] for x,y in p),
                baseline_checks=sum(x['checks'] for x,y in p),method_checks=sum(y['checks'] for x,y in p)))
    write(dest/'task_accounting.csv',items)
    for r in items:
        if r['baseline']=='eagle' and r['task'] in ('all','chat','graded'):
            print(r['method'],r['task'],r['n'],'identical',r['same_tokens'],'wins',r['method_faster'],'saved',round(r['seconds_saved'],3),'speed',round(r['completion_speedup'],3))
if __name__=='__main__':
    details(Path(sys.argv[1]) if len(sys.argv)>1 else Path('analysis/e'),Path(sys.argv[2]) if len(sys.argv)>2 else Path('replication/e'))
