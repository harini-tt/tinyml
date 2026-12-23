"""CPU rerun from the analysis folder. Requires numpy and the local report and routing modules."""
from pathlib import Path
import csv, sys, numpy as np
from report import summarize
import routing
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('analysis')
dst=Path(sys.argv[2]) if len(sys.argv)>2 else Path('replication')
assert src.resolve()!=dst.resolve()
def compare(mode,filename):
    a,b=[list(csv.DictReader((p/mode/filename).open())) for p in (src,dst)]
    assert len(a)==len(b)
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        assert x.keys()==y.keys()
        for k in x:
            if x[k]==y[k]:continue
            assert np.isclose(float(x[k]),float(y[k]),rtol=1e-10,atol=1e-12),(i,k,x[k],y[k])
    print(mode,filename,len(a),'OK')
for mode in ('v','d','e'):
    path=src/mode/'per_prompt.csv'
    if not path.exists():continue
    rows=list(csv.DictReader(path.open()))
    for x in rows:x['seed']=int(x['seed'])
    arms=list(dict.fromkeys(x['method'] for x in rows))
    summarize(rows,arms,dst/mode)
    for fn in ['aggregate.csv','paired.csv']:compare(mode,fn)
    if mode=='v':
        (dst/mode/'trajectory.csv').write_bytes((src/mode/'trajectory.csv').read_bytes())
        routing.run(dst/mode)
        for fn in ['routing.csv','decomposition.csv']:compare(mode,fn)

if (src/'e/task_accounting.csv').exists():
    import transfer_detail
    transfer_detail.details(src/'e',dst/'e')
    compare('e','task_accounting.csv')
if (src/'d/gates.csv').exists():
    import gate_audit
    gate_audit.run(src/'d')
