"""Run four benchmarks with same-device controls and explicit validation gates."""
from pathlib import Path
import argparse,json
from . import suite
from .panels import read
SEEDS=[17,43,109]

def plan(a):
    smoke=a.stage.endswith('smoke')
    pilot=a.stage.endswith('pilot')
    def arm(name,key,temp,*extra):
        cmd=['--out',a.root/name,'--panel','smoke' if smoke else 'standard','--arm',key,
             '--temp',temp,'--seed',a.seed,'--inputs',a.inputs,*extra]
        if pilot:cmd+=['--ids','experiments/acl2027/compare_ids.json']
        if a.parts and not (smoke or pilot):cmd+=['--parts',a.parts]
        return name,list(map(str,cmd))
    if a.stage.startswith('v'):
        ref=a.root/'bf16'/'records.jsonl' if smoke else a.inputs/f'ref{a.seed}.jsonl'
        rows=[arm('int8','replica_dflash',1,'--stock','--int8-final'),
              arm('int4','replica_dflash',1,'--stock'),arm('steve','hier_d1',1)]
        i=SEEDS.index(a.seed)
        rows=rows[i:]+rows[:i]
        if smoke:rows.append(arm('bf16','bf16',1))
        rows.append(arm('kl8','hier_d1',0,'--int8-final','--teacher',ref,'--kl','--native'))
        rows.append(arm('kl4','hier_d1',0,'--teacher',ref,'--kl','--native'))
        rows.append(arm('kls','hier_d1',0,'--teacher',ref,'--kl'))
        return rows
    if a.stage.startswith('d'):
        plans=[arm('dloop','direct_d0',0,'--loop-gate','-0.5'),
               arm('one','direct_d0',0,'--loop-gate','1'),
               arm('exact','hier_d0',0),arm('direct','direct_d0',0),
               arm('steve','hier_d1',0),arm('int8','replica_dflash',0,'--int8-final'),
               arm('int4','replica_dflash',0)]
        if smoke:
            plans.insert(0,arm('closed','direct_d0',0,'--loop-gate','0'))
            plans.insert(1,arm('forced','direct_d0',0,'--loop-gate','-1000'))
        return plans
    raise ValueError(a.stage)

def run():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=[v+s for v in 'vd' for s in ('smoke','pilot','full')])
    p.add_argument('--seed',type=int,choices=SEEDS,default=17)
    p.add_argument('--parts')
    p.add_argument('--only')
    p.add_argument('--dry',action='store_true')
    p.add_argument('--inputs',type=Path,default=Path('acl-inputs'))
    a=p.parse_args()
    a.root=Path('runs')/(a.stage+str(a.seed)+(('_'+a.parts.replace('/','_')) if a.parts and a.stage.endswith('full') else ''))
    if not a.dry:
        pre=json.loads(Path('runs/preflight.json').read_text())
        for label in (['int8','loop'] if a.stage[0]=='d' else ['int8']):
            assert json.loads(Path(f'runs/{label}.json').read_text())['code']==pre['code']
        for gate in ([] if a.stage.endswith('smoke') else ['smoke'] if a.stage.endswith('pilot') else ['smoke','pilot']):
            stage=a.stage[0]+gate
            g=json.loads((Path('runs')/(stage+str(a.seed))/'validated.json').read_text())
            assert g['complete'] and g['gpu']==pre['gpu'] and g['code']==pre['code'] and g['stage']==stage
    suite.main(a,planner=plan)
if __name__=='__main__':run()
