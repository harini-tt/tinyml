"""Regenerate the poster vector charts from the bundled result tables."""

from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FormatStrFormatter

root = Path(__file__).resolve().parent
(root / 'figures').mkdir(exist_ok=True)
orange, peach, blue, gray, ink, rule, burgundy = '#D55E00', '#E79C6D', '#0072B2', '#656269', '#272328', '#D9D2D4', '#78374F'
plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'text.color': ink,
    'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#A59EA3',
    'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.labelsize': 8.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'legend.frameon': False, 'pdf.fonttype': 42, 'lines.linewidth': 1.35,
    'lines.markersize': 4.2, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
})

def rows(name):
    with (root / 'data' / (name + '.csv')).open() as file:
        return list(csv.DictReader(file))

def values(data, key):
    return np.array([float(row[key]) for row in data])

def bounds(data, metric, low, high):
    val = values(data, metric)
    return val, [val-values(data, low), values(data, high)-val]

def frame(*, widths=(1, 1), height=2.15, sharey=False):
    return plt.subplots(1, len(widths), figsize=(6.75, height), width_ratios=widths, sharey=sharey)

def title(ax, label):
    ax.set_title(label, loc='left', pad=7)

def parity(ax, val=1, axis='y'):
    (ax.axhline if axis == 'y' else ax.axvline)(val, color=gray, lw=.75, ls=(0, (3, 2)), zorder=1.7)

def grid(ax, axis):
    ax.grid(axis=axis, color=rule, linewidth=.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=.6, pad=2)

def legend(fig, ax, count):
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, 1.015), ncol=count, handlelength=1.5)

def save(fig, name, *, top=1, bottom=0):
    fig.tight_layout(rect=(0,bottom,1,top), pad=.55, w_pad=1.1)
    fig.savefig(root / 'figures' / f'{name}.pdf', bbox_inches='tight', pad_inches=.035)
    plt.close(fig)

def note(ax, x, y, label, color=ink, **kw):
    ax.annotate(label, (x,y), xytext=kw.pop('offset', (0, 4)), textcoords='offset points',
                color=color, fontsize=7.8, ha=kw.pop('ha', 'center'), **kw)

std = {row['arm']:row for row in rows('table_standard_12arms')}
ood = {row['arm']:row for row in rows('table_ood_12arms')}

# Overall four-model figure. The table variant uses all per-benchmark rows.
data = rows('l40s_four_model_data')
models = ['Qwen3-4B', 'Qwen3-8B', 'Llama 3.1 8B', 'Gemma 4 12B']
fig, (ax, tx) = frame(widths=(1.08,1), sharey=True)
y = np.arange(len(models))
for policy, dy, fill, mark in (('Exact',-.13,peach,'s'),('Relaxed',.13,orange,'o')):
    pairs = [next(r for r in data if r['model']==m and r['policy']==policy and r['dataset']=='all') for m in models]
    speed, ci = bounds(pairs, 'speedup','ci_low','ci_high')
    ax.errorbar(speed,y+dy,xerr=ci,fmt=mark,color=fill,capsize=2,label=policy+' ($\\delta=1$)' if policy=='Relaxed' else policy)
    tok = values(pairs,'accepted_per_check')
    tx.barh(y+dy,tok,height=.21,color=fill)
    for j in range(len(y)):
        note(ax,speed[j]+ci[1][j],j+dy,f'{speed[j]:.2f}×',offset=(3,-2.6),ha='left')
        note(tx,tok[j],j+dy,f'{tok[j]:.1f}',offset=(3,-2.6),ha='left')
ax.set(yticks=y,yticklabels=models,xlim=(.80,2.16))
ax.invert_yaxis()
tx.set(xlim=(0,56),xticks=[0,10,20,30,40,50])
parity(ax, axis='x'); grid(ax,'x'); grid(tx,'x')
title(ax,'Completion-time speedup'); title(tx,'Accepted draft tokens / BF16 call')
legend(fig,ax,2)
save(fig,'readable-four-models', top=.86)

# Task accuracy changes relative to BF16, alongside matched-slack disagreement.
bench = [('GSM8K',std,'gsm8k'),('SVAMP',ood,'svamp'),('HumanEval',std,'humaneval'),('MBPP',std,'mbpp'),('BigCodeBench',ood,'bigcodebench')]
fig,(ax,nll)=frame(widths=(1.8,1))
ys=np.arange(6)
for dy, arm, label, color, mark in (
    (-.28,'direct_d0','DFlash exact','#60A6CC','s'),(-.14,'direct_d1','DFlash δ = 1',blue,'s'),
    (0,'hier_d0','Hierarchy exact',peach,'o'),(.14,'hier_d05','Hierarchy δ = 0.5','#AE592B','^'),
    (.28,'hier_d1','Hierarchy δ = 1',orange,'o')):
    changes=[float(table[arm][f'{key}_accuracy_pct'])-float(table['bf16'][f'{key}_accuracy_pct']) for _,table,key in bench]
    ax.scatter(changes+[np.mean(changes)],ys+dy,color=color,marker=mark,s=12,label=label)
parity(ax,0,'x'); grid(ax,'x')
ax.set(yticks=ys,yticklabels=[b[0] for b in bench]+['Mean'],xlim=(-7,5),xticks=[-6,-4,-2,0,2,4],xlabel='Difference from BF16 (percentage points)')
ax.invert_yaxis()
title(ax,'Task accuracy relative to BF16')
nll.barh([0,1],[.301,.155],color=[blue,orange],height=.42)
nll.set(yticks=[0,1],yticklabels=['DFlash','Hierarchy'],xlim=(0,.365),xticks=[0,.1,.2,.3],xlabel='Mean logit gap (nats)')
nll.invert_yaxis(); grid(nll,'x')
for x,y0 in ((.301,0),(.155,1)):
    note(nll,x,y0,f'{x:.3f}',offset=(4,-2.5),ha='left')
title(nll,'First disagreement at δ = 1')
legend(fig,ax,5); save(fig,'readable-quality',top=.85)

# Baseline tradeoff. Keep the high speed of the unchecked replica visible.
arms=[
    ('quantspec_g8','QuantSpec', '#008B6F'),('direct_stock_d0','Stock DFlash','#56B4E9'),
    ('direct_d0','Tuned DFlash, exact',blue),('direct_d1','Tuned DFlash, δ = 1',blue),
    ('hier_d0','Hierarchy, exact',peach),('hier_d05','Hierarchy, δ = 0.5','#AE592B'),
    ('hier_d1','Hierarchy, δ = 1',orange),('replica_dflash','4-bit final verifier','#B16B9E')]
fig,(ax,tt)=frame(widths=(1.12,1),height=2.3,sharey=True)
seq=[std[k] for k,_,_ in arms]; y=np.arange(len(arms))
speed, ci=bounds(seq,'speedup_vs_bf16','speedup_vs_bf16_ci_low','speedup_vs_bf16_ci_high')
colors=[c for _,_,c in arms]
ax.barh(y,speed,color=colors,height=.56,xerr=ci,error_kw={'elinewidth':.75,'ecolor':ink,'capsize':1.5})
tt.barh(y,values(seq,'mean_ttft_ms'),color=colors,height=.56)
ax.set(yticks=y,yticklabels=[label for _,label,_ in arms],xlim=(0,9))
ax.invert_yaxis(); tt.set(xlim=(0,150))
parity(ax,axis='x')
parity(tt,float(std['bf16']['mean_ttft_ms']),'x')
for a0 in (ax,tt): grid(a0,'x')
note(ax,6.42,6,'5.97×',orange,offset=(4,-2.5),ha='left')
title(ax,'Speedup vs. greedy BF16 (×)')
title(tt,'Time to first token (ms)')
save(fig,'readable-baselines')

# Slack. Put the measured matched-DFlash speedup on the axis used in the caption.
delta = rows('table_delta_sweep')
fig,(acc,sp,lenax)=frame(widths=(1,1,1),height=2.16)
for kind, label, color, mark in [('hier','Hierarchy',orange,'o'),('direct','DFlash',blue,'s')]:
    items=sorted((r for r in delta if r['kind']==kind and r['delta_label']!='ties'),key=lambda r:float(r['delta']))
    x=values(items,'delta')
    acc.plot(x,values(items,'acceptance_pct'),marker=mark,color=color,label=label)
    lenax.fill_between(x,values(items,'length_vs_bf16_lo'),values(items,'length_vs_bf16_hi'),color=color,alpha=.14,linewidth=0)
    lenax.plot(x,values(items,'length_vs_bf16'),marker=mark,color=color)
    if kind=='hier':
        speed,ci=bounds(items,'vs_direct','vs_direct_lo','vs_direct_hi')
        sp.errorbar(x,speed,yerr=ci,color=color,marker=mark,capsize=1.6,elinewidth=.8)
for a0 in (acc,sp,lenax):
    a0.set(xticks=[0,1,2,3],xlabel='Acceptance slack δ')
    grid(a0,'y')
parity(sp); parity(lenax); acc.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
acc.set(ylim=(10,105)); sp.set(ylim=(.72,2.1))
lenax.set(ylim=(.90,1.10),yticks=[.9,.95,1,1.05,1.1]); lenax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
title(acc,'Draft tokens accepted'); title(sp,'Speedup vs. matched DFlash'); title(lenax,'Output length / greedy BF16')
legend(fig,acc,2); save(fig,'readable-slack',top=.85)

# Buffer sweep. Preserve all three measures and all three hierarchy policies.
buf = rows('table_buffer_sweep')
fig,(keep,tok,sp)=frame(widths=(1,1,1),height=2.16)
for line,label,color,mark,style in (
    ('Exact','Exact',peach,'o','-'),
    ('Exact + risk cap','Exact + risk cap',burgundy,'s',':'),
    ('Lossy (δ=1.0)','Relaxed (δ = 1)',orange,'^','--')):
    data=sorted((r for r in buf if r['kind']=='hier' and r['line']==line),key=lambda r:int(r['buffer']))
    x=np.arange(len(data))
    keep.plot(x,values(data,'acceptance_pct'),color=color,marker=mark,ls=style,label=label)
    tok.plot(x,values(data,'tokens_per_check'),color=color,marker=mark,ls=style)
    speed,ci=bounds(data,'vs_direct','vs_direct_lo','vs_direct_hi')
    sp.errorbar(x,speed,yerr=ci,color=color,marker=mark,ls=style,capsize=1.4,elinewidth=.75)
parity(sp); keep.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
for a0 in (keep,tok,sp):
    a0.set(xticks=np.arange(len(data)),xticklabels=[r['buffer'] for r in data],xlabel='Buffer cap K (tokens)')
    grid(a0,'y')
title(keep,'Draft tokens accepted'); title(tok,'Tokens per BF16 pass'); title(sp,'Speedup vs. matched DFlash')
legend(fig,keep,3); save(fig,'readable-buffer',top=.85)

# Batch efficiency. Read exact paired intervals from the Standard section of HANDOFF.
batch={row['arm']:row for row in rows('table_bsz_standard')}
intervals={row['arm']:row for row in rows('batch_intervals')}
fig,(sp,tp)=frame(widths=(1,1),height=2.15)
xs=np.arange(4)
for pattern,color,mark,label in (
    ('r3_hier_w8_int4_d0',peach,'s','Hierarchy exact'),
    ('r4_hier_w8_int4_d05','#AE592B','^','Hierarchy δ = 0.5'),
    ('r4_hier_w8_int4_d1',orange,'o','Hierarchy δ = 1')):
    keys=[f'{pattern}_b{b}' for b in (1,2,4,8)]
    ys=np.array([float(batch[key]['speedup_vs_matched_direct']) for key in keys])
    paired=[intervals[key] for key in keys]
    lo=values(paired,'speedup_lo')
    hi=values(paired,'speedup_hi')
    sp.errorbar(xs,ys,yerr=[ys-lo,hi-ys],color=color,marker=mark,label=label,capsize=2,elinewidth=.8)
    tp.plot(xs,[float(batch[key]['tok_per_s']) for key in keys],color=color,marker=mark)
for tag,color,ls,label in (('direct_w8_int8_d1',blue,'--','DFlash δ = 1'),('bf16',gray,':','Greedy BF16')):
    tp.plot(xs,[float(batch[f'{tag}_b{b}']['tok_per_s']) for b in (1,2,4,8)],color=color,ls=ls,marker='s',label=label)
for a0 in (sp,tp):
    a0.set(xticks=xs,xticklabels=[1,2,4,8],xlabel='Batch size')
    grid(a0,'y')
sp.set(ylim=(.89,1.26)); parity(sp); tp.set(ylim=(0,580))
fig.legend(*[sum((list(a0.get_legend_handles_labels()[i]) for a0 in (sp,tp)),[]) for i in (0,1)],
           ncol=5,loc='upper center',bbox_to_anchor=(.5,1.02),handlelength=1.3,columnspacing=1.0)
title(sp,'Speedup vs. matched DFlash (×)'); title(tp,'Generation throughput (tokens/s)')
save(fig,'readable-batch',top=.86)

# Replica precision. The pooled comparison is the main result; retain per-task data in the companion CSV.
precision=rows('precision')
fig,ax=plt.subplots(figsize=(6.75,1.62))
y=np.arange(4)
for delta,dy,c,m,label in (('0',-.13,peach,'s','Exact (K = 48)'),('1',.13,orange,'o','Relaxed (δ = 1, K = 64)')):
    keys=['int4','nvfp4','int8','fp8']
    paired=[next(r for r in precision if r['dataset']=='all' and r['format']==key and r['delta']==delta) for key in keys]
    vals,ci=bounds(paired,'wall_vs_matched','wall_vs_matched_lo','wall_vs_matched_hi')
    ax.errorbar(vals,y+dy,xerr=ci,fmt=m,color=c,label=label,capsize=2.2)
    for j,val in enumerate(vals):
        note(ax,val+ci[1][j],j+dy,f'{val:.2f}×',offset=(5,-2.8),ha='left')
ax.axhspan(.64,1.36,color='#F7F1EE',zorder=-1)
ax.set(yticks=y,yticklabels=['INT4','NVFP4','INT8','FP8'],xlim=(.975,1.77),xlabel='Completion-time speedup vs. tuned DFlash at the same threshold')
ax.invert_yaxis(); grid(ax, 'x'); parity(ax,axis='x')
legend(fig,ax,2); save(fig,'readable-precision',top=.84)
