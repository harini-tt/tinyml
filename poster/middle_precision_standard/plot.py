"""Draw paper-configuration Standard results from a verified per-benchmark item 8 table."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
PAGE, HEIGHT = 6.75, 2.29
ORANGE = "#D55E00"
RC = {
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": .6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "xtick.direction": "out",
    "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": .6, "ytick.major.width": .6, "lines.markersize": 3.5,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
}
ORDER = ["gsm8k","humaneval","mbpp","chat","all"]
LABEL = ["GSM8K","HumanEval","MBPP","MT-Bench","All prompts"]
FORMATS = [("int4","INT4"),("nvfp4","NVFP4"),("int8","INT8"),("fp8","FP8")]


def draw(data, out):
    with (Path(data)/"table_middle_precision_standard.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r["format"], r["dataset"],int(r["delta"])):r for r in rows}
    if len(rows)!=40 or len(lookup)!=40:
        raise ValueError("All four precisions and both thresholds must cover every Standard benchmark")
    ends = [float(r[k]) for r in rows for k in ("wall_vs_matched_lo","wall_vs_matched_hi")]
    if not all(math.isfinite(x) and x>0 for x in ends):raise ValueError("Invalid interval")
    lo,hi=min(ends+[1.0]),max(ends+[1.0])
    margin=max(.03,.07*(hi-lo))
    path=Path(out);path.mkdir(parents=True,exist_ok=True)
    with plt.rc_context(RC):
        fig,axes=plt.subplots(1,len(FORMATS),sharey=True,sharex=True,figsize=(PAGE,HEIGHT))
        fig.subplots_adjust(left=.111,right=.984,bottom=.225,top=.735,wspace=.24)
        for index,(ax,(fmt,name)) in enumerate(zip(axes,FORMATS)):
            ax.axvline(1,c=".6",lw=.6,zorder=0)
            for j,ds in enumerate(ORDER):
                for delta in (0,1):
                    r=lookup[fmt,ds,delta];y=len(ORDER)-1-j+(.15 if not delta else -.15)
                    x=float(r["wall_vs_matched"]);left,right=float(r["wall_vs_matched_lo"]),float(r["wall_vs_matched_hi"])
                    ax.errorbar(x,y,xerr=[[x-left],[right-x]],fmt="o",color=ORANGE,
                                mfc="white" if delta else ORANGE,mec=ORANGE,mew=.75,
                                elinewidth=.8,capsize=1.5)
            ax.text(0,1.06,f"({chr(97+index)})  {name}",transform=ax.transAxes)
            ax.set_yticks(range(len(ORDER)),LABEL[::-1]);ax.tick_params(axis="y",length=2.5 if not index else 0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
        axes[0].set(xlim=(max(0.,lo-margin),hi+margin),ylim=(-.5,len(ORDER)-.5))
        fig.text(.545,.036,r"Completion speedup over DFlash at the same threshold ($\times$)",ha="center")
        handles=[Line2D([],[],ls="none",marker="o",color=ORANGE,mfc=face,mew=.75,label=lab)
                 for face,lab in [(ORANGE,r"Exact ($K=48$)"),("white",r"Relaxed ($\delta=1,\ K=64$)")]]
        fig.legend(handles=handles,ncol=2,loc="upper center",bbox_to_anchor=(.54,.988),handlelength=1)
        fig.savefig(path/"fig_middle_precision_standard.pdf",metadata={"CreationDate":None})
        fig.savefig(path/"fig_middle_precision_standard.png",dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=HERE/"data")
    cli.add_argument("--out",type=Path,default=HERE)
    a=cli.parse_args();draw(a.data,a.out)
