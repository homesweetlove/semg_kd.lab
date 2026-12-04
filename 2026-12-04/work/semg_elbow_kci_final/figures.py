"""Publication figures from validated tables and participant predictions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/semg_elbow_kci_final"
VAL=ROOT/"outputs/semg_elbow_validation"
FIG=OUT/"figures"
FIG.mkdir(exist_ok=True)
CELL=pd.read_csv(OUT/"factorial_72_cells.csv")
FAMILIES=["mlp","cnn1d","lstm","gru","tcn","transformer"]
LABELS=dict(zip(FAMILIES,["MLP","1D CNN","LSTM","GRU","TCN","Transformer"]))
COLORS=dict(zip(FAMILIES,["#174676","#934d21","#2a7767","#744f88","#b43c64","#617581"]))
MARKERS=dict(zip(FAMILIES,["o","s","^","D","v","P"]))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelcolor":"#25313c","axes.titlepad":10,
                     "pdf.fonttype":42,"svg.fonttype":"path","figure.dpi":160,"savefig.facecolor":"white"})


def footer(fig,text):
    fig.text(.10,.027,text,fontsize=7.5,color="#42515e",va="bottom")


def linepanel(metric,ylabel,title):
    fig,ax=plt.subplots(figsize=(7.15,3.9))
    factor=100 if metric=="within10" else 1
    for name in FAMILIES:
        data=CELL[CELL.family==name].sort_values("ms")
        ax.plot(data.ms,factor*data[metric],marker=MARKERS[name],markersize=3.4,color=COLORS[name],label=LABELS[name])
        ax.fill_between(data.ms,factor*data[metric+"_ci_low"],factor*data[metric+"_ci_high"],color=COLORS[name],alpha=.09)
    ax.set(xscale="log",xticks=[100,150,250,400,600,800,1000,1500,2000],xlabel="Tested signal history (ms)",
           ylabel=ylabel,title=title)
    ax.set_xticklabels([100,150,250,400,600,800,1000,1500,2000])
    ax.grid(axis="y",alpha=.20)
    ax.legend(ncol=3,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.115,right=.97,bottom=.20,top=.88)
    footer(fig,"10 held-out participants, 3 seeds averaged within participant. Bands: conditional 95% bootstrap intervals.")
    return fig


def flow():
    fig,ax=plt.subplots(figsize=(7.15,2.8))
    ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    labels=["2-channel sEMG\n60 independent records","100 ms clock\nPast-only raw buffer",
            "Causal filter\nFeature extraction","Training-fold scaling\nScalar angle estimate"]
    for i,label in enumerate(labels):
        x=.015+i*.248
        ax.add_patch(FancyBboxPatch((x,.52),.227,.25,boxstyle="round,pad=.003,rounding_size=.017",
                                   facecolor="#edf3f8",edgecolor="#3c6987"))
        ax.text(x+.1135,.645,label,ha="center",va="center",fontsize=8)
        if i<3: ax.annotate("",(x+.247,.645),(x+.229,.645),arrowprops=dict(arrowstyle="->",lw=1))
    ax.annotate("",(.874,.38),(.874,.51),arrowprops=dict(arrowstyle="->",lw=1))
    ax.text(.864,.29,"Score at endpoints in 0–90° using reference angle",ha="right",fontsize=8.5,color="#934d21")
    ax.set_title("Signal processing and scoring")
    footer(fig,"Nominal sampling 1,024 Hz. Reference angles enter supervised training and scoring after signal input generation.")
    return fig


def roster():
    fig,ax=plt.subplots(figsize=(6.6,3.8))
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    a=np.zeros((10,10))
    for i in range(10): a[i,i]=2; a[i,(i+1)%10]=1
    colors=["#e2eaf0","#5a8d80","#d09b68"]
    ax.pcolormesh(np.arange(11)-.5,np.arange(11)-.5,a,cmap=ListedColormap(colors),vmin=0,vmax=2)
    ax.invert_yaxis()
    ax.set(xticks=range(10),xticklabels=range(1,11),yticks=range(10),yticklabels=range(1,11),
           xlabel="Participant",ylabel="Outer fold",title="Participant-disjoint model selection and testing")
    ax.legend(handles=[Patch(color=c,label=s) for c,s in zip(colors,["Train / fit scaling","Validate / select","Test / score"])],
              bbox_to_anchor=(.5,-.23),loc="upper center",ncol=3,frameon=False)
    fig.subplots_adjust(left=.12,right=.97,bottom=.28,top=.88)
    footer(fig,"The outer test participant is held out from scaling, training, early stopping and configuration selection.")
    return fig


def thresholds():
    a=pd.read_csv(VAL/"threshold_sensitivity.csv").query("metric=='within10' and criterion=='participant_mean'")
    a=a[a.target.isin([.7,.75,.8])]
    fig,ax=plt.subplots(figsize=(7.15,3.5))
    for j,f in enumerate(FAMILIES):
        for i,t in enumerate([.7,.75,.8]):
            row=a[(a.model==f)&(a.target==t)].iloc[0]
            y=j+(i-1)*.18
            x=row.first_tested_ms
            if np.isfinite(x):
                ax.hlines(y,row.min_conditional_95_lo_ms,row.min_conditional_95_hi_ms,color=COLORS[f],alpha=.55)
                ax.scatter(x,y,marker=["o","s","^"][i],color=COLORS[f],s=30)
            else:
                ax.text(1950,y,"×",color=COLORS[f],va="center",ha="center",fontsize=10)
    ax.set(xlim=(65,2040),yticks=range(6),yticklabels=[LABELS[f] for f in FAMILIES],
           xlabel="First tested signal history (ms)",title="Tested lengths meeting 10° error coverage targets")
    ax.invert_yaxis()
    for m,t in [("o","70%"),("s","75%"),("^","80%")]: ax.scatter([],[],color="#333333",marker=m,label=t)
    ax.legend(frameon=False,loc="upper center",ncol=3)
    fig.subplots_adjust(left=.17,right=.97,bottom=.21,top=.87)
    footer(fig,"× at right: target not attained. Bars: 95% bootstrap conditional on attaining target; n = 10.")
    return fig


def interaction():
    from matplotlib.colors import TwoSlopeNorm
    fig,ax=plt.subplots(figsize=(7.15,3.15))
    y=CELL.pivot(index="family",columns="ms",values="rmse").reindex(FAMILIES)
    z=y.to_numpy()
    r=z-z.mean(0)-z.mean(1,keepdims=True)+z.mean()
    s=np.max(abs(r))
    q=ax.pcolormesh(np.arange(r.shape[1]+1)-.5,np.arange(7)-.5,r,cmap="RdBu_r",
                    norm=TwoSlopeNorm(vmin=-s,vcenter=0,vmax=s))
    ax.invert_yaxis()
    ax.set(xticks=np.arange(r.shape[1]),xticklabels=y.columns,yticks=range(6),
           yticklabels=[LABELS[f] for f in FAMILIES],xlabel="Signal history (ms)",title="Architecture × signal history interaction")
    cbar=fig.colorbar(q,ax=ax,label="RMSE interaction residual (°)",shrink=.9)
    cbar.solids.set_rasterized(False)
    fig.subplots_adjust(left=.17,right=.97,bottom=.24,top=.87)
    footer(fig,"10 participants. RMS across cells 0.475° [0.383, 0.610]; 2 of 1,024 sign configurations.")
    return fig


def budget():
    b=pd.read_csv(VAL/"controlled_summary.csv").query("study=='budget' and budget==10000")
    fig,ax=plt.subplots(figsize=(7.15,3.55))
    for j,f in enumerate(FAMILIES):
        z=b[b.family==f].sort_values("ms")
        x=np.arange(3)+(j-2.5)*.032
        error=[z.rmse-z.rmse_ci_low,z.rmse_ci_high-z.rmse]
        ax.errorbar(x,z.rmse,yerr=error,color=COLORS[f],marker=MARKERS[f],ms=3.5,capsize=2,lw=1.1,label=LABELS[f])
    ax.set(xticks=range(3),xticklabels=[400,800,1500],xlabel="Signal history (ms)",ylabel="RMSE (°)",
           title="Accuracy under an approximately 10,000-parameter budget")
    ax.grid(axis="y",alpha=.20)
    ax.legend(ncol=3,frameon=False,fontsize=7.7)
    fig.subplots_adjust(left=.12,right=.97,bottom=.21,top=.87)
    footer(fig,"10 participants, 2 seeds; 2,048 training rows/fold, ≤12 epochs. Bars: conditional 95% bootstrap intervals.")
    return fig


def pareto():
    fig,ax=plt.subplots(figsize=(7.15,3.7))
    x,y=CELL.processing_median_ms,CELL.rmse
    front=~np.array([((x<=a)&(y<=b)&((x<a)|(y<b))).any() for a,b in zip(x,y)])
    for f in FAMILIES:
        d=CELL[CELL.family==f]
        ax.scatter(d.processing_median_ms,d.rmse,color=COLORS[f],marker=MARKERS[f],s=19,alpha=.7,label=LABELS[f])
    d=CELL.loc[front].sort_values("processing_median_ms")
    ax.plot(d.processing_median_ms,d.rmse,color="#222222",alpha=.67,lw=1)
    ax.errorbar(d.processing_median_ms,d.rmse,yerr=[d.rmse-d.rmse_ci_low,d.rmse_ci_high-d.rmse],
                fmt="none",color="#222222",alpha=.6,capsize=2)
    ax.set(xlabel="Total CPU processing median (ms)",ylabel="RMSE (°)",title="Accuracy and CPU time in the fixed-width comparison")
    ax.legend(ncol=2,frameon=False,fontsize=7.5)
    ax.grid(axis="y",alpha=.2)
    fig.subplots_adjust(left=.12,right=.97,bottom=.21,top=.87)
    footer(fig,"72 cells; Pareto line uses point estimates. Error bars on Pareto points: participant bootstrap 95% intervals.")
    return fig


def participants():
    d=pd.read_csv(OUT/"final_per_seed.csv").query("category=='overall'")
    fig,axes=plt.subplots(1,2,figsize=(7.15,3.6))
    rng=np.random.default_rng(61)
    for ax,metric,label in zip(axes,["rmse","within10"],["RMSE (°)","Within 10° (%)"]):
        scale=100 if metric=="within10" else 1
        for p,part in d.groupby("participant"):
            v=part[metric]*scale
            ax.scatter(np.repeat(p,3)+rng.uniform(-.13,.13,3),v,s=13,color="#78899b")
            ax.scatter(p,v.mean(),s=28,marker="D",color="#174676",zorder=3)
        ax.axhline(d.groupby("participant")[metric].mean().mean()*scale,color="#ac7957",ls="--",lw=1)
        ax.set(xticks=range(1,11),xlabel="Held-out participant",ylabel=label)
        ax.grid(axis="y",alpha=.18)
    fig.suptitle("Outer-fold accuracy of the internally selected MLP")
    fig.subplots_adjust(left=.105,right=.97,bottom=.22,top=.84,wspace=.38)
    footer(fig,"Dots: individual seeds. Diamonds: seed means. Dashed line: overall participant macro mean; n = 10.")
    return fig


def leakage():
    d=pd.read_csv(VAL/"controlled_summary.csv").set_index("name")
    names=["legacy_delta_angle_selected_history","legacy_delta_continuous_filter","legacy_delta"]
    v=d.loc[names]
    fig,ax=plt.subplots(figsize=(7.15,3.2))
    ax.barh(range(3),v.rmse,color=["#bd8057","#628994","#2c6479"],height=.48)
    ax.errorbar(v.rmse,range(3),xerr=[v.rmse-v.rmse_ci_low,v.rmse_ci_high-v.rmse],
                fmt="none",color="#293340",capsize=3)
    ax.set(yticks=range(3),yticklabels=["Angle-selected + continuous","Clock-selected + continuous","Clock-selected + buffer reset"],
           xlabel="RMSE (°)",title="Historical window selection and filter-state controls")
    ax.invert_yaxis()
    fig.subplots_adjust(left=.32,right=.97,bottom=.25,top=.84)
    footer(fig,"10 participants, 2 seeds. Bars: conditional 95% intervals. Angle-selected condition is an oracle diagnostic.")
    return fig


jobs=[("01_processing_flow",flow),("02_loso",roster),
      ("03_rmse_by_history",lambda:linepanel("rmse","RMSE (°)","Estimation error by signal history")),
      ("04_coverage_by_history",lambda:linepanel("within10","Within 10° (%)","Error coverage by signal history")),
      ("05_minimum_tested_history",thresholds),("06_interaction",interaction),("07_parameter_budget",budget),
      ("08_pareto",pareto),("09_final_participants",participants),("10_leakage_controls",leakage)]
with PdfPages(FIG/"KCI_FIGURES_01–10.pdf") as bundle:
    for name,make in jobs:
        chart=make()
        for extension in ("pdf","svg","png"):
            chart.savefig(FIG/f"{name}.{extension}",dpi=220)
        bundle.savefig(chart)
        plt.close(chart)
