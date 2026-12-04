"""Publication figures for the targeted validation, exports vector PDF."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from design import OUT, FAMILIES

COLORS=("#222222","#0072B2","#D55E00","#009E73","#CC79A7","#8C5B00")
LABELS=dict(zip(FAMILIES,("MLP","1D CNN","LSTM","GRU","TCN","Transformer")))

def save(fig,name):
    fig.savefig(OUT/"figures"/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(OUT/"figures"/f"{name}.png",bbox_inches="tight",dpi=190)
    plt.close(fig)

def main():
    (OUT/"figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"pdf.fonttype":42,
                         "font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    d=pd.read_csv(OUT/"controlled_summary.csv")
    p=pd.read_csv(OUT/"paired_controls.csv")
    l=pd.read_csv(OUT/"interaction_leave_one_subject_out.csv")
    stat=json.loads((OUT/"interaction_audit.json").read_text())
    fig,ax=plt.subplots(figsize=(6.7,3.3),layout="constrained")
    ax.axhline(stat["all_6"]["effect_deg"],linestyle="--",linewidth=1,c="#666666",label="전체 피험자")
    ax.scatter(l.subject,l.effect_deg,c="#0072B2",marker="o")
    ax.set(xticks=l.subject,xlabel="제외한 피험자",ylabel="상호작용 RMS (°)")
    ax.legend(frameon=False)
    save(fig,"01_participant_influence")

    checks=pd.read_csv(OUT/"threshold_cell_checks.csv").query("metric == 'within10' and target == .75")
    fig,ax=plt.subplots(figsize=(8.2,3.4),layout="constrained")
    tab=checks.pivot(index="model",columns="ms",values="subjects_meeting").reindex(FAMILIES)
    fig.colorbar(ax.imshow(tab,aspect="auto",vmin=0,vmax=10,cmap="Blues"),ax=ax,label="75% 목표 충족 피험자 수")
    ax.set_xticks(range(len(tab.columns)),tab.columns)
    ax.set_yticks(range(len(tab.index)),[LABELS[i] for i in tab.index])
    ax.set_xlabel("전체 참조 신호 길이 (ms)")
    for i in range(len(tab.index)):
        for j in range(len(tab.columns)):
            value=tab.iat[i,j]
            ax.text(j,i,str(value),ha="center",va="center",color="white" if value>=7 else "#223344",fontsize=7)
    save(fig,"02_threshold_by_subject")

    b=d.query("study == 'budget'")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for f,c,mark in zip(FAMILIES,COLORS,("o","s","^","v","D","P")):
        x=b[(b.family==f)&(b.ms==800)].sort_values("count")
        axes[0].plot(x["count"],x.rmse,marker=mark,color=c,label=LABELS[f])
        q=b[(b.family==f)&(b.budget==10000)].sort_values("ms")
        axes[1].plot(q.ms,q.within10*100,marker=mark,color=c,label=LABELS[f])
    axes[0].set(xscale="log",xlabel="실제 학습 가능 파라미터 개수",ylabel="800 ms 조건의 RMSE (°)")
    axes[1].set(xlabel="전체 참조 신호 길이 (ms)",ylabel="10° 이내 (%)",xticks=[400,800,1500])
    axes[1].axhline(75,c="#777777",linestyle=":",linewidth=.8)
    axes[0].legend(frameon=False,ncol=2,fontsize=7)
    save(fig,"03_parameter_budget")

    f=p[p.contrast.isin(["feature_family_small_800","feature_family_large_800","size_block","size_legacy",
                         "context_full_length","context_concat","context_joint","fit_recipe","retrospective_legacy_selector"])]
    title={"feature_family_small_800":"작은 예산의 특징군 변경","feature_family_large_800":"큰 예산의 특징군 변경",
           "size_block":"블록 특징의 모델 확대","size_legacy":"129개 특징의 모델 확대",
           "context_full_length":"전체창 대비 특징차","context_concat":"단순 연결 대비 특징차",
           "context_joint":"과거 원값까지 추가","fit_recipe":"이전 학습 설정 묶음",
           "retrospective_legacy_selector":"정답 기반 과거 창 선택"}
    fig,ax=plt.subplots(figsize=(7.7,4.1),layout="constrained")
    loc=np.arange(len(f))
    ax.axvline(0,linestyle=":",color="#444444",linewidth=.8)
    ax.errorbar(f.delta_rmse_deg,loc,xerr=np.vstack((f.delta_rmse_deg-f.ci_low,f.ci_high-f.delta_rmse_deg)),
                fmt="o",c="#0072B2",capsize=3,ms=4)
    ax.set(yticks=loc,yticklabels=[title[k] for k in f.contrast],xlabel="대응 RMSE 차이 (°)")
    ax.invert_yaxis()
    save(fig,"04_feature_controls")

    c=d.query("study == 'cnn'")
    fig,ax=plt.subplots(figsize=(6.6,3.9),layout="constrained")
    title={"original":"기존 구조","late_mean":"최근 블록 풀링","dilated":"팽창 합성곱","causal_padding":"왼쪽 패딩"}
    for (mode,g),color in zip(c.groupby("mode"),COLORS):
        g=g.sort_values("ms")
        ax.plot(g.ms,g.rmse,color=color,marker="o",label=title[mode])
    ax.set(xticks=[500,2000],xlabel="전체 참조 신호 길이 (ms)",ylabel="RMSE (°)")
    ax.legend(frameon=False,ncol=2)
    save(fig,"05_cnn_temporal_controls")

    r=d.query("study == 'ruelas'").set_index("name")
    title={"band20":"20–450 Hz","band15":"15–350 Hz","notch_band15":"노치 + 15–350 Hz",
           "tkeo_band15":"TKEO + 15–350 Hz","notch_tkeo_band15":"노치 → TKEO → 대역통과",
           "notch_band15_tkeo":"노치 → 대역통과 → TKEO","offline_zero_phase":"버퍼 내 영위상 처리",
           "robust_normalization":"중앙값·IQR 정규화","target_minus40":"학습 정답 40 ms 앞당김",
           "target_plus40":"학습 정답 40 ms 늦춤"}
    r=r.reindex(title)
    fig,ax=plt.subplots(figsize=(8.4,4.5),layout="constrained")
    loc=np.arange(len(r))
    ax.errorbar(r.rmse,loc,xerr=np.vstack((r.rmse-r.rmse_ci_low,r.rmse_ci_high-r.rmse)),fmt="o",
                c="#0072B2",capsize=3,ms=4)
    ax.set(yticks=loc,yticklabels=list(title.values()),xlabel="RMSE (°)")
    ax.invert_yaxis()
    save(fig,"06_ruelas_processing")

if __name__=="__main__":
    main()

