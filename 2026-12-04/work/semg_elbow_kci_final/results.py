"""Final participant metrics, staged CPU timings, and six-family comparison tables."""
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import pandas as pd

from pipeline import (CACHE, CANDIDATES, FS, HOP, LEGACY, ORIGINAL, OUT, RAW, ROOT,
                      atomic_json, extract_wave, filter_segment, init, model_load, read_records,
                      represent, samples, seg_features, torch)

VAL = ROOT / "outputs/semg_elbow_validation"
METRICS = ["mae", "rmse", "r2", "pearson", "within5", "within10", "within15", "within20"]


def score(group):
    target = group.angle_deg.to_numpy()
    pred = group.predicted_deg.to_numpy()
    error = np.abs(target - pred)
    variance = np.square(target - target.mean()).sum()
    correlation = np.corrcoef(target, pred)[0, 1] if len(target)>1 and np.ptp(target)>0 and np.ptp(pred)>0 else np.nan
    return dict(rows=len(group), mae=error.mean(), rmse=np.sqrt(np.square(error).mean()),
                r2=1-np.square(error).sum()/variance if variance>0 else np.nan,
                pearson=correlation, **{f"within{t}":(error<=t).mean() for t in (5,10,15,20)})


def summarize(pred):
    scoped = pred[pred.within_scoring_range].copy()
    assert (scoped.angle_deg.between(0,90)).all()
    assert not pred.duplicated(["record","end_sample","seed"]).any()
    scoped["angle_band"] = pd.cut(scoped.angle_deg,[0,30,60,90],right=True,include_lowest=True,
                                  labels=["0–30","30–60","60–90"])
    seed_rows = []
    for category,groups in [
        ("overall",[("all",scoped)]),
        ("load_g",scoped.groupby("load_g",observed=True)),
        ("angle_deg",scoped.groupby("angle_band",observed=True))]:
        for label, group in groups:
            for (participant,seed), part in group.groupby(["participant","seed"]):
                seed_rows.append({"category":category, "level":str(label), "participant":participant,
                                  "seed":seed,**score(part)})
    each = pd.DataFrame(seed_rows)
    by_subject = each.groupby(["category","level","participant"],as_index=False)[["rows",*METRICS]].mean()
    by_subject.to_csv(OUT/"final_per_participant.csv",index=False)
    each.to_csv(OUT/"final_per_seed.csv",index=False)
    rng = np.random.default_rng(791)
    rows=[]
    for (category,level),group in by_subject.groupby(["category","level"]):
        for metric in METRICS:
            vals=group[metric].dropna().to_numpy()
            if not len(vals):
                continue
            boot=vals[rng.integers(len(vals),size=(10000,len(vals)))].mean(axis=1)
            low,high=np.quantile(boot,[.025,.975])
            rows.append(dict(category=category,level=level,metric=metric,subjects=len(vals),
                             rows_per_seed=int(group.rows.sum()),mean=vals.mean(),
                             sd=vals.std(ddof=1) if len(vals)>1 else np.nan,ci_low=low,ci_high=high))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"final_metrics.csv",index=False)
    return result


def timing(selections):
    init()
    records=read_records(RAW,LEGACY)
    index=np.load(CACHE/"scheduled_index.npy")
    specs={c.key:c for c in CANDIDATES}
    stages=("preprocess","feature","normalization","forward","total")
    results=[]
    with torch.inference_mode():
        for row in selections.itertuples(index=False):
            c=specs[row.candidate]
            x=np.load(CACHE/(c.key+".npy"),mmap_mode="r")
            model,mu,sd,_,_=model_load(c,index,x,row.fold,42)
            model.eval()
            record=next(r for r in records if r.person not in (row.fold,row.validation_subject))
            ends=np.arange(FS*4,min(len(record.emg),FS*30),55)
            assert len(ends)>50
            waves=extract_wave(record,ends,samples(c.ms))
            for j in range(290):
                wave=waves[j%len(waves):j%len(waves)+1]
                t0=perf_counter_ns()
                filtered=filter_segment(wave,"band20")
                t1=perf_counter_ns()
                features=represent(filtered,c.repr,c.ms,HOP,c.lags,seg_features)
                t2=perf_counter_ns()
                tensor=torch.from_numpy((features-mu)/sd)
                t3=perf_counter_ns()
                output=model(tensor)
                t4=perf_counter_ns()
                if j>=50:
                    results.append(dict(fold=row.fold,candidate=c.key,iteration=j-50,
                                        **dict(zip(stages,np.array([t1-t0,t2-t1,t3-t2,t4-t3,t4-t0])/1e6))))
            assert torch.isfinite(output).all()
    raw=pd.DataFrame(results)
    raw.to_csv(OUT/"final_timing_trials.csv",index=False)
    summary=[]
    for name, subset in [("all_folds",raw),*list(raw.groupby("candidate"))]:
        for stage in stages:
            z=subset[stage]
            summary.append(dict(candidate=name,stage=stage,measurements=len(z),mean_ms=z.mean(),
                                p50_ms=z.quantile(.50),p95_ms=z.quantile(.95),p99_ms=z.quantile(.99)))
    result=pd.DataFrame(summary)
    result.to_csv(OUT/"final_timing_summary.csv",index=False)
    previous=json.loads((ORIGINAL/"cost_environment.json").read_text(encoding="utf-8"))
    atomic_json(OUT/"final_timing_environment.json",dict(platform=platform.platform(),
                processor=platform.processor(),cpu_only=True,pytorch=torch.__version__,
                python=platform.python_version(),batch=1,threads=1,warmups_per_fold=50,
                timed_trials_per_fold=240,clock="perf_counter_ns",scope="ready raw in-memory buffer",
                timing_seed=42,previous_workstation=previous))
    return result


def comparisons():
    columns=["family","ms","parameters","mae","rmse","r2","within10","within15","feature_median_ms",
             "forward_median_ms","processing_median_ms"]
    raw=pd.read_csv(ORIGINAL/"tables/summary.csv")
    full=raw.query("stage == 'cross' and split == 'loso' and breakdown == 'overall'").copy()
    assert len(full)==72
    full.to_csv(OUT/"factorial_72_cells.csv",index=False)
    fixed=full[full.ms==800][columns].copy().sort_values("family")
    fixed.insert(0,"comparison","fixed_width")
    b=pd.read_csv(VAL/"controlled_summary.csv").query("study == 'budget' and ms == 800 and budget == 10000")
    cost=pd.read_csv(VAL/"controlled_cpu_timings.csv")
    matched=b.merge(cost[["name","features_p50_ms","forward_p50_ms","total_p50_ms"]],on="name",validate="one_to_one")
    matched=matched.rename(columns=dict(count="parameters",features_p50_ms="feature_median_ms",
                                       forward_p50_ms="forward_median_ms",total_p50_ms="processing_median_ms"))
    matched=matched[columns].sort_values("family")
    matched.insert(0,"comparison","matched_approximately_10000")
    assert len(fixed)==len(matched)==6
    pd.concat([fixed,matched]).to_csv(OUT/"six_model_comparison.csv",index=False)


def main():
    comparisons()
    pred=pd.read_csv(OUT/"final_predictions.csv")
    selections=pd.read_csv(OUT/"nested_selections.csv")
    metrics=summarize(pred)
    costs=timing(selections)
    whole=metrics.query("category=='overall'").set_index("metric")
    t=costs.query("candidate=='all_folds'").set_index("stage")
    atomic_json(OUT/"final_results.json",dict(scoped_unique_endpoints=int(pred.within_scoring_range.sum()/3),
        all_unique_endpoints=int(len(pred)/3),subjects=10,records=int(pred.record.nunique()),hop_ms=100,
        signal_reference_clock_hz=FS,metrics=whole.to_dict(orient="index"),
        stages=t.to_dict(orient="index"),selection=selections.to_dict(orient="records")))


if __name__=="__main__":
    main()
