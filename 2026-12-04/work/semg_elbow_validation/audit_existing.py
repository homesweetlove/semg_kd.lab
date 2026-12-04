"""Independently audit previous held-out predictions and threshold sensitivity."""
import hashlib
from itertools import product
import json
import numpy as np
import pandas as pd
from design import BASE, OUT, FAMILIES, BASE_CACHE, CACHE
from data import LENGTHS

RATES=(.60,.65,.70,.75,.80,.85,.90)
GOALS={**{f"within{k}":RATES for k in (5,10,15,20)},"mae":(5,6,7,8,10),"rmse":(6,7,8,9,10)}
METRICS=list(GOALS)
RESAMPLE=6000

def errs(y,p):
    e=np.abs(p-y)
    return {"mae":e.mean(),"rmse":np.sqrt(np.mean(e**2)),**{f"within{k}":np.mean(e<=k) for k in (5,10,15,20)}}

def sign_flip(residual):
    n=len(residual)
    z=residual.reshape(n,-1)
    signs=np.asarray(list(product((-1,1),repeat=n)))
    observed=np.sum(z.sum(axis=0)**2)
    simulated=np.sum((signs@z)**2,axis=1)
    return {"people":n,"statistic":float(observed),"enumerated":len(signs),
            "p_exact_if_joint_sign_symmetry":float(np.mean(simulated>=observed-1e-10)),
            "effect_deg":float(np.sqrt(np.mean(z.mean(axis=0)**2)))}

def residualize(y):
    return y-y.mean(1,keepdims=True)-y.mean(2,keepdims=True)+y.mean((1,2),keepdims=True)

def matrix(people,metric):
    pivot=people.pivot(index="subject",columns=["model","ms"],values=metric)
    pivot=pivot.reindex(columns=pd.MultiIndex.from_product([FAMILIES,LENGTHS]))
    assert pivot.shape==(10,72) and not pivot.isna().any().any()
    return pivot.to_numpy().reshape(10,6,12)

def interval(a):
    return [float(x) for x in np.quantile(a,[.025,.975])]

def inference(people):
    y=matrix(people,"rmse")
    boot=np.random.default_rng(151).integers(0,10,size=(RESAMPLE,10))
    output={}
    for name,m in [("all_6",y),("excluding_cnn_posthoc",y[:,np.asarray(FAMILIES)!="cnn1d"]),
                   ("up_to_1000_posthoc",y[:,:,:10])]:
        r=residualize(m)
        row=sign_flip(r)
        norm=np.sqrt(np.mean(r[boot].mean(1)**2,axis=(1,2)))
        row["conditional_percentile_bootstrap_95ci_deg"]=interval(norm)
        output[name]=row
    r=residualize(y)
    avg=r.mean(0)
    influence=[]
    for i in range(len(r)):
        other=np.delete(r,i,axis=0)
        row=sign_flip(other)
        v=other.mean(0)
        a,b=r[i].ravel(),v.ravel()
        influence.append({"subject":i+1,**row,
                         "change_in_rms_effect_deg":row["effect_deg"]-output["all_6"]["effect_deg"],
                         "held_subject_pattern_concordance":float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))})
    pd.DataFrame(influence).to_csv(OUT/"interaction_leave_one_subject_out.csv",index=False)
    contrasts=[]
    for f,curve in zip(FAMILIES,y.transpose(1,0,2)):
        for first,last in [(100,400),(400,1000),(500,2000),(1000,2000)]:
            change=curve[:,LENGTHS.index(last)]-curve[:,LENGTHS.index(first)]
            lo,hi=interval(change[boot].mean(1))
            contrasts.append({"model":f,"from_ms":first,"to_ms":last,"mean_delta_rmse_deg":change.mean(),
                             "ci_low":lo,"ci_high":hi,"n_improved":int((change<0).sum())})
    pd.DataFrame(contrasts).to_csv(OUT/"model_length_contrasts.csv",index=False)
    output["design"]={"held_out_participants":10,"seed_replicates_averaged_inside_subject":3,
                      "fixed_test_grid":True,"conditional_on_fitted_loso_models":True}
    (OUT/"interaction_audit.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    return output

def first_cross(hit):
    a=np.asarray(LENGTHS)
    return np.where(hit.any(-1),a[hit.argmax(-1)],np.inf)

def finite_or_none(x):
    return float(x) if np.isfinite(x) else None

def sensitivity(people):
    rng=np.random.default_rng(157)
    boot=rng.integers(0,10,(RESAMPLE,10))
    rows=[]
    flags=[]
    for metric,goals in GOALS.items():
        y=matrix(people,metric)
        rate_metric=metric.startswith("within")
        for f,z in zip(FAMILIES,y.transpose(1,0,2)):
            for goal in goals:
                subject_hit=z>=goal if rate_metric else z<=goal
                means=z.mean(0)
                mean_hit=means>=goal if rate_metric else means<=goal
                criterion_ci=z[boot].mean(1)
                lo,hi=np.quantile(criterion_ci,[.025,.975],axis=0)
                rules={
                    "participant_mean":(mean_hit,criterion_ci>=goal if rate_metric else criterion_ci<=goal),
                    "majority_at_least_6_of_10":(subject_hit.sum(0)>=6,subject_hit[boot].sum(1)>=6),
                    "at_least_8_of_10":(subject_hit.sum(0)>=8,subject_hit[boot].sum(1)>=8),
                }
                for rule,(hit,bhit) in rules.items():
                    minimum=first_cross(hit); first=first_cross(bhit)
                    finite=first[np.isfinite(first)]
                    sustained=np.logical_and.accumulate(hit[::-1])[::-1]
                    after_failed=[m for m,valid in zip(LENGTHS,hit) if m>minimum and not valid]
                    picked=LENGTHS.index(int(minimum)) if np.isfinite(minimum) else None
                    rows.append({"model":f,"metric":metric,"target":goal,"criterion":rule,
                              "first_tested_ms":finite_or_none(minimum),
                              "first_sustained_tested_ms":finite_or_none(first_cross(sustained)),
                              "fails_later_ms":" ".join(map(str,after_failed)),
                              "bootstrap_attainment":len(finite)/len(first),
                              "min_conditional_95_lo_ms":np.quantile(finite,.025,method="nearest") if len(finite) else None,
                              "min_conditional_95_hi_ms":np.quantile(finite,.975,method="nearest") if len(finite) else None,
                              "min_unconditional_95_lo_ms":finite_or_none(np.quantile(first,.025,method="nearest")),
                              "min_unconditional_95_hi_ms":finite_or_none(np.quantile(first,.975,method="nearest")),
                              "metric_at_first_ms":means[picked] if picked is not None else None,
                              "metric_conditional_ci_low":lo[picked] if picked is not None else None,
                              "metric_conditional_ci_high":hi[picked] if picked is not None else None,
                              "n_meeting_at_first":int(subject_hit[:,picked].sum()) if picked is not None else None})
                for j,m in enumerate(LENGTHS):
                    flags.append({"model":f,"ms":m,"metric":metric,"target":goal,"mean":means[j],
                                  "conditional_ci_low":lo[j],"conditional_ci_high":hi[j],
                                  "subjects_meeting":int(subject_hit[:,j].sum()),"mean_meets":bool(mean_hit[j])})
    pd.DataFrame(rows).to_csv(OUT/"threshold_sensitivity.csv",index=False)
    pd.DataFrame(flags).to_csv(OUT/"threshold_cell_checks.csv",index=False)

def main():
    OUT.mkdir(exist_ok=True)
    reference=np.load(BASE_CACHE/"full_index.npy")
    previous=pd.read_csv(BASE/"tables"/"by_subject.csv").query("stage == 'cross' and breakdown == 'overall'")
    keys=previous.set_index(["family","ms","person","seed"])
    rows=[]
    speed=[]
    vel=np.load(CACHE/"velocity.npy")
    old_meta=["REPORT_KO.md","PROTOCOL_KO.md","tables/main_comparison.csv","tables/minimum_windows.csv",
              "tables/direct_comparison.csv","verification.json","tables/inference.json"]
    old_checks={}
    for name in old_meta:
        old_checks[name]=hashlib.sha256((BASE/name).read_bytes()).hexdigest()
    direct=0
    for f,m in product(FAMILIES,LENGTHS):
        model_dir=BASE/"cross"/f"full_{f}_{m}_band20_frames_100_0"
        assert model_dir.is_dir()
        for p,seed in product(range(1,11),(42,43,44)):
            inds=reference[:,2]==p
            old=keys.loc[(f,m,p,seed)]
            with np.load(model_dir/f"loso_{p:02d}"/f"seed_{seed}.npz") as d:
                np.testing.assert_array_equal(d["record"],reference[inds,0])
                np.testing.assert_array_equal(d["end"],reference[inds,1])
                y=d["target"]
                z=d["prediction"]
                np.testing.assert_array_equal(y, reference[inds,4])
                scores=errs(y,z)
                for k,v in scores.items():
                    np.testing.assert_allclose(v,old[k],atol=2e-6,rtol=0)
                rows.append({"model":f,"ms":m,"subject":p,"seed":seed,**scores})
                if f=="cnn1d" and m in (500,2000):
                    velocity=np.abs(vel[inds])
                    bounds=np.quantile(velocity,[0,.25,.50,.75,1])
                    for k in range(4):
                        mask=(velocity>=bounds[k]) & ((velocity<=bounds[k+1]) if k==3 else (velocity<bounds[k+1]))
                        speed.append({"model":f,"ms":m,"subject":p,"seed":seed,"velocity_quartile":k+1,
                                      "speed_lower_deg_per_s":bounds[k],"speed_upper_deg_per_s":bounds[k+1],
                                      "n":int(mask.sum()),**errs(y[mask],z[mask])})
                direct+=1
    people=pd.DataFrame(rows)
    people.to_csv(OUT/"original_recalculated_scores.csv",index=False)
    people=people.groupby(["model","ms","subject"],as_index=False)[METRICS].mean()
    stats=inference(people)
    prev=json.loads((BASE/"tables/inference.json").read_text())
    for new,old in [("all_6",prev["H1"]),("excluding_cnn_posthoc",prev["H1_exploratory_sensitivity"]["no_1d_cnn"])]:
        np.testing.assert_allclose(stats[new]["statistic"],old["statistic"],atol=1e-5,rtol=0)
        assert stats[new]["p_exact_if_joint_sign_symmetry"]==old["p_exact"]
    sensitivity(people)
    pd.DataFrame(speed).to_csv(OUT/"cnn_original_speed_strata.csv",index=False)
    (OUT/"original_audit.json").write_text(json.dumps({"cross_predictions_checked":direct,
        "subjects":10,"common_evaluation_windows":len(reference),"files_read_sha256":old_checks,
        "original_H1_reproduced":True},indent=2),encoding="utf-8")
    print(stats,flush=True)

if __name__=="__main__":
    main()

