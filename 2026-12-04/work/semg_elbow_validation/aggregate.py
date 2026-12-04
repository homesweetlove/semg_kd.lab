"""Compile controlled fits and paired differences using held-out participant as unit."""
from itertools import product
import argparse
import json
import numpy as np
import pandas as pd

from design import BASE, BASE_CACHE, CACHE, OUT, SEEDS, STUDIES as ORIGINAL_STUDIES
from budget_correction import corrected_studies
from audit_existing import residualize, sign_flip

STUDIES = corrected_studies()

def score(y, pred):
    d=pred-y
    e=abs(d)
    v=np.sum((y-y.mean())**2)
    return {"mae":float(e.mean()),"rmse":float(np.sqrt((d*d).mean())),
            "r2":float(1-np.sum(d*d)/v) if v else None,
            "pearson":float(np.corrcoef(y,pred)[0,1]) if len(y)>1 and y.std() and pred.std() else None,
            **{f"within{k}":float((e<=k).mean()) for k in (5,10,15,20)}}

def static_inputs():
    return np.load(BASE_CACHE/"full_index.npy"),np.load(CACHE/"ruelas_index.npy"),np.load(CACHE/"velocity.npy")

def compile_fits(require_all=True):
    rows=[]; subgroups=[]; anchors=[]
    full,unloaded,vel=static_inputs()
    for study,cases in STUDIES.items():
        for case in cases:
            reference=unloaded if study=="ruelas" else full
            for fold,seed in product(range(1,11),SEEDS):
                location=OUT/"fits"/study/case.name/f"{fold:02d}"/f"{seed}.json"
                if not location.is_file():
                    if require_all:
                        raise FileNotFoundError(location)
                    continue
                meta=json.loads(location.read_text(encoding="utf-8"))
                assert meta["fold"]==fold and meta["seed"]==seed
                assert location.with_suffix(".pt").stat().st_size==meta["checkpoint_bytes"]
                mask=reference[:,2]==fold
                with np.load(location.with_suffix(".npz")) as archive:
                    y=archive["target"]
                    z=archive["prediction"]
                    assert np.isfinite(z).all()
                    np.testing.assert_array_equal(archive["record"],reference[mask,0])
                    np.testing.assert_array_equal(archive["end"],reference[mask,1])
                    np.testing.assert_array_equal(y,reference[mask,4])
                    row={k:meta[k] for k in meta if k!="losses"}
                    rows.append({**row,**score(y,z),"clipped_rmse":score(y,np.clip(z,0,120 if study=="ruelas" else 90))["rmse"],
                                 "end_validation_mae_scaled":meta["losses"][-1][1],
                                 "best_validation_mae_scaled":min(r[1] for r in meta["losses"]),
                                 "end_training_loss_scaled":meta["losses"][-1][0],
                                 "at_epoch_limit":len(meta["losses"])=={"screen":12,"bridge":20,"historic":120}[case.recipe]})
                    if study=="cnn":
                        velocity=np.abs(vel[mask])
                        for group,indices in enumerate(np.array_split(np.argsort(velocity),4),1):
                            subgroups.append({"name":case.name,"fold":fold,"seed":seed,"speed_quartile":group,
                                              "n":len(indices),"mean_speed":velocity[indices].mean(),**score(y[indices],z[indices])})
    for ms in (500,2000):
        for fold,seed in product(range(1,11),SEEDS):
            path=BASE/"cross"/f"full_cnn1d_{ms}_band20_frames_100_0"/f"loso_{fold:02d}"/f"seed_{seed}"
            info=json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            with np.load(path.with_suffix(".npz")) as a:
                anchors.append({"study":"cnn","name":f"original_{ms}","fold":fold,"seed":seed,"ms":ms,
                  "count":info["parameters"],"family":"cnn1d","budget":0,"mode":"original","source":f"block{ms}","recipe":"bridge",
                  "best_epoch":info["best_epoch"],"seconds":info["training_seconds"],"reused_from":str(path.parent.relative_to(BASE)),
                  "end_validation_mae_scaled":info["epochs"][-1]["validation_mae_scaled"],
                  "best_validation_mae_scaled":min(v["validation_mae_scaled"] for v in info["epochs"]),
                  "end_training_loss_scaled":info["epochs"][-1]["train_smooth_l1"],"at_epoch_limit":len(info["epochs"])==20,
                  **score(a["target"],a["prediction"])})
    return pd.DataFrame(rows),pd.DataFrame(anchors),pd.DataFrame(subgroups)

def ptest(x):
    s=np.asarray(list(product((-1,1),repeat=len(x))))
    return float(np.mean(np.abs(s@x)>=abs(np.sum(x))-1e-12))

def summarize(rows):
    synth=[]
    for (study,name), data in rows.groupby(["study","name"]):
        first=data.iloc[0]
        people=data.groupby("fold").mean(numeric_only=True)
        samples=np.random.default_rng(420).integers(0,len(people),(5000,len(people)))
        result={k:first[k] for k in ("study","name","family","ms","budget","mode","source","recipe","count")}
        result.update(subjects=len(people),seeds=data.seed.nunique(),fits=len(data),
                      reused=int(data.reused_from.notna().sum()))
        for m in ("mae","rmse","r2","pearson","within5","within10","within15","within20","clipped_rmse",
                  "best_epoch","best_validation_mae_scaled","end_training_loss_scaled","at_epoch_limit"):
            if m not in people:
                continue
            z=people[m].to_numpy(dtype=float)
            if np.isfinite(z).all():
                result[m]=float(np.mean(z)); result[m+"_ci_low"],result[m+"_ci_high"]=np.quantile(z[samples].mean(1),[.025,.975])
                result[m+"_sd"]=float(z.std(ddof=1))
        synth.append(result)
    return pd.DataFrame(synth)

def planned_pairs():
    pairs={
        "features":[
            ("feature_family_small_800","legacy_full_small","block_small_800"),
            ("feature_family_large_800","legacy_full","block_large_800"),
            ("size_block","block_large_800","block_small_800"),
            ("size_legacy","legacy_full","legacy_full_small"),
            ("length_block","block_small_1000","block_small_800"),
            ("length_legacy","legacy_full","legacy_current600"),
            ("context_full_length","legacy_delta","legacy_full"),
            ("context_concat","legacy_delta","legacy_concat"),
            ("context_joint","legacy_joint","legacy_delta"),
            ("amplitude","legacy_delta_no_amplitude","legacy_delta"),
            ("frequency","legacy_delta_no_frequency","legacy_delta"),
            ("subwindows","legacy_delta_no_thirds","legacy_delta"),
            ("hidden_shape","legacy_delta_wider_first","legacy_delta"),
            ("fit_recipe","legacy_delta_legacy_recipe","legacy_delta"),
            ("perbuffer_initial_state","legacy_delta_zero_init","legacy_delta"),
            ("continuous_filter_history","legacy_delta_continuous_filter","legacy_delta"),
            ("retrospective_legacy_selector","legacy_delta_angle_selected_history","legacy_delta_continuous_filter"),
        ],
        "ruelas":[
            ("bandpass","band15","band20"),("notch_no_tkeo","notch_band15","band15"),
            ("tkeo_no_notch","tkeo_band15","band15"),("tkeo_with_notch","notch_tkeo_band15","notch_band15"),
            ("notch_with_tkeo","notch_tkeo_band15","tkeo_band15"),
            ("processing_order","notch_band15_tkeo","notch_tkeo_band15"),
            ("offline_filter_and_tkeo_alignment","offline_zero_phase","notch_tkeo_band15"),
            ("normalization","robust_normalization","notch_tkeo_band15"),
            ("target_earlier_40","target_minus40","notch_tkeo_band15"),
            ("target_later_40","target_plus40","notch_tkeo_band15"),
        ],
        "cnn":[(f"{case.mode}_{case.ms}",case.name,f"original_{case.ms}") for case in STUDIES["cnn"]]
    }
    return pairs

def compare(rows):
    findings=[]
    for study, comparisons in planned_pairs().items():
        pane=rows[rows.study==study].groupby(["fold","seed","name"]).rmse.mean().unstack("name")
        found=[]
        for label,new,old in comparisons:
            if not {new,old}.issubset(pane.columns):
                continue
            pair=pane[[new,old]].dropna()
            diff=(pair[new]-pair[old]).groupby("fold").mean().to_numpy()
            if len(diff)!=10 or len(pair)!=20:
                continue
            resampled=np.random.default_rng(140).choice(diff,size=(6000,10),replace=True).mean(1)
            low,high=np.quantile(resampled,[.025,.975])
            found.append({"study":study,"contrast":label,"condition":new,"reference":old,
                          "delta_rmse_deg":diff.mean(),"ci_low":low,"ci_high":high,
                          "p_unadjusted":ptest(diff),"subjects_improved":int((diff<0).sum())})
        prev=0.
        for i,row in enumerate(sorted(found,key=lambda v:v["p_unadjusted"])):
            prev=max(prev,min(1,row["p_unadjusted"]*(len(found)-i)))
            row["p_holm_within_study"]=prev
        findings+=found
    return pd.DataFrame(findings)

def tuned_lengths(budget):
    records=[]
    for f,b in budget[budget.budget==10000].groupby("family"):
        b=b.sort_values("ms")
        if tuple(b.ms)!=(400,800,1500) or not (b.fits==20).all():
            continue
        for target in (.65,.70,.75,.80):
            r=b[b.within10>=target]
            records.append({"family":f,"nominal_budget":10000,"target_within10":target,
                           "earliest_tested_ms":int(r.ms.min()) if len(r) else None,
                           "peak_within10":float(b.within10.max()),
                           "min_actual_count":int(b["count"].min()),"max_actual_count":int(b["count"].max())})
    return pd.DataFrame(records)

def matched_budget_interaction(rows):
    subset=rows.query("study == 'budget' and budget == 10000")
    pivot=subset.groupby(["fold","family","ms"]).rmse.mean().unstack(["family","ms"])
    if pivot.shape!=(10,18) or pivot.isna().any().any():
        return None
    rmse=pivot.to_numpy().reshape(10,6,3)
    residual=residualize(rmse)
    out=sign_flip(residual)
    ids=np.random.default_rng(4201).integers(0,10,(5000,10))
    norms=np.sqrt(np.mean(residual[ids].mean(1)**2,axis=(1,2)))
    out["conditional_bootstrap_95ci_deg"]=np.quantile(norms,[.025,.975]).tolist()
    out["tested_ms"]=[400,800,1500]
    out["nominal_parameters"]=10000
    out["analysis_scope"]="exploratory; overlapping training folds; limited optimization"
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    rows,anchors,speed=compile_fits(not a.partial)
    target=OUT/"interim" if a.partial else OUT
    target.mkdir(exist_ok=True)
    joined=pd.concat((rows,anchors),ignore_index=True)
    joined.to_csv(target/"controlled_fit_scores.csv",index=False)
    speed.to_csv(target/"cnn_control_speed_strata.csv",index=False)
    summary=summarize(joined)
    summary.to_csv(target/"controlled_summary.csv",index=False)
    compare(joined).to_csv(target/"paired_controls.csv",index=False)
    budget=summary[summary.study=="budget"]
    tuned_lengths(budget).to_csv(target/"budget_coarse_thresholds.csv",index=False)
    link=matched_budget_interaction(joined)
    if link:
        (target/"matched_budget_interaction.json").write_text(json.dumps(link,indent=2),encoding="utf-8")
    print({"observed_control_fits":len(rows),"imported_cnn_anchor_fits":len(anchors),
           "by_study":rows.groupby("study").size().to_dict(),
           "new_fits":int(rows.reused_from.isna().sum())},flush=True)

if __name__=="__main__":
    main()

