"""Targeted prediction and validation-roster controls without repeating other folds."""
import os
from pathlib import Path
import sys
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
import pandas as pd
import torch
from scipy.signal import sosfiltfilt

from design import BASE,BASE_CACHE,CACHE,LEGACY,OUT,RAW,SEEDS,STUDIES
from data import RemusNotch,RemusBandpass,extract_wave,read_records,samples
from prepare_inputs import energy,sequential_filter
from architectures import SequenceModel
from run_controls import RECIPES,build_model,fit,init,prediction
from aggregate import score

def np_input(path):
    with np.load(path.with_suffix(".npz")) as a:
        return {k:a[k] for k in a.files}

def cnn_occlusion():
    rows=[]
    index=np.load(BASE_CACHE/"full_index.npy")
    x=np.load(BASE_CACHE/"full_2000_band20_frames_100_0.npy",mmap_mode="r")
    for fold in range(1,11):
        selected=index[:,2]==fold
        for seed in SEEDS:
            base=BASE/"cross"/"full_cnn1d_2000_band20_frames_100_0"/f"loso_{fold:02d}"/f"seed_{seed}"
            saved=np_input(base)
            normalized=torch.from_numpy((x[selected]-saved["mean"])/saved["std"])
            model=SequenceModel("cnn1d",tuple(normalized.shape[1:]))
            model.load_state_dict(torch.load(base.with_suffix(".pt"),weights_only=True))
            for name,slice_ in [("unperturbed",slice(0,0)),("oldest_400",slice(0,8)),("latest_400",slice(-8,None))]:
                inputs=normalized.clone()
                inputs[:,slice_]=0.
                pred=prediction(model,inputs,512).numpy()*90
                if name=="unperturbed":
                    np.testing.assert_allclose(pred,saved["prediction"],rtol=0,atol=2e-4)
                rows.append({"subject":fold,"seed":seed,"mask":name,**score(saved["target"],pred)})
    pd.DataFrame(rows).to_csv(OUT/"cnn_frozen_occlusion.csv",index=False)

def ruelas_clock_filter(run):
    records=read_records(RAW,LEGACY)
    index=np.load(CACHE/"ruelas_index.npy")
    cache_versions={}
    n=samples(600)
    for variant in ("causal_centered_tkeo","zero_phase_delayed_tkeo"):
        full=np.empty((len(index),n,2),dtype=np.float32)
        for i in np.unique(index[:,0]).astype(int):
            ix=np.flatnonzero(index[:,0]==i)
            for b in np.array_split(ix,max(1,(len(ix)+191)//192)):
                wave=extract_wave(records[i],index[b,1].astype(int),n)
                if variant=="causal_centered_tkeo":
                    x=sequential_filter(RemusBandpass,energy(sequential_filter(RemusNotch,wave),True))
                else:
                    x=sosfiltfilt(RemusBandpass,energy(sosfiltfilt(RemusNotch,wave,axis=1),False),axis=1)
                full[b]=x
        cache_versions[variant]=full
    cache_versions["native"]=np.load(CACHE/"r_native.npy",mmap_mode="r")
    scores=[]
    for fold in range(1,11):
        sel=index[:,2]==fold
        for seed in SEEDS:
            base=OUT/"fits"/"ruelas"/"notch_tkeo_band15"/f"{fold:02d}"/str(seed)
            saved=np_input(base)
            model=SequenceModel("ruelas",(n,2))
            model.load_state_dict(torch.load(base.with_suffix(".pt"),weights_only=True))
            for label,data in cache_versions.items():
                norm=torch.from_numpy((data[sel]-saved["train_mu"])/saved["train_sd"])
                pred=prediction(model,norm,256).numpy()*120
                if label=="native":
                    np.testing.assert_allclose(pred,saved["prediction"],rtol=0,atol=2e-4)
                scores.append({"subject":fold,"seed":seed,"variant":label,**score(saved["target"],pred)})
    pd.DataFrame(scores).to_csv(OUT/"ruelas_frozen_filter_clock.csv",index=False)

def validation_roster_and_scoring():
    idx=np.load(BASE_CACHE/"full_index.npy")
    x=np.load(BASE_CACHE/"full_800_band20_ctx_delta_100_2.npy",mmap_mode="r")
    string_order=sorted(range(1,11),key=str)
    case=next(s for s in STUDIES["features"] if s.name=="legacy_delta")
    rows=[]; scoring=[]
    with np.load(LEGACY) as old:
        interp={(int(r),int(e)):angle for r,e,angle in
                zip(old["window_trial"],old["window_end_sample"],old["window_angle_deg"])}
    for n in range(1,11):
        wanted=idx[:,2]==n
        new_val=n%10+1
        old_val=string_order[(string_order.index(n)+1)%10]
        if new_val!=old_val:
            validation=idx[:,2]==old_val
            train=~(wanted|validation)
            mu=x[train].mean(axis=(0,1),dtype=np.float64).astype(np.float32)
            sd=np.maximum(x[train].std(axis=(0,1),dtype=np.float64).astype(np.float32),1e-6)
            inp=[torch.from_numpy((x[m]-mu)/sd) for m in (train,validation,wanted)]
            y=[torch.tensor(idx[m,4]/90,dtype=torch.float32) for m in (train,validation)]
        for seed in SEEDS:
            base=OUT/"fits"/"features"/"legacy_delta"/f"{n:02d}"/str(seed)
            d=np_input(base)
            keep=np.array([(int(r),int(e)) in interp for r,e in zip(d["record"],d["end"])])
            alt=np.array([interp[(int(r),int(e))] for r,e in zip(d["record"][keep],d["end"][keep])])
            for title,labels,preds in (("exact_end",d["target"][keep],d["prediction"][keep]),
                    ("interpolated_target",alt,d["prediction"][keep]),
                    ("clipped_prediction",d["target"][keep],np.clip(d["prediction"][keep],0,90))):
                scoring.append({"subject":n,"seed":seed,"rule":title,"n":len(labels),**score(labels,preds)})
            if new_val!=old_val:
                model,pred,losses,best,secs=fit(case,inp,y,seed,RECIPES["bridge"])
                pred=pred*90
                directory=OUT/"validation_roster_fits"/str(n)
                directory.mkdir(parents=True,exist_ok=True)
                torch.save(model.state_dict(),directory/f"{seed}.pt")
                np.savez_compressed(directory/f"{seed}.npz",target=d["target"],prediction=pred,
                                    original_prediction=d["prediction"],val_subject=old_val)
                import json
                (directory/f"{seed}.json").write_text(json.dumps({"seed":seed,"log":losses,"seconds":secs,
                              "best_epoch":best,"new_validation_subject":new_val,"legacy_validation_subject":old_val},indent=2))
                rows.append({"subject":n,"seed":seed,"original_validation_subject":new_val,
                             "legacy_validation_subject":old_val,"rmse_new_val":score(d["target"],d["prediction"])["rmse"],
                             "rmse_legacy_val":score(d["target"],pred)["rmse"]})
    pd.DataFrame(rows).to_csv(OUT/"validation_roster_control.csv",index=False)
    pd.DataFrame(scoring).to_csv(OUT/"legacy_scoring_rules_control.csv",index=False)

if __name__=="__main__":
    init()
    cnn_occlusion()
    ruelas_clock_filter(None)
    validation_roster_and_scoring()
    print("CNN occlusion, isolated frozen Ruelas controls, and 6 roster fits completed",flush=True)

