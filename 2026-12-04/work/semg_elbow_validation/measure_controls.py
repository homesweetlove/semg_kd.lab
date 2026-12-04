"""One-thread batch-one timing using trained models and matched preprocessing."""
import json
import argparse
import os
from time import perf_counter_ns
import sys
for variable in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import pandas as pd
import torch
from scipy.signal import sosfilt
from design import BASE_CACHE,DESKTOP,LEGACY,OUT,RAW,STUDIES
from data import Bandpass, extract_wave,filter_segment,framed,legacy_features,read_records,samples
from prepare_inputs import transform
from run_controls import build_model, count, masked_features
from budget_correction import activate, corrected_studies, ORIGINAL_NAME, CORRECTED_NAME
sys.path.append(str(DESKTOP))
from train_toro_features_mlp import seg_features

def ordinary(case,raw):
    if case.study=="ruelas":
        return transform(raw,case.source).astype(np.float32),lambda x:x
    if case.source=="v_zero":
        filtered=sosfilt(Bandpass,raw,axis=1).astype(np.float32)
    else:
        filtered=filter_segment(raw,"band20")
    if case.source.startswith("block"):
        return filtered,lambda x:framed(x,case.ms)
    if case.source in ("v_full600","v_full800"):
        return filtered,lambda x:legacy_features(x,seg_features)[:,None,:]

    def compute(x):
        n=samples(600)
        def segment(i):
            end=x.shape[1]-samples(i*100)
            return legacy_features(x[:,end-n:end],seg_features)
        now=segment(0)
        prev=[segment(1),segment(2)]
        if case.source=="v_concat":
            parts=[now,*prev]
        elif case.source=="v_joint":
            parts=[now,*prev,*[now-p for p in prev]]
        else:
            parts=[now,*[now-p for p in prev]]
        return masked_features(case,np.concatenate(parts,axis=1)[:,None,:])
    return filtered,compute

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corrected-only",action="store_true")
    args=p.parse_args()
    activate()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records=read_records(RAW,LEGACY)
    record=max((r for r in records if r.person==3 and not r.load),key=lambda r:len(r.emg))
    data=[]
    for cases in corrected_studies().values():
        for case in cases:
            if args.corrected_only and case.name!=CORRECTED_NAME:
                continue
            signals=extract_wave(record,np.linspace(4096,len(record.emg)-1,170).astype(int),samples(case.ms))
            folder=OUT/"fits"/case.study/case.name/"01"
            deliberately_offline=case.source in {"v_cont","v_oracle"}
            with np.load(folder/"42.npz") as a:
                mu,sd=a["train_mu"],a["train_sd"]
            if deliberately_offline:
                features=np.load(__import__("design").CACHE/(case.source+".npy"),mmap_mode="r")[:170]
                batch=np.array((features-mu)/sd,dtype=np.float32)
                shape=batch.shape[1:]
            else:
                filtered,op=ordinary(case,signals[:1])
                shape=op(filtered).shape[1:]
            model=build_model(case,tuple(shape)).eval()
            model.load_state_dict(torch.load(folder/"42.pt",weights_only=True))
            times=[]
            with torch.inference_mode():
                for i in range(len(signals)):
                    t0=perf_counter_ns()
                    if deliberately_offline:
                        t1=t2=t0
                        x=torch.from_numpy(batch[i:i+1])
                    else:
                        filtered,op=ordinary(case,signals[i:i+1])
                        t1=perf_counter_ns()
                        features=op(filtered)
                        t2=perf_counter_ns()
                        x=torch.from_numpy(np.asarray((features-mu)/sd,dtype=np.float32))
                    t3=perf_counter_ns()
                    _=model(x).item()
                    t4=perf_counter_ns()
                    if i>=40:
                        times.append((t1-t0,t2-t1,t3-t2,t4-t3,t4-t0))
            a=np.asarray(times)/1e6
            row={"study":case.study,"name":case.name,"ms":case.ms,"params":count(model),"batch_size":1,"threads":1,
                 "warmup":40,"n":len(a),"checkpoint_bytes":(folder/"42.pt").stat().st_size,
                 "timer_scope":"model_only" if deliberately_offline else "from_ready_raw_buffer",
                 "record":record.name}
            for label,vals in zip(("preprocess","features","normalization","forward","total"),a.T):
                for stat,result in (("mean",vals.mean()),("p50",np.median(vals)),("p95",np.quantile(vals,.95)),("p99",np.quantile(vals,.99))):
                    row[f"{label}_{stat}_ms"]=None if deliberately_offline and label!="forward" else float(result)
            data.append(row)
    path=OUT/"controlled_cpu_timings.csv"
    revised=pd.DataFrame(data)
    if path.is_file():
        prior=pd.read_csv(path)
        archived=prior[prior.name==ORIGINAL_NAME]
        if len(archived):
            archived.to_csv(OUT/"excluded_initial_budget_timing.csv",index=False)
    if args.corrected_only:
        prior=prior[~prior.name.isin((ORIGINAL_NAME,CORRECTED_NAME))]
        revised=pd.concat((prior,revised),ignore_index=True)
    revised.to_csv(path,index=False)
    print(len(data),"conditions",flush=True)
if __name__=="__main__":
    main()

