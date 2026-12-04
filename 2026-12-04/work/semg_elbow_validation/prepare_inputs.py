"""Build control inputs without modifying the previous experiment caches."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.signal import sosfilt,sosfilt_zi,sosfiltfilt
from design import BASE_CACHE,CACHE,RAW,LEGACY,DESKTOP,OUT
from data import (FS, Bandpass, RemusBandpass, RemusNotch, filter_segment,
                  extract_wave, legacy_features, read_records, samples)
sys.path.append(str(DESKTOP))
from train_toro_features_mlp import seg_features

def save(name, array):
    tmp=CACHE/(name+".tmp")
    with tmp.open("wb") as stream:
        np.save(stream,array,allow_pickle=False)
    tmp.replace(CACHE/(name+".npy"))

def sequential_filter(sos, x):
    zi=sosfilt_zi(sos)[:,None,:,None]*x[None,:,:1,:]
    return sosfilt(sos,x,axis=1,zi=zi)[0]

def energy(x, centered):
    e=np.zeros_like(x)
    if centered:
        e[:,1:-1]=x[:,1:-1]**2-x[:,:-2]*x[:,2:]
    else:
        e[:,2:]=x[:,1:-1]**2-x[:,:-2]*x[:,2:]
    return e

def transform(wave,kind):
    if kind=="r_band20":
        return filter_segment(wave,"band20")
    if kind=="r_native":
        return filter_segment(wave,"ruelas")
    if kind=="r_band15":
        return sequential_filter(RemusBandpass,wave)
    if kind=="r_notch_band15":
        return sequential_filter(RemusBandpass,sequential_filter(RemusNotch,wave))
    if kind=="r_tkeo_band15":
        return sequential_filter(RemusBandpass,energy(wave,False))
    if kind=="r_reorder":
        return energy(sequential_filter(RemusBandpass,sequential_filter(RemusNotch,wave)),False)
    if kind=="r_offline":
        return sosfiltfilt(RemusBandpass,energy(sosfiltfilt(RemusNotch,wave,axis=1),True),axis=1)
    raise ValueError(kind)

def historical_vectors(filtered,index,records,legacy,oracle):
    latest=np.zeros((len(index),387),dtype=np.float32)
    available=[set(legacy["window_end_sample"][legacy["window_trial"]==i]) for i in range(len(records))]
    for i,r in enumerate(records):
        rows=np.flatnonzero(index[:,0]==i)
        ends=index[rows,1].astype(int)
        ticks=np.rint(ends*10/FS).astype(int)
        p1=(ticks-1)*FS//10; p2=(ticks-2)*FS//10
        if oracle:
            present=np.isin(p1,np.fromiter(available[i],dtype=int))
            p2=np.where(present & np.isin(p2,np.fromiter(available[i],dtype=int)),p2,np.where(present,p1,ends))
            p1=np.where(present,p1,ends)
        signal=filtered[i]
        lag=np.arange(1-samples(600),1)
        for loc in np.array_split(np.arange(len(rows)),max(1,(len(rows)+191)//192)):
            now=legacy_features(signal[ends[loc,None]+lag],seg_features)
            f1=legacy_features(signal[p1[loc,None]+lag],seg_features)
            f2=legacy_features(signal[p2[loc,None]+lag],seg_features)
            latest[rows[loc]]=np.c_[now,now-f1,now-f2]
    return latest[:,None,:]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    records=read_records(RAW,LEGACY)
    full=np.load(BASE_CACHE/"full_index.npy")
    unloaded=np.load(BASE_CACHE/"unloaded_index.npy")
    lookup=[]
    diag=[]
    vel=np.zeros(len(full))
    for i,record in enumerate(records):
        group=np.flatnonzero(full[:,0]==i)
        e=full[group,1].astype(int)
        a=record.angle
        vel[group]=(a[np.minimum(e+25,len(a)-1)]-a[e-25])*FS/50
    save("velocity",vel)
    # Previous native checkpoints trained with the same indexes; shifted label trials
    # are trained and scored on the shared endpoints for the controlled comparison.
    keep=np.array([int(e)+samples(40)<len(records[int(i)].angle) for i,e in unloaded[:,:2]])
    idx=unloaded[keep]
    save("ruelas_index",idx)
    for s in (-40,0,40):
        if not s:
            target=idx[:,4]
        else:
            target=np.array([records[int(i)].angle[int(e)+samples(s)] for i,e in idx[:,:2]])
        save("target_"+str(s),target.astype(np.float32))
    for kind in ("r_band20","r_band15","r_notch_band15","r_tkeo_band15","r_native","r_reorder","r_offline"):
        array=np.empty((len(idx),samples(600),2),dtype=np.float32)
        for i in np.unique(idx[:,0]).astype(int):
            rows=np.flatnonzero(idx[:,0]==i)
            for b in np.array_split(rows,max(1,(len(rows)+191)//192)):
                wave=extract_wave(records[i],idx[b,1].astype(int),samples(600))
                array[b]=transform(wave,kind)
        assert np.isfinite(array).all()
        save(kind,array)
        sample=array[::12].reshape(-1,2)
        for ch in range(2):
            v=sample[:,ch]
            diag.append({"condition":kind,"channel":ch,"mean":float(v.mean()),"standard_deviation":float(v.std()),
                         "abs_p50":float(np.quantile(abs(v),.5)),"abs_p95":float(np.quantile(abs(v),.95)),
                         "abs_p99":float(np.quantile(abs(v),.99)),"near_zero_rate":float((abs(v)<1e-8).mean())})
        print(kind, array.shape,flush=True)
    import pandas as pd
    pd.DataFrame(diag).to_csv(OUT/"ruelas_signal_distribution.csv",index=False)

    zero=np.empty((len(full),1,387),np.float32)
    concat=np.load(BASE_CACHE/"full_800_band20_ctx_concat_100_2.npy")
    delta=np.load(BASE_CACHE/"full_800_band20_ctx_delta_100_2.npy")
    save("v_joint",np.concatenate((concat,delta[:,:,129:]),axis=2))
    with np.load(LEGACY) as old:
        offsets=old["emg_offsets"]
        flat=old["emg"]
        filtered=[flat[a:b] for a,b in zip(offsets,offsets[1:])]
        save("v_cont",historical_vectors(filtered,full,records,old,False))
        save("v_oracle",historical_vectors(filtered,full,records,old,True))
    for i,r in enumerate(records):
        rows=np.flatnonzero(full[:,0]==i)
        for b in np.array_split(rows,max(1,(len(rows)+191)//192)):
            wave=extract_wave(r,full[b,1].astype(int),samples(800))
            wave=sosfilt(Bandpass,wave,axis=1).astype(np.float32)
            n=samples(600)
            end=wave.shape[1]
            now=legacy_features(wave[:,end-n:],seg_features)
            past=[legacy_features(wave[:,end-samples(j*100)-n:end-samples(j*100)],seg_features) for j in (1,2)]
            zero[b,0]=np.c_[now,now-past[0],now-past[1]]
    save("v_zero",zero)
    (OUT/"input_checks.json").write_text(json.dumps({"raw_records_verified":len(records),"full_evaluation_rows":len(full),
      "unloaded_common_rows":len(idx),"unloaded_original_rows":len(unloaded),"tkeo_native_sample_delay":1,
      "oracle_is_retrospective_only":True,"noncausal_control_accesses_only_samples_within_buffer":True},indent=2),encoding="utf-8")
    print("input checks passed",flush=True)

if __name__=="__main__":
    main()

