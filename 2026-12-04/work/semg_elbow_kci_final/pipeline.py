"""Label-free signal feature generation and participant-nested model selection."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import dataclass
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"outputs/semg_elbow_kci_final"
ORIGINAL=ROOT/"outputs/semg_elbow_factorial"
CACHE=HERE/"cache"
sys.path.insert(0,str(HERE.parent/"semg_elbow_factorial"))
from protocol import RAW,LEGACY,DESKTOP,CACHE as PREVIOUS_CACHE
from data import extract_wave, filter_segment, read_records, represent, samples, FS
from architectures import SequenceModel
from train import atomic_json,evaluate,fit,init,normalized

sys.path.append(str(DESKTOP))
from train_toro_features_mlp import seg_features

WINDOWS=(400,600,800,1000)
TYPES=("block","legacy","concatenation","difference")
SEEDS=(42,43,44)
TIE_MAE_DEG=.10
HOP=100

@dataclass(frozen=True)
class Candidate:
    kind:str
    ms:int
    @property
    def key(self): return f"{self.kind}_{self.ms}"
    @property
    def family(self): return "mlp" if self.kind=="block" else "context_mlp"
    @property
    def repr(self): return dict(block="frames",legacy="ctx_full",concatenation="ctx_concat",difference="ctx_delta")[self.kind]
    @property
    def lags(self): return 2 if self.kind in ("concatenation","difference") else 0
    @property
    def base_ms(self): return self.ms-HOP*self.lags
    @property
    def old(self):
        if self.kind=="block":
            return "cross",f"full_mlp_{self.ms}_band20_frames_100_0"
        if self.kind=="legacy" and self.ms==600:
            return "context","full_context_mlp_600_band20_ctx_delta_100_0"
        if self.ms==800:
            return "context",f"full_context_mlp_800_band20_{self.repr}_100_{self.lags}"
        return None

CANDIDATES=[Candidate(k,m) for k in TYPES for m in WINDOWS]

def time_grid(n):
    ticks=np.arange(30, n*10//FS+1)
    ends=ticks*FS//10
    return ends[ends<n]

def signal_features(emg,ends,candidate):
    """Only accepts the current recording's signal and a label-free clock."""
    # extract_wave needs only the array; the tiny record object contains no angle.
    class Signal:
        def __init__(self,data):
            self.emg=data
    raw=extract_wave(Signal(emg),np.asarray(ends,dtype=int),samples(candidate.ms))
    filtered=filter_segment(raw,"band20")
    return represent(filtered,candidate.repr,candidate.ms,HOP,candidate.lags,seg_features)

def groups(index,fold,scope=True):
    valid=((index[:,4]>=0)&(index[:,4]<=90)) if scope else np.ones(len(index),bool)
    val=fold%10+1
    train=(index[:,2]!=fold)&(index[:,2]!=val)&valid
    validation=(index[:,2]==val)&valid
    test=(index[:,2]==fold)&valid
    assert {len(set(index[m,2])) for m in (validation,test)}=={1}
    assert len(set(index[train,2]))==8
    assert not (train&test).any() and not (train&validation).any() and not (test&validation).any()
    return train,validation,test

def prepare():
    records=read_records(RAW,LEGACY)
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    # Phase 1 establishes all signal windows using signal length and the clock.
    ends_per_record=[time_grid(len(r.emg)) for r in records]
    all_keys=np.concatenate([np.column_stack((np.full(len(e),i), e, np.full(len(e),r.person),np.full(len(e),r.load)))
                             for i,(r,e) in enumerate(zip(records,ends_per_record))])
    for c in CANDIDATES:
        arrays=[]
        for r,ends in zip(records,ends_per_record):
            pieces=np.array_split(ends,max(1,(len(ends)+191)//192))
            arrays.extend(signal_features(r.emg,piece,c) for piece in pieces if len(piece))
        data=np.concatenate(arrays)
        assert len(data)==len(all_keys) and np.isfinite(data).all()
        np.save(CACHE/(c.key+".npy"),data,allow_pickle=False)
    # Phase 2 attaches supervision and marks which endpoints count in the paper.
    labels=np.concatenate([r.angle[e] for r,e in zip(records,ends_per_record)])
    index=np.column_stack((all_keys,labels))
    keep=(labels>=0)&(labels<=90)
    previous=np.load(PREVIOUS_CACHE/"full_index.npy")
    np.testing.assert_array_equal(index[keep],previous)
    maxdiff=0.
    for c in CANDIDATES:
        if c.old:
            event=c.old[1].split(f"full_{c.family}_",1)[1]
            old=np.load(PREVIOUS_CACHE/f"full_{event}.npy")
            new=np.load(CACHE/(c.key+".npy"))[keep]
            np.testing.assert_allclose(new,old,rtol=0,atol=2e-6)
            maxdiff=max(maxdiff,float(np.max(abs(new-old))))
    changes=np.random.default_rng(316)
    high_idx=np.flatnonzero((labels>90)&(all_keys[:,1]>3000))
    assert len(high_idx)>0
    # Check a real endpoint just after an out-of-range endpoint and features at it.
    pairs=np.flatnonzero((labels[:-1]>90) & keep[1:] & (all_keys[:-1,0]==all_keys[1:,0]))
    switched=pairs[0]+1
    rec,end=all_keys[switched,:2].astype(int)
    record=records[rec]
    for c in CANDIDATES:
        canonical=signal_features(record.emg,[end],c)
        span=record.emg.copy()
        span[end+1:]+=changes.normal(0,100,size=span[end+1:].shape)
        np.testing.assert_array_equal(signal_features(span,[end],c),canonical)
        saved=np.load(CACHE/(c.key+".npy"),mmap_mode="r")[switched]
        np.testing.assert_allclose(saved,canonical[0],rtol=0,atol=2e-6)
        try:
            signal_features(record.emg,[samples(c.ms)-2],c)
        except ValueError:
            pass
        else:
            raise AssertionError("boundary would allow previous record")
    for n in range(1,11):
        groups(index,n)
    np.save(CACHE/"scheduled_index.npy",index,allow_pickle=False)
    result={"records":len(records),"scheduled_label_free_rows":len(index),"scored_rows":int(keep.sum()),
            "rows_above_90_retained_in_signal_schedule":int((labels>90).sum()),
            "test_transitions_from_above_90":int(len(pairs)),"tested_at_record_end_index":int(end),
            "old_feature_agreement_conditions":sum(c.old is not None for c in CANDIDATES),
            "max_old_feature_difference":maxdiff,"future_invariance_conditions":len(CANDIDATES),
            "record_boundary_controls":len(CANDIDATES),"training_supervision_and_scoring_after_input_generation":True,
            "previous_label_free_clock_hash":sha256(previous[:,:4].tobytes()).hexdigest()}
    atomic_json(OUT/"pipeline_audit.json",result)
    print(result,flush=True)

def model_load(candidate,index,x,fold,seed):
    train,val,test=groups(index,fold)
    split,mu,sd=normalized(x[train],x[val],x[:0])
    saved=OUT/"new_fits"/candidate.key/f"{fold:02d}"/str(seed)
    if candidate.old:
        old=ORIGINAL.joinpath(*candidate.old,f"loso_{fold:02d}",f"seed_{seed}")
        model=SequenceModel(candidate.family,x.shape[1:])
        model.load_state_dict(torch.load(old.with_suffix(".pt"),weights_only=True))
        with np.load(old.with_suffix(".npz")) as pack:
            np.testing.assert_array_equal(pack["record"],index[test,0])
            np.testing.assert_array_equal(pack["end"],index[test,1])
            np.testing.assert_array_equal(pack["target"],index[test,4])
            np.testing.assert_allclose(pack["mean"],mu,atol=2e-6,rtol=0)
            np.testing.assert_allclose(pack["std"],sd,atol=2e-6,rtol=0)
            # Use the exact statistics that accompany the stored weights.
            mu,sd=pack["mean"],pack["std"]
        return model,mu,sd,"verified_previous",old
    if saved.with_suffix(".json").exists():
        model=SequenceModel(candidate.family,x.shape[1:])
        model.load_state_dict(torch.load(saved.with_suffix(".pt"),weights_only=True))
        with np.load(saved.with_suffix(".npz")) as pack:
            np.testing.assert_array_equal(pack["mean"],mu)
            np.testing.assert_array_equal(pack["std"],sd)
        return model,mu,sd,"new_fit",saved
    saved.parent.mkdir(parents=True,exist_ok=True)
    labels=[torch.from_numpy(index[m,4].astype(np.float32)/90) for m in (train,val)]
    model,losses,best,seconds=fit(split,labels,candidate.family,seed)
    torch.save(model.state_dict(),saved.with_suffix(".tmp"))
    saved.with_suffix(".tmp").replace(saved.with_suffix(".pt"))
    with saved.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,mean=mu,std=sd)
    saved.with_suffix(".tmp").replace(saved.with_suffix(".npz"))
    atomic_json(saved.with_suffix(".json"),{"candidate":candidate.key,"fold":fold,"seed":seed,
             "best_epoch":best,"epochs":losses,"fit_seconds":seconds,"training_subjects":sorted(set(index[train,2])),
             "validation_subject":fold%10+1})
    return model,mu,sd,"new_fit",saved

def evaluate_candidates(fold):
    index=np.load(CACHE/"scheduled_index.npy")
    _,val,test=groups(index,fold)
    records=[]
    for c in CANDIDATES:
        x=np.load(CACHE/(c.key+".npy"),mmap_mode="r")
        for seed in SEEDS:
            model,mu,sd,origin,checkpoint=model_load(c,index,x,fold,seed)
            model.eval()
            pred=evaluate(model,torch.from_numpy((x[val]-mu)/sd)).numpy()*90
            val_mae=float(np.abs(pred-index[val,4]).mean())
            records.append({"fold":fold,"validation_subject":fold%10+1,"candidate":c.key,"feature":c.kind,
                "ms":c.ms,"base_ms":c.base_ms,"seed":seed,"validation_mae_deg":val_mae,
                "parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
                "origin":origin,"checkpoint":str(checkpoint.relative_to(ROOT))})
    return records

def choose(rows):
    by={}
    for r in rows:
        by.setdefault(r["candidate"],[]).append(r)
    averages={k:np.mean([r["validation_mae_deg"] for r in rr]) for k,rr in by.items()}
    best=min(averages.values())
    k=min((k for k in by if averages[k]<=best+TIE_MAE_DEG+1e-9),
        key=lambda k:(by[k][0]["ms"],by[k][0]["parameters"],averages[k],k))
    return k,float(averages[k])

def selected_prediction(fold,k):
    c=next(a for a in CANDIDATES if a.key==k)
    index=np.load(CACHE/"scheduled_index.npy")
    _,_,scope=groups(index,fold)
    _,_,test=groups(index,fold,scope=False)
    scope=scope[test]
    x=np.load(CACHE/(c.key+".npy"),mmap_mode="r")
    for seed in SEEDS:
        model,mu,sd,origin,ck=model_load(c,index,x,fold,seed)
        model.eval()
        pred=evaluate(model,torch.from_numpy((x[test]-mu)/sd)).numpy()*90
        assert np.isfinite(pred).all()
        if c.old:
            with np.load(ck.with_suffix(".npz")) as original:
                np.testing.assert_allclose(original["prediction"],pred[scope],rtol=0,atol=2e-4)
        yield seed,index[test],scope,pred

def run(workers):
    from itertools import chain
    import pandas as pd
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
        future=[pool.submit(evaluate_candidates,f) for f in range(1,11)]
        rows=[]
        for finished in as_completed(future):
            block=finished.result()
            rows.extend(block)
            print("completed validation fold",block[0]["fold"],flush=True)
    pd.DataFrame(rows).sort_values(["fold","candidate","seed"]).to_csv(OUT/"internal_validation_scores.csv",index=False)
    winners=[]
    for fold in range(1,11):
        k,score=choose([r for r in rows if r["fold"]==fold])
        selected=next(r for r in rows if r["fold"]==fold and r["candidate"]==k)
        winners.append({**{a:selected[a] for a in ("fold","validation_subject","candidate","feature","ms","base_ms","parameters")},
                        "mean_inner_mae_deg":score})
    pd.DataFrame(winners).to_csv(OUT/"nested_selections.csv",index=False)
    all_predictions=[]
    init()
    for choice in winners:
        fold,k=choice["fold"],choice["candidate"]
        for seed,points,mask,pred in selected_prediction(fold,k):
            all_predictions.append(pd.DataFrame({"participant":fold,"seed":seed,"candidate":k,
                "record":points[:,0].astype(int),"end_sample":points[:,1].astype(int),
                "load_g":points[:,3].astype(int),"angle_deg":points[:,4],"predicted_deg":pred,
                "within_scoring_range":mask}))
    pd.concat(all_predictions,ignore_index=True).to_csv(OUT/"final_predictions.csv",index=False)
    atomic_json(OUT/"selection_protocol.json",{
        "selection_metric":"mean of three seeds' inner participant MAE in degrees",
        "eligible_difference_from_best_deg":TIE_MAE_DEG,"tie_order":["shorter raw span","fewer parameters","lower MAE","stable key"],
        "outer_folds":10,"validation_participants_per_fold":1,"training_participants_per_fold":8,
        "seed_predictions_not_ensembled":True,"candidate_set_reuses_previously_explored_Toro_cohort":True,
        "outcome_scored_once_after_selection_per_outer_fold":True,"variants":len(CANDIDATES),
        "new_fit_count":10*len(SEEDS)*sum(c.old is None for c in CANDIDATES),
        "reused_fit_count":10*len(SEEDS)*sum(c.old is not None for c in CANDIDATES)})
    print("nested selection and untouched outer scoring complete",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=("prepare","fit"))
    parser.add_argument("--workers",type=int,default=4)
    a=parser.parse_args()
    prepare() if a.step=="prepare" else run(a.workers)

