"""Enumerate and qualify every originally counted fit without changing its archive."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from pipeline import ORIGINAL, OUT, PREVIOUS_CACHE, ROOT, atomic_json, groups
from data import masks

VAL = ROOT/"outputs/semg_elbow_validation"
READY = "그대로 사용 가능"
ANNOTATE = "수정 후 사용 가능"
REFERENCE = "참고용 보존"
EXCLUDE = "최종 성능 제외"
RERUN = "재실험 필요"


def inspect(stem,index,check_stats=True):
    meta=json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(stem.with_suffix(".npz"),allow_pickle=False) as a:
        pred,target=a["prediction"],a["target"]
        assert len(pred)==len(target) and np.isfinite(pred).all() and np.isfinite(target).all()
        if index is not None:
            for key,col in [("record",0),("end",1),("target",4)]:
                np.testing.assert_array_equal(a[key],index[:,col])
        if check_stats:
            mean,std=next((a[m],a[s]) for m,s in [("mean","std"),("train_mu","train_sd")] if m in a)
            assert np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all()
        rmse=float(np.sqrt(np.mean((target-pred)**2)))
    declared=meta.get("checkpoint_bytes")
    actual=stem.with_suffix(".pt").stat().st_size
    assert actual>0 and (declared is None or actual==declared)
    return rmse,len(pred)


def factorial():
    audit=json.loads((ORIGINAL/"data_audit.json").read_text(encoding="utf-8"))
    record_groups={int(i):(x["validation"],x["test"]) for i,x in audit["record_folds"].items()}
    index={p:np.load(PREVIOUS_CACHE/f"{p}_index.npy") for p in ("full","unloaded")}
    byfit=pd.read_csv(ORIGINAL/"tables/by_fit.csv")
    rows=[]
    for r in byfit.itertuples():
        base=ORIGINAL/r.stage/r.model_key/f"{r.split}_{r.fold:02d}"/f"seed_{r.seed}"
        data=index[r.panel]
        _,val,test=masks(data,r.split,r.fold,record_groups)
        rmse,n=inspect(base,data[val if r.split=="pilot" else test])
        assert n==r.prediction_n and abs(rmse-r.rmse)<1e-5
        status,reason={
            "pilot":(REFERENCE,"validation-only sizing"),
            "direct":((ANNOTATE,"participant-holdout Ruelas-inspired comparison; report separately")
                      if r.split=="loso" else (REFERENCE,"record-holdout with overlapping subjects; condition scope differs")),
            "context":(READY,"fixed causal same-record offsets; no true-angle historical selection"),
            "cross":(READY,"causal ready-buffer path; 8/1/1 participant split")}[r.stage]
        rows.append(dict(corpus="factorial",stage=r.stage,condition=r.model_key,fold=r.fold,seed=r.seed,
                         classification=status,reason=reason,n=n,rmse_deg=rmse,checked=True,
                         path=str(base.relative_to(ROOT))))
    assert len(rows)==2766
    return rows


def validation():
    index=np.load(PREVIOUS_CACHE/"full_index.npy")
    ruelas=np.load(ROOT/"work/semg_elbow_validation/cache/ruelas_index.npy")
    frame=pd.read_csv(VAL/"controlled_fit_scores.csv")
    assert frame.reused_from.notna().sum()==100
    rows=[]
    for r in frame[frame.reused_from.isna()].itertuples():
        base=VAL/"fits"/r.study/r.name/f"{r.fold:02d}"/str(r.seed)
        src=ruelas if r.study=="ruelas" else index
        _,_,test=masks(src,"loso",r.fold,{})
        rmse,n=inspect(base,src[test])
        assert n==r.test_rows and abs(rmse-r.rmse)<1e-5
        status,reason=READY,"common-grid causal feature/budget/readout control"
        if r.study=="ruelas":
            status,reason=ANNOTATE,"exploratory implementation and aligned-label or filtering diagnostics; separate protocol"
        elif r.name=="legacy_delta_angle_selected_history":
            status,reason=EXCLUDE,"reference angle selects previous signal features; diagnostic only"
        elif r.name=="legacy_delta_continuous_filter":
            status,reason=ANNOTATE,"causal continuous state includes history outside nominal span; diagnostic only"
        rows.append(dict(corpus="validation",stage=r.study,condition=r.name,fold=r.fold,seed=r.seed,
                         classification=status,reason=reason,n=n,rmse_deg=rmse,checked=True,
                         path=str(base.relative_to(ROOT))))
    for base_json in sorted((VAL/"validation_roster_fits").glob("*/*.json")):
        stem=base_json.with_suffix("")
        fold=int(stem.parent.name)
        _,_,test=masks(index,"loso",fold,{})
        rmse,n=inspect(stem,None,False)
        with np.load(stem.with_suffix(".npz")) as pack:
            np.testing.assert_array_equal(pack["target"],index[test,4])
        rows.append(dict(corpus="validation",stage="validation_roster",condition="alternate_validation_subject",
                         fold=fold,seed=int(stem.name),classification=REFERENCE,reason="roster sensitivity only",
                         n=n,rmse_deg=rmse,checked=True,path=str(stem.relative_to(ROOT))))
    assert len(rows)==1446
    return rows


def main():
    df=pd.DataFrame(factorial()+validation())
    assert len(df)==4212 and df.path.nunique()==4212
    df.to_csv(OUT/"archived_fit_classification.csv",index=False,encoding="utf-8-sig")
    counts=df.groupby(["corpus","stage","classification"]).size().rename("count").reset_index()
    counts.to_csv(OUT/"archived_fit_classification_counts.csv",index=False,encoding="utf-8-sig")
    notes=[ORIGINAL/"PROTOCOL_KO.md",ORIGINAL/"tables/by_fit.csv",VAL/"controlled_fit_scores.csv",
           VAL/"STATISTICAL_VALIDATION_KO.md",VAL/"budget_width_repair.json"]
    atomic_json(OUT/"archived_fit_audit.json",{
        "fits_counted":len(df),"duplicate_references_outside_count":100,
        "known_defective_width_fits_outside_count":20,
        "historical_desktop_oracle_models_outside_count":True,"retraining_of_counted_archive_required":0,
        "checks":"unique checkpoint, size, finite predictions, metadata, expected test grid, recorded RMSE",
        "counts":counts.to_dict(orient="records"),
        "source_sha256":{str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in notes}})


if __name__=="__main__":
    main()
