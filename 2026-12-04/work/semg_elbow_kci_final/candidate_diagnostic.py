"""Score every finalist descriptively after the independently generated selection is locked."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
import pandas as pd
from pipeline import (CACHE,CANDIDATES,OUT,SEEDS,atomic_json,evaluate,groups,init,model_load,torch)
from results import METRICS,score


def fold_diagnostic(fold):
    index=np.load(CACHE/"scheduled_index.npy")
    _,_,test=groups(index,fold)
    rows=[]
    for c in CANDIDATES:
        x=np.load(CACHE/(c.key+".npy"),mmap_mode="r")
        for seed in SEEDS:
            model,mu,sd,origin,_=model_load(c,index,x,fold,seed)
            model.eval()
            pred=evaluate(model,torch.from_numpy((x[test]-mu)/sd)).numpy()*90
            metrics=score(pd.DataFrame({"angle_deg":index[test,4],"predicted_deg":pred}))
            rows.append(dict(fold=fold,seed=seed,candidate=c.key,feature=c.kind,ms=c.ms,base_ms=c.base_ms,
                             parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                             origin=origin,**metrics))
    return rows


if __name__=="__main__":
    lock=OUT/"nested_selections.csv"
    selected=sha256(lock.read_bytes()).hexdigest()
    with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        rows=[row for part in pool.map(fold_diagnostic,range(1,11)) for row in part]
    assert len(rows)==480
    assert selected==sha256(lock.read_bytes()).hexdigest()
    raw=pd.DataFrame(rows)
    raw.to_csv(OUT/"candidate_test_diagnostics_by_fit.csv",index=False)
    keys=["candidate","feature","ms","base_ms","parameters"]
    per=raw.groupby([*keys,"fold"])[METRICS].mean().reset_index()
    tbl=per.groupby(keys)[METRICS].mean().reset_index()
    variances=per.groupby(keys)[METRICS].std().add_suffix("_sd").reset_index()
    tbl.merge(variances,on=keys).sort_values(["ms","feature"]).to_csv(OUT/"candidate_test_diagnostics.csv",index=False)
    atomic_json(OUT/"descriptive_diagnostics_protocol.json",{
        "selection_preexisting_sha256":selected,"scored_after_selection_locked":True,
        "suitability":"descriptive comparison only; no test-driven replacement of nested estimate",
        "candidate_cells":16,"candidate_folds_seeds":len(rows)})
