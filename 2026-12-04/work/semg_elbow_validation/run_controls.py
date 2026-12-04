"""Matched-model experiments with participant holdouts and resumable fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import os
import platform
import random
from time import perf_counter

for variable in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from design import BASE, BASE_CACHE, CACHE, HERE, OUT, SEEDS, STUDIES
from architectures import SequenceModel
from models import CausalBlock
from train import atomic_json, init
from data import masks

RECIPES = {
    "screen": dict(max_epochs=12, min_epochs=7, patience=4, batch=256, lr=.004, wd=.001, beta=.10, cap=2048),
    "bridge": dict(max_epochs=20, min_epochs=9, patience=5, batch=512, lr=.004, wd=.001, beta=.10, cap=None),
    "historic": dict(max_epochs=120, min_epochs=9, patience=25, batch=128, lr=.001, wd=.01, beta=.05, cap=None),
}


class BudgetNetwork(nn.Module):
    def __init__(self, family, shape, width, second=None):
        super().__init__()
        length,ch=shape
        self.family=family
        if family=="mlp":
            second=second or max(2,width//2)
            self.net=nn.Sequential(nn.Flatten(),nn.Linear(length*ch,width),nn.ReLU(),
                                   nn.Linear(width,second),nn.ReLU(),nn.Dropout(.15),nn.Linear(second,1))
        elif family=="cnn1d":
            self.net=nn.Sequential(nn.Conv1d(ch,width,3,padding=1),nn.ReLU(),
                                   nn.Conv1d(width,width,3,padding=1),nn.ReLU())
            self.head=nn.Linear(2*width,1)
        elif family in {"gru","lstm"}:
            self.net=(nn.LSTM if family=="lstm" else nn.GRU)(ch,width,batch_first=True)
            self.head=nn.Linear(width,1)
        elif family=="tcn":
            self.net=nn.Sequential(*(CausalBlock(ch if not i else width,width,2**i) for i in range(5)))
            self.head=nn.Linear(width,1)
        elif family=="transformer":
            self.project=nn.Linear(ch,width)
            self.position=nn.Parameter(torch.empty(1,length,width))
            nn.init.normal_(self.position,std=.05)
            self.net=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,2,2*width,dropout=.10,batch_first=True),
                                           1,enable_nested_tensor=False)
            self.head=nn.Linear(width,1)
        else:
            raise ValueError(family)

    def forward(self,x):
        match self.family:
            case "mlp":
                y=self.net(x)
            case "cnn1d":
                seq=self.net(x.transpose(1,2))
                y=self.head(torch.cat((seq.mean(2),seq[:,:,-1]),dim=1))
            case "gru" | "lstm":
                y=self.head(self.net(x)[0][:,-1])
            case "tcn":
                y=self.head(self.net(x.transpose(1,2))[:,:,-1])
            case "transformer":
                y=self.head(self.net(self.project(x)+self.position)[:,-1])
        return y.squeeze(-1)


class CNNControl(SequenceModel):
    def __init__(self,shape,mode):
        super().__init__("cnn1d",shape)
        self.mode=mode
        if mode=="dilated":
            layer=self.encoder.layers[2]
            layer.dilation=(4,)
            layer.padding=(4,)

    def forward(self,x):
        if self.mode=="causal_padding":
            seq=x.transpose(1,2)
            for layer in self.encoder.layers:
                if isinstance(layer,nn.Conv1d):
                    seq=F.conv1d(F.pad(seq,(layer.kernel_size[0]-1,0)),layer.weight,layer.bias)
                else:
                    seq=layer(seq)
            seq=seq.transpose(1,2)
        else:
            seq=self.encoder(x)
        pooled=seq[:,-5:] if self.mode=="late_mean" else seq
        return self.head(torch.cat((pooled.mean(1),seq[:,-1]),dim=1)).squeeze(-1)


def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@lru_cache(maxsize=None)
def choose_width(family,shape,target):
    step=2 if family=="transformer" else 1
    def value(w):
        return count(BudgetNetwork(family,shape,w*step))
    lo,hi=2,280
    while lo<hi:
        mid=(lo+hi)//2
        if value(mid)<target:
            lo=mid+1
        else:
            hi=mid
    chosen=min((lo,max(2,lo-1)),key=lambda w:abs(value(w)-target))
    return chosen*step

def build_model(case,shape):
    if case.study=="cnn":
        return CNNControl(shape,case.mode)
    if case.study=="ruelas":
        return SequenceModel("ruelas",shape)
    if case.mode in {"128x64","136x38"} or (case.study=="features" and shape==(1,387) and case.budget==57985):
        first,second=(136,38) if case.mode=="136x38" else (128,64)
        return BudgetNetwork(case.family,shape,first,second)
    return BudgetNetwork(case.family,shape,choose_width(case.family,shape,case.budget))

def pull(case):
    if case.source.startswith("block"):
        ms=int(case.source.removeprefix("block"))
        return BASE_CACHE/f"full_{ms}_band20_frames_100_0.npy"
    references={
        "v_full800":"full_800_band20_ctx_full_100_0",
        "v_full600":"full_600_band20_ctx_delta_100_0",
        "v_concat":"full_800_band20_ctx_concat_100_2",
        "v_delta":"full_800_band20_ctx_delta_100_2",
    }
    if case.source in references:
        return BASE_CACHE/(references[case.source]+".npy")
    return CACHE/(case.source+".npy")

def masked_features(case,x):
    if case.mode=="no_thirds":
        x=x.copy()
        for j in range(3):
            x[:,:,129*j+32:129*j+128]=0
    if case.mode in {"no_amplitude","no_frequency"}:
        x=x.copy()
        for j in range(3):
            for k in range(4):
                left=129*j+k*32
                a,b=(0,6) if case.mode=="no_amplitude" else (10,32)
                x[:,:,left+a:left+b]=0
        if case.mode=="no_amplitude":
            x[:,:,128::129]=0
    return x

def prediction(net,x,batch):
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(part) for part in x.split(batch)])

def fit(case,x,y,seed,config):
    probe=build_model(case,tuple(x[0].shape[1:]))
    torch.manual_seed(seed)
    net=build_model(case,tuple(x[0].shape[1:]))
    assert count(net)==count(probe)
    op=torch.optim.AdamW(net.parameters(),lr=config["lr"],weight_decay=config["wd"])
    batch=config["batch"]
    best=float("inf")
    trace=[]
    start=perf_counter()
    for ep in range(1,config["max_epochs"]+1):
        net.train()
        training_loss=0.
        for rows in torch.randperm(len(x[0])).split(batch):
            op.zero_grad(set_to_none=True)
            loss=F.smooth_l1_loss(net(x[0][rows]),y[0][rows],beta=config["beta"])
            loss.backward()
            op.step()
            training_loss+=loss.detach().item()*len(rows)
        score=float((prediction(net,x[1],batch)-y[1]).abs().mean())
        if not np.isfinite(score):
            raise ValueError(f"non-finite training result {case.name}")
        trace.append((training_loss/len(x[0]),score))
        if score<best:
            best=score
            best_epoch=ep
            state={k:p.detach().clone() for k,p in net.state_dict().items()}
        if ep>=config["min_epochs"] and ep-best_epoch>=config["patience"]:
            break
    net.load_state_dict(state)
    return net,prediction(net,x[2],batch).numpy(),trace,best_epoch,perf_counter()-start

REUSE = {
    "block_small_1000":("cross","full_mlp_1000_band20_frames_100_0"),
    "legacy_delta":("context","full_context_mlp_800_band20_ctx_delta_100_2"),
    "legacy_concat":("context","full_context_mlp_800_band20_ctx_concat_100_2"),
}

def run_fold(job):
    case,fold=job
    directory=OUT/"fits"/case.study/case.name/f"{fold:02d}"
    directory.mkdir(parents=True,exist_ok=True)
    todo=[seed for seed in SEEDS if not (directory/f"{seed}.json").is_file()]
    if not todo:
        return 0
    ruelas=case.study=="ruelas"
    index=np.load(CACHE/"ruelas_index.npy" if ruelas else BASE_CACHE/"full_index.npy")
    train,val,test=masks(index,"loso",fold,{})
    arrays=np.load(pull(case),mmap_mode="r")
    if len(arrays)!=len(index):
        raise ValueError("feature/index mismatch")
    config=RECIPES[case.recipe]
    scale=120 if ruelas else 90
    y_train=np.load(CACHE/f"target_{case.alignment}.npy") if ruelas else index[:,4]
    rows=np.flatnonzero(train)
    if config["cap"] and len(rows)>config["cap"]:
        rng=np.random.default_rng(3100+fold)
        rows=np.sort(rng.choice(rows,config["cap"],replace=False))
    raw=[masked_features(case,arrays[m]) for m in (rows,val,test)]
    if case.mode=="robust":
        pooled=raw[0].reshape(-1,raw[0].shape[-1])
        low,mu,high=np.quantile(pooled,[.25,.5,.75],axis=0).astype(np.float32)
        sd=(high-low)/1.349
    else:
        mu=raw[0].mean(axis=(0,1),dtype=np.float64).astype(np.float32)
        sd=raw[0].std(axis=(0,1),dtype=np.float64).astype(np.float32)
    sd=np.maximum(sd,1e-6)
    x=[torch.from_numpy((part-mu)/sd) for part in raw]
    y=[torch.tensor(v/scale,dtype=torch.float32) for v in (y_train[rows],y_train[val])]
    for seed in todo:
        old_source=None
        if case.name in REUSE:
            old=BASE.joinpath(*REUSE[case.name],f"loso_{fold:02d}")
            old_source=str(old.relative_to(BASE))
            info=json.loads((old/f"seed_{seed}.json").read_text(encoding="utf-8"))
            net=build_model(case,tuple(x[0].shape[1:]))
            state=torch.load(old/f"seed_{seed}.pt",weights_only=True)
            net.load_state_dict({k.replace("encoder.","net.",1):v for k,v in state.items()})
            with np.load(old/f"seed_{seed}.npz") as saved:
                np.testing.assert_array_equal(saved["record"],index[test,0])
                np.testing.assert_array_equal(saved["end"],index[test,1])
                np.testing.assert_array_equal(saved["target"],index[test,4])
                np.testing.assert_array_equal(saved["mean"],mu)
                np.testing.assert_array_equal(saved["std"],sd)
                pred=saved["prediction"]/scale
                np.testing.assert_allclose(prediction(net,x[2],config["batch"]).numpy(),pred,atol=2e-6,rtol=0)
            losses=[(d["train_smooth_l1"],d["validation_mae_scaled"]) for d in info["epochs"]]
            best,seconds=info["best_epoch"],info["training_seconds"]
        else:
            net,pred,losses,best,seconds=fit(case,x,y,seed,config)
        path=directory/f"{seed}.npz"
        with path.with_suffix(".tmp").open("wb") as output:
            np.savez_compressed(output,prediction=pred*scale,target=index[test,4],
                                record=index[test,0].astype(int),end=index[test,1].astype(int),
                                train_mu=mu,train_sd=sd)
        path.with_suffix(".tmp").replace(path)
        ck=directory/f"{seed}.pt"
        torch.save(net.state_dict(),ck.with_suffix(".tmp"))
        ck.with_suffix(".tmp").replace(ck)
        atomic_json(directory/f"{seed}.json",{
            **asdict(case),"fold":fold,"seed":seed,"training_rows":len(rows),"validate_rows":int(val.sum()),
            "test_rows":int(test.sum()),"count":count(net),"best_epoch":best,"losses":losses,
            "seconds":seconds,"checkpoint_bytes":ck.stat().st_size,"reused_from":old_source})
    return len(todo)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--studies",nargs="+",choices=STUDIES,default=list(STUDIES))
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    config={"recipes":RECIPES,"seeds":SEEDS,"python":platform.python_version(),"torch":torch.__version__,
            "numpy":np.__version__,"code":{n:hashlib.sha256((HERE/n).read_bytes()).hexdigest()
             for n in ("design.py","prepare_inputs.py","run_controls.py")},
            "cases":{k:[asdict(c) for c in cases] for k,cases in STUDIES.items()}}
    config=json.loads(json.dumps(config))
    manifest=OUT/"run_manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8"))!=config:
        raise ValueError("Previously used config differs")
    atomic_json(manifest,config)
    t=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as executor:
        for stage in args.studies:
            jobs=[(c,n) for c in STUDIES[stage] for n in range(1,11)]
            random.Random(438).shuffle(jobs)
            before=sum(1 for _ in (OUT/"fits"/stage).glob("*/*/*.json"))
            expected=len(jobs)*len(SEEDS)
            done=before
            print(f"{stage} {before}/{expected}",flush=True)
            for i,future in enumerate(as_completed([executor.submit(run_fold,j) for j in jobs]),1):
                done+=future.result()
                if i%5==0 or i==len(jobs):
                    print(f"{stage} {done}/{expected} total_s={perf_counter()-t:.1f}",flush=True)
            assert done==expected

if __name__=="__main__":
    main()

