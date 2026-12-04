from pathlib import Path
import argparse
import csv
import hashlib
import itertools
import json
import platform
import sys
import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[2] / "data" / "legacy")
parser.add_argument('--out', type=Path, default=Path(__file__).parent)
args = parser.parse_args()
args.out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(args.data))
import train_toro_features_mlp as feature
from eval_toro_loso_benchmark import mlp, fit_torch
feature.ROOT = args.data
torch.set_num_threads(8)
d, _, emg, offsets, trial, end, _ = feature.load_windows(614)
scale = np.ones((len(offsets)-1, 2), np.float32)
# Generate every scheduled window using record lengths and signal time only.
all_features, records, times, previous1, previous2 = [], [], [], [], []
base = 0
for t, length in enumerate(np.diff(offsets)):
    grid = np.arange(30, int(length)*10//1024+1)
    ends = grid*1024//10
    ends = ends[ends < length]
    ix = np.arange(len(ends))
    tt = np.full(len(ix), t)
    all_features.append(feature.build(emg, offsets, tt, ends, ix, 614, scale))
    records.extend(tt)
    times.extend(ends)
    previous1.extend(base+np.maximum(ix-1, 0))
    previous2.extend(base+np.maximum(ix-2, 0))
    base += len(ix)
current = np.concatenate(all_features)
continuous = np.concatenate([current, current-current[previous1], current-current[previous2]], axis=1)
lookup = {pair: i for i, pair in enumerate(zip(records,times))}
selected = np.array([lookup[(t,e)] for t,e in zip(trial,end)])
assert len(np.unique(selected)) == len(selected) == 11067
y = d['window_angle_deg'].astype(np.float32)
assert np.all((y>=0)&(y<=90))
inputs = [current[selected], continuous[selected]]
assert np.array_equal(inputs[0], inputs[1][:,:inputs[0].shape[1]])
person = d['person'][trial]
people = sorted(set(person))
assert len(people)==10
rows = []
for i,p in enumerate(people):
    te = person==p
    va = person==people[(i+1)%len(people)]
    tr = ~(te|va)
    for name,x in zip(['current','continuous'],inputs):
        mu,sd = x[tr].mean(0), x[tr].std(0)+1e-6
        z = torch.from_numpy(((x-mu)/sd).astype(np.float32))
        for seed in range(3):
            torch.manual_seed(seed)
            pred = fit_torch(mlp(x.shape[1]),z[tr],y[tr],z[va],y[va],z[te],seed,200,25)
            err = pred.astype(float)-y[te]
            rows.append(dict(subject=str(p),seed=seed,model=name,n=int(te.sum()),
                             rmse=float(np.sqrt(np.mean(err**2))),within10=float(np.mean(abs(err)<=10))))
    with (args.out/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('finished',i+1, p,flush=True)
v=np.array([[r['rmse'],r['within10']] for r in rows]).reshape(10,2,3,2)
m=v.mean(axis=2)
gain=m[:,0,0]-m[:,1,0]
ranks=np.argsort(np.argsort(abs(gain)))+1
assert len(set(abs(gain)))==10 and np.all(gain!=0)
obs=abs(np.sum(ranks*np.sign(gain)))
pval=np.mean([abs(np.dot(s,ranks))>=obs for s in itertools.product([-1,1],repeat=10)])
files=['toro_20_450Hz.npz','train_toro_features_mlp.py','eval_toro_loso_benchmark.py']
result=dict(subjects=[str(p) for p in people],grid_windows=len(current),evaluated=len(y),
            subject_means=m.tolist(),condition_means=m.mean(axis=0).tolist(),seed_means=v.mean(axis=0).tolist(),
            rmse_gain=gain.tolist(),exact_wilcoxon_two_sided=float(pval),python=platform.python_version(),
            numpy=np.__version__,torch=str(torch.__version__),threads=torch.get_num_threads(),
            sha256={n:hashlib.sha256((args.data/n).read_bytes()).hexdigest() for n in files})
(args.out/'summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)

