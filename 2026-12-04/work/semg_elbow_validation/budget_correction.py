"""Repeat only the MLP requested 100k cell with a verified width search."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from design import STUDIES, OUT
import run_controls as engine

ORIGINAL_NAME="mlp_800_100000"
CORRECTED_NAME="mlp_800_100000_verified_width"
ORIGINAL=next(c for c in STUDIES["budget"] if c.name==ORIGINAL_NAME)
CORRECTED=replace(ORIGINAL,name=CORRECTED_NAME)
ORIGINAL_CHOOSE=engine.choose_width

def corrected_studies():
    return {study:[CORRECTED if c is ORIGINAL else c for c in cases] for study,cases in STUDIES.items()}

def choose(family,shape,target):
    return verified_width() if family=="mlp" and tuple(shape)==(16,8) and target==100000 else ORIGINAL_CHOOSE(family,shape,target)

def verified_width():
    def parameters(w):
        h=w//2
        return 128*w+w+w*h+h+h+1
    return min(range(4,700),key=lambda w:abs(parameters(w)-100000))

def activate():
    engine.choose_width=choose

def launch(n):
    activate()
    return engine.run_fold((CORRECTED,n))

def main():
    w=verified_width()
    net=engine.BudgetNetwork("mlp",(16,8),w)
    with ProcessPoolExecutor(max_workers=4,initializer=engine.init) as pool:
        done=sum(pool.map(launch,range(1,11)))
    actual=engine.count(net)
    path=OUT/"budget_width_repair.json"
    path.write_text(json.dumps({"initial_condition":ORIGINAL_NAME,"initial_count":75601,
        "replacement_condition":CORRECTED_NAME,"actual_count":actual,"selected_width":w,
        "reason":"initial candidate search stopped at width 280; preserved its checkpoints",
        "fixed_conditions":1,"new_fits_in_this_invocation":done},indent=2),encoding="utf-8")
    print(done, actual,flush=True)

if __name__=="__main__":
    main()

