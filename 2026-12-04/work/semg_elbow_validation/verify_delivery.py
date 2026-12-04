"""Delivery audit for the new report without modifying earlier results."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from design import BASE, HERE, OUT, SEEDS
from budget_correction import corrected_studies

REQUIRED=("FINAL_VALIDATION_KO","NOVELTY_ANALYSIS_KO","LITERATURE_REVIEW_KO","MODEL_SELECTION_KO",
          "WINDOW_SELECTION_KO","FEATURE_ABLATION_KO","PARAMETER_BUDGET_ANALYSIS_KO",
          "STATISTICAL_VALIDATION_KO","REVIEWER_CRITIQUE_KO","PROFESSOR_BRIEFING_KO")

def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    audit=json.loads((OUT/"original_audit.json").read_text())
    assert audit["cross_predictions_checked"]==2160
    for name,digest in audit["files_read_sha256"].items():
        assert filehash(BASE/name)==digest,name
    manifest=json.loads((OUT/"run_manifest.json").read_text())
    for name,digest in manifest["code"].items():
        assert filehash(HERE/name)==digest,name
    fit=pd.read_csv(OUT/"controlled_fit_scores.csv")
    costs=pd.read_csv(OUT/"controlled_cpu_timings.csv")
    studies=corrected_studies()
    for stage,cases in studies.items():
        names={c.name for c in cases}
        rows=fit[(fit.study==stage)&(fit.name.isin(names))]
        assert set(rows.name)==names
        assert len(rows)==len(cases)*10*len(SEEDS)
        assert not rows.duplicated(["name","fold","seed"]).any()
        assert rows.groupby("name")["count"].nunique().eq(1).all()
        assert np.isfinite(rows[["mae","rmse","r2","within10"]].to_numpy()).all()
    assert len(costs)==sum(map(len,studies.values()))
    assert (costs.batch_size==1).all() and (costs.threads==1).all()
    assert (costs.forward_p95_ms>=costs.forward_p50_ms).all()
    assert costs[costs.timer_scope=="model_only"].total_p50_ms.isna().all()
    other=costs[costs.timer_scope=="from_ready_raw_buffer"]
    assert (other.total_p50_ms>0).all()
    assert (other.total_p99_ms>=other.total_p95_ms).all()
    budget=pd.read_csv(OUT/"controlled_summary.csv").query("study == 'budget'")
    discrepancy=((budget["count"]-budget.budget).abs()/budget.budget).max()
    assert discrepancy<.07
    repair=json.loads((OUT/"budget_width_repair.json").read_text())
    assert abs(repair["actual_count"]-100000)<1000
    assert (OUT/"excluded_initial_budget_timing.csv").is_file()
    thresholds=pd.read_csv(OUT/"threshold_sensitivity.csv")
    assert len(thresholds)==684
    assert set(thresholds.criterion)=={"participant_mean","majority_at_least_6_of_10","at_least_8_of_10"}
    assert len(pd.read_csv(OUT/"threshold_cell_checks.csv"))==2736
    assert len(pd.read_csv(OUT/"ruelas_frozen_filter_clock.csv"))==60
    assert len(pd.read_csv(OUT/"cnn_frozen_occlusion.csv"))==60
    assert len(pd.read_csv(OUT/"validation_roster_control.csv"))==6
    assert len(list((OUT/"figures").glob("*.pdf")))==6
    for p in (OUT/"figures").glob("*.pdf"):
        assert p.read_bytes().startswith(b"%PDF")
    for name in REQUIRED:
        assert (OUT/f"{name}.md").stat().st_size>600
    result={"passed":True,"previous_predictions_recalculated":audit["cross_predictions_checked"],
           "previous_artifacts_unchanged":len(audit["files_read_sha256"]),"controlled_rows":len(fit),
           "new_fits":int(fit.reused_from.isna().sum()),"reused_fits":int(fit.reused_from.notna().sum()),
           "additional_roster_fits":6,"benchmarked_conditions":len(costs),"maximum_budget_relative_deviation":float(discrepancy),
           "excluded_initial_budget_fits":20,"retrained_budget_condition":repair["replacement_condition"],
           "threshold_rows":len(thresholds),"documents":len(REQUIRED),"vector_figures":6,
           "source_hashes":{p.name:filehash(p) for p in HERE.glob("*.py")}}
    (OUT/"validation_delivery.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result,flush=True)

if __name__=="__main__":
    main()

