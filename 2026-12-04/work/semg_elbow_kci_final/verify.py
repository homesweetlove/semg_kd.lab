"""Verify locked data, figure assets and rendered manuscript, and make review thumbnails."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import pymupdf

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/semg_elbow_kci_final"
FIG=OUT/"figures"
BASE=OUT/"KCI_PAPER_FINAL_KO"
REPORTS=("DATA_LEAKAGE_AUDIT","FINAL_MODEL_RESULTS","FINAL_COMPARISON","FINAL_NOVELTY",
         "PROFESSOR_BRIEFING","REVIEWER_FINAL_CHECK","REPRODUCIBILITY")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def contact(document):
    """Extract page ink geometry and create one inspectable thumbnail per rendered page."""
    thumbs=ROOT/"work/semg_elbow_kci_final/render_review"
    thumbs.mkdir(exist_ok=True)
    pages=[]
    for j,page in enumerate(document,1):
        pix=page.get_pixmap(matrix=pymupdf.Matrix(.52,.52),alpha=False)
        img=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
        img.save(thumbs/f"page_{j:02d}.png")
        pages.append(img)
    for start in range(0,len(pages),8):
        board=Image.new("RGB",(4*320,2*464),"#dce2e8")
        draw=ImageDraw.Draw(board)
        for i,im in enumerate(pages[start:start+8]):
            x,y=(i%4)*320+5,(i//4)*464+17
            board.paste(im,(x,y))
            draw.text((x,y-14),str(start+i+1),fill="#142536")
        board.save(thumbs/f"contacts_{1+start//8:02d}.png")


def check_data():
    results=json.loads((OUT/"final_results.json").read_text(encoding="utf-8"))
    proof=json.loads((OUT/"pipeline_audit.json").read_text(encoding="utf-8"))
    info=json.loads((OUT/"descriptive_diagnostics_protocol.json").read_text(encoding="utf-8"))
    assert proof["max_old_feature_difference"]==0.
    assert proof["scheduled_label_free_rows"]==14256
    assert proof["scored_rows"]==11070
    pred=pd.read_csv(OUT/"final_predictions.csv")
    assert len(pred)==3*14256 and int(pred.within_scoring_range.sum())==3*11070
    assert pred.within_scoring_range.equals(pred.angle_deg.between(0,90))
    assert pred.groupby("participant").candidate.nunique().eq(1).all()
    assert info["selection_preexisting_sha256"]==digest(OUT/"nested_selections.csv")
    audit=pd.read_csv(OUT/"archived_fit_classification.csv")
    assert len(audit)==4212 and audit.checked.all()
    assert audit.groupby("corpus").size().to_dict()=={"factorial":2766,"validation":1446}
    cross=audit.query("stage=='cross'")
    values=cross.groupby(["fold","condition"]).rmse_deg.mean().unstack()
    keys=[tuple(re.fullmatch(r"full_([^_]+)_(\d+)_band20_frames_100_0",key).groups())
          for key in values.columns]
    values.columns=pd.MultiIndex.from_tuples([(model,int(ms)) for model,ms in keys])
    values=values.sort_index(axis=1)
    accuracy=values.to_numpy().reshape(10,6,12)
    residual=accuracy-accuracy.mean(axis=1,keepdims=True)-accuracy.mean(axis=2,keepdims=True)+accuracy.mean(axis=(1,2),keepdims=True)
    z=residual.reshape(10,72)
    effect=np.sqrt(np.square(z.mean(0)).mean())
    assert np.isclose(effect,.4750555,atol=1e-6)
    assignments=np.array(list(product((-1,1),repeat=10)))
    p=np.mean(np.square(assignments@z).sum(1)>=np.square(z.sum(0)).sum()-1e-10)
    assert p==2/1024
    selections=pd.read_csv(OUT/"nested_selections.csv").set_index("fold")
    inner=pd.read_csv(OUT/"internal_validation_scores.csv")
    assert len(inner)==480 and len(selections)==10
    assert all(selections.validation_subject==selections.index%10+1)
    for fold,part in inner.groupby("fold"):
        candidates=part.groupby(["candidate","ms","parameters"],as_index=False).validation_mae_deg.mean()
        eligible=candidates[candidates.validation_mae_deg<=candidates.validation_mae_deg.min()+.10+1e-9]
        best=eligible.sort_values(["ms","parameters","validation_mae_deg","candidate"]).iloc[0]
        assert best.candidate==selections.loc[fold,"candidate"]
    counts=inner.origin.value_counts().to_dict()
    assert counts=={"verified_previous":240,"new_fit":240}
    assert len(list((OUT/"new_fits").glob("*/*/*.json")))==240
    for key,name in (("rmse","rmse"),("mae","mae"),("within10","within10")):
        scoped=pred[pred.within_scoring_range].copy()
        e=(scoped.predicted_deg-scoped.angle_deg).abs()
        group=[scoped.participant,scoped.seed]
        rep=(e.pow(2).groupby(group).mean().pow(.5) if key=="rmse"
             else e.groupby(group).mean() if key=="mae" else e.le(10).groupby(group).mean())
        assert np.isclose(rep.groupby(level=0).mean().mean(),results["metrics"][name]["mean"])
    return dict(prior_fits=len(audit),new_fits=counts["new_fit"],reused_fits=counts["verified_previous"],
                outer_folds=len(selections),raw_predictions=len(pred),scored_predictions=int(pred.within_scoring_range.sum()),
                rederived_outer_mae_rmse_coverage=True,selection_independently_recomputed=True,
                archived_rmse_interaction_deg=effect,archived_sign_flip_p=p)


def check_documents():
    docs=[OUT/(n+"_KO.md") for n in REPORTS]+[BASE.with_suffix(t) for t in (".md",".docx",".pdf")]
    assert all(p.is_file() and p.stat().st_size>500 for p in docs)
    md=docs[-3].read_text(encoding="utf-8")
    abstract=md.split("## Abstract",1)[1].split("**Keywords**",1)[0]
    abs_words=len(abstract.split())
    assert 150<=abs_words<=250
    assert len(re.findall(r"(?m)^\[\d+\] ",md))==17
    assert not re.search(r"@REFERENCES@|\bTODO\b",md)
    with zipfile.ZipFile(docs[-2]) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.startswith("word/media/")])==10
        content=z.read("word/document.xml").decode()
        assert 'w:top="1417"' in content and 'w:left="1417"' in content
        assert content.count("<w:tbl>")==3
    pages=[]
    pdf=pymupdf.open(docs[-1])
    for j,p in enumerate(pdf,1):
        body=p.get_text()
        assert 594<p.rect.width<598 and 840<p.rect.height<844,(j,p.rect)
        assert len(body.strip())>25,(j,"blank page")
        assert "\ufffd" not in body,(j,"replacement character")
        pages.append({"page":j,"characters":len(body),"images":len(p.get_images(full=True))})
    joined=" ".join(p.get_text() for p in pdf)
    for token in ["팔꿈치","정봉근","Abstract","References","78.2","8.95","0.475","2.301","(1)"]:
        assert token in joined,token
    for no in range(1,11):
        assert f"Fig. {no}." in joined,no
    assert sum(p["images"] for p in pages)==10
    contact(pdf)
    individual=sorted(p for p in FIG.glob("*.pdf") if re.match(r"\d\d_",p.name))
    assert len(individual)==10
    for p in individual:
        with pymupdf.open(p) as figure:
            assert len(figure)==1 and not figure[0].get_images()
        svg=p.with_suffix(".svg").read_text(encoding="utf-8")
        assert "<svg" in svg and "<image" not in svg
    with pymupdf.open(next(FIG.glob("KCI_FIGURES*.pdf"))) as f:
        assert len(f)==10
    return dict(pdf_pages=pages,english_abstract_words=abs_words,
                figure_pdf_svg_pairs=len(individual),figures_embedded=10,reference_entries=17,
                word_ooxml_integrity=True,korean_text_extractable=True,
                checks="A4, no empty page, text extraction, labels, figure vector assets, Word structure",
                sha256={str(p.relative_to(OUT)):digest(p) for p in docs+[OUT/"final_results.json"]})


if __name__=="__main__":
    checks={"data":check_data(),"documents":check_documents()}
    (OUT/"verification.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Verified archived fits, locked selection, final outcome, and rendered manuscript.")
