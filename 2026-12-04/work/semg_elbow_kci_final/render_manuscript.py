"""Apply the JBER review manuscript layout to the validated Markdown."""
from pathlib import Path
import re

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/semg_elbow_kci_final"
BASE=OUT/"KCI_PAPER_FINAL_KO"
FIGURE=re.compile(r"!\[(.*)\]\(([^)]+)\)$")


def run_style(run,size=11):
    run.font.name="Times New Roman"
    run.font.size=Pt(size)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),"Malgun Gothic")


def addtext(p,value,size=11):
    for i,part in enumerate(re.split(r"\*\*(.*?)\*\*",value)):
        if part:
            r=p.add_run(part)
            run_style(r,size)
            if i%2: r.bold=True
    return p


def make_table(doc, lines):
    def cells(line):
        return [s.strip() for s in line.strip("|").split("|")]
    headers=cells(lines[0])
    table=doc.add_table(rows=1,cols=len(headers))
    table.style="Table Grid"
    table.autofit=False
    if len(headers)==9:
        widths=[2.19,2.37,1.55,1.75,1.85,1.10,1.54,1.54,2.11]
    else:
        widths=[4.0]+[12/ (len(headers)-1)]*(len(headers)-1)
    for i,w in enumerate(widths):
        table.columns[i].width=Cm(w)
    for index,items in enumerate([headers,*map(cells,lines[2:])]):
        row=table.rows[0] if index==0 else table.add_row()
        settings=row._tr.get_or_add_trPr()
        settings.append(OxmlElement("w:cantSplit"))
        if index==0:
            settings.append(OxmlElement("w:tblHeader"))
        for col,(cell,value) in enumerate(zip(row.cells,items)):
            cell.width=Cm(widths[col])
            p=cell.paragraphs[0]
            p.paragraph_format.line_spacing=1.15
            p.paragraph_format.space_after=Pt(2)
            p.paragraph_format.space_before=Pt(2)
            if col>=2: p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            addtext(p,"**"+value+"**" if index==0 else value)
            if index==0:
                shading=OxmlElement("w:shd")
                shading.set(qn("w:fill"),"E6EDF3")
                cell._tc.get_or_add_tcPr().append(shading)


def create_docx():
    doc=Document()
    sec=doc.sections[0]
    sec.page_width,sec.page_height=Cm(21),Cm(29.7)
    sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Cm(2.5)
    normal=doc.styles["Normal"]
    normal.font.name="Times New Roman"
    normal.font.size=Pt(11)
    normal.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),"Malgun Gothic")
    normal.paragraph_format.line_spacing=1.5
    normal.paragraph_format.space_after=Pt(5)
    normal.paragraph_format.widow_control=True
    for name,size in [("Heading 1",14),("Heading 2",12),("Title",19)]:
        style=doc.styles[name]
        style.font.color.rgb=RGBColor.from_string("182C3C")
        style.font.name="Times New Roman"
        style.font.size=Pt(size)
        style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),"Malgun Gothic")
        style.paragraph_format.keep_with_next=True
        style.paragraph_format.space_before=Pt(8 if name=="Heading 1" else 5)
    for name in ("Journal Caption","Journal Reference"):
        style=doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
        style.base_style=normal
        style.paragraph_format.space_after=Pt(4)
    ref=doc.styles["Journal Reference"]
    ref.paragraph_format.left_indent=Cm(.65)
    ref.paragraph_format.first_line_indent=Cm(-.65)
    footer=sec.footer.paragraphs[0]
    footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=OxmlElement("w:fldSimple")
    field.set(qn("w:instr"),"PAGE")
    footer._p.append(field)

    lines=BASE.with_suffix(".md").read_text(encoding="utf-8").splitlines()
    title=lines[0].lstrip("# ").strip()
    p=doc.add_paragraph()
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before=Pt(75)
    addtext(p,"**"+title+"**",19)
    for line in lines[1:]:
        if line.startswith("##"):
            break
        if not line:
            continue
        p=doc.add_paragraph()
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        if line.startswith("**Analysis"):
            p.paragraph_format.space_before=Pt(17)
        addtext(p,line,15 if line.startswith("**Analysis") else 11)
    doc.add_page_break()
    cursor=next(i for i,l in enumerate(lines) if l.startswith("## 국문 초록"))
    doc.core_properties.title=title
    doc.core_properties.author="Bonggeun Jung"
    english_title=next(line.strip("*") for line in lines if line.startswith("**Analysis"))
    is_reference=False
    while cursor<len(lines):
        line=lines[cursor].strip()
        cursor+=1
        if not line:
            continue
        if line.startswith("## "):
            heading=line[3:]
            if heading=="References":
                doc.add_page_break()
            if heading=="References":
                is_reference=True
            p=doc.add_paragraph(style="Heading 1")
            addtext(p,"**"+heading+"**",14)
            if heading=="Abstract":
                p=doc.add_paragraph()
                p.paragraph_format.keep_with_next=True
                addtext(p,"**"+english_title+"**",11)
        elif line.startswith("### "):
            addtext(doc.add_paragraph(style="Heading 2"),"**"+line[4:]+"**",12)
        elif line.startswith("|"):
            block=[line]
            while cursor<len(lines) and lines[cursor].startswith("|"):
                block.append(lines[cursor])
                cursor+=1
            make_table(doc,block)
        elif (match:=FIGURE.fullmatch(line)):
            caption,path=match.groups()
            p=doc.add_paragraph()
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next=True
            p.add_run().add_picture(str(OUT/path),width=Cm(14.8))
            p=doc.add_paragraph(style="Journal Caption")
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_together=True
            parts=caption.split(" / ",1)
            addtext(p,parts[0]+"\n"+parts[1])
        elif re.match(r"^(표|Table) \d+\.",line):
            p=doc.add_paragraph(style="Journal Caption")
            p.paragraph_format.keep_with_next=True
            addtext(p,"**"+line+"**")
        elif line.startswith("R(i,m,l)"):
            p=doc.add_paragraph()
            p.paragraph_format.tab_stops.add_tab_stop(Cm(16),WD_TAB_ALIGNMENT.RIGHT)
            addtext(p,line.split("\u3000")[0]+"\t(1)")
        else:
            p=doc.add_paragraph(style="Journal Reference" if is_reference else "Normal")
            addtext(p,line)
    path=BASE.with_suffix(".docx")
    doc.save(path)
    return path


def export_pdf(source):
    import win32com.client
    word=win32com.client.DispatchEx("Word.Application")
    word.Visible=False
    word.DisplayAlerts=0
    handle=None
    try:
        handle=word.Documents.Open(str(source),ReadOnly=True,AddToRecentFiles=False,Visible=False)
        handle.Repaginate()
        handle.ExportAsFixedFormat(str(BASE.with_suffix(".pdf")),17)
    finally:
        if handle is not None:
            handle.Close(False)
        word.Quit()


if __name__=="__main__":
    export_pdf(create_docx())
