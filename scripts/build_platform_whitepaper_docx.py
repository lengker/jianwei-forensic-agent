"""Export `docs/平台系统架构与多场景部署方案详解.md` into a formatted Word `.docx` document."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "docs" / "平台系统架构与多场景部署方案详解.md"
OUT_DOCX = ROOT / "docs" / "鉴微知著-平台系统搭建与多场景部署全案说明.docx"
FIG_ARCH = ROOT / "docs" / "proposal_figures_2026" / "fig16_system_six_layer_architecture.png"
FIG_UI = ROOT / "docs" / "proposal_figures_2026" / "fig09_jianwei_platform_ui_showcase.png"


def set_run_font(run, font_cn: str = "微软雅黑", font_en: str = "Times New Roman", size_pt: float = 11.0, bold: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = font_en
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), font_cn)


def add_rich_text(p, text: str, size_pt: float = 10.5, font_cn: str = "宋体") -> None:
    parts = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2])
            set_run_font(r, font_cn=font_cn, size_pt=size_pt, bold=True, color=RGBColor(20, 35, 70))
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1])
            set_run_font(r, font_cn="Consolas", font_en="Consolas", size_pt=size_pt - 0.5, color=RGBColor(145, 35, 45))
        else:
            r = p.add_run(part.replace("<br>", "\n"))
            set_run_font(r, font_cn=font_cn, size_pt=size_pt)


def style_table(tbl) -> None:
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="1F3A60"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="1F3A60"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        "</w:tblBorders>"
    )
    tbl._tbl.tblPr.append(borders)


def main() -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    in_code = False
    table_buf = []

    def flush_table():
        nonlocal table_buf
        if not table_buf:
            return
        rows_parsed = []
        for raw in table_buf:
            cells = [c.strip() for c in raw.strip().strip("|").split("|")]
            if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                continue
            rows_parsed.append(cells)
        table_buf = []
        if len(rows_parsed) < 2:
            return
        n_cols = max(len(r) for r in rows_parsed)
        tbl = doc.add_table(rows=len(rows_parsed), cols=n_cols)
        style_table(tbl)
        for ri, r_cells in enumerate(rows_parsed):
            for ci in range(n_cols):
                txt = r_cells[ci] if ci < len(r_cells) else ""
                cell = tbl.cell(ri, ci)
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.space_after = Pt(3)
                if ri == 0:
                    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="1E3A5F"/>')
                    cell._tc.get_or_add_tcPr().append(shd)
                    run = p.add_run(re.sub(r"\*\*|`", "", txt).replace("<br>", "\n"))
                    set_run_font(run, font_cn="黑体", size_pt=9.5, bold=True, color=RGBColor(255, 255, 255))
                else:
                    if ri % 2 == 0:
                        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>')
                        cell._tc.get_or_add_tcPr().append(shd)
                    add_rich_text(p, txt, size_pt=9.0, font_cn="宋体")
        doc.add_paragraph()

    for line in lines:
        s = line.strip()
        if s.startswith("```"):
            flush_table()
            if not in_code and "mermaid" in s and FIG_ARCH.exists() and not getattr(main, "_arch_inserted", False):
                main._arch_inserted = True  # type: ignore[attr-defined]
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.add_run().add_picture(str(FIG_ARCH), width=Inches(6.3))
                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r_cap = p_cap.add_run("图1 “鉴微知著”平台六层系统总体架构、多模态算子池与层间数据契约")
                set_run_font(r_cap, font_cn="黑体", size_pt=9.5, bold=True, color=RGBColor(51, 65, 85))
            in_code = not in_code
            continue
        if in_code:
            continue

        if s.startswith("|") and s.endswith("|"):
            table_buf.append(s)
            continue
        else:
            flush_table()

        if not s or s == "---":
            continue

        if s.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(12)
            r = p.add_run(s[2:].strip())
            set_run_font(r, font_cn="黑体", size_pt=16.5, bold=True, color=RGBColor(15, 35, 68))
            if FIG_UI.exists():
                p_u = doc.add_paragraph()
                p_u.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_u.add_run().add_picture(str(FIG_UI), width=Inches(6.3))
                p_uc = doc.add_paragraph()
                p_uc.alignment = WD_ALIGN_PARAGRAPH.CENTER
                rc = p_uc.add_run("图0 “鉴微知著”多模态内容真伪鉴定与篡改溯源工作台实机运行界面")
                set_run_font(rc, font_cn="黑体", size_pt=9.5, bold=True, color=RGBColor(51, 65, 85))
        elif s.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(s[3:].strip())
            set_run_font(r, font_cn="黑体", size_pt=13.5, bold=True, color=RGBColor(22, 53, 96))
        elif s.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(s[4:].strip())
            set_run_font(r, font_cn="黑体", size_pt=11.5, bold=True, color=RGBColor(30, 64, 115))
        elif s.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.right_indent = Inches(0.25)
            p.paragraph_format.space_after = Pt(8)
            add_rich_text(p, s[2:].strip(), size_pt=10.0, font_cn="楷体")
        elif re.match(r"^(\d+\.|-)\s+", s):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.35
            add_rich_text(p, s, size_pt=10.5, font_cn="宋体")
        else:
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Inches(0.3)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.4
            add_rich_text(p, s, size_pt=10.5, font_cn="宋体")

    flush_table()
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Saved Word whitepaper -> {OUT_DOCX} ({OUT_DOCX.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
