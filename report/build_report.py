"""Build the Russian three-hypothesis report from its editable Markdown source."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import re

from matplotlib import get_data_path
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

HERE = Path(__file__).resolve().parent
WIDTH = 170 * mm
INK = colors.HexColor("#17212b")
ACCENT = colors.HexColor("#234d66")
MUTED = colors.HexColor("#58656f")
RULE = colors.HexColor("#d9e1e6")


def register_fonts():
    directory = Path(get_data_path()) / "fonts" / "ttf"
    for name, filename in [
        ("Body", "DejaVuSerif.ttf"),
        ("Body-Bold", "DejaVuSerif-Bold.ttf"),
        ("Body-Italic", "DejaVuSerif-Italic.ttf"),
        ("Body-BoldItalic", "DejaVuSerif-BoldItalic.ttf"),
        ("Sans", "DejaVuSans.ttf"),
        ("Sans-Bold", "DejaVuSans-Bold.ttf"),
        ("Mono", "DejaVuSansMono.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(name, str(directory / filename)))
    pdfmetrics.registerFontFamily(
        "Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic"
    )
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold")


def styles():
    return {
        "title": ParagraphStyle(
            "Title",
            fontName="Sans-Bold",
            fontSize=22,
            leading=27,
            textColor=INK,
            spaceAfter=12,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            fontName="Sans",
            fontSize=10.4,
            leading=15,
            textColor=MUTED,
            spaceAfter=9,
        ),
        "h1": ParagraphStyle(
            "H1",
            fontName="Sans-Bold",
            fontSize=15.3,
            leading=20,
            textColor=ACCENT,
            spaceBefore=0,
            spaceAfter=10,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            fontName="Sans-Bold",
            fontSize=11.2,
            leading=15.2,
            textColor=INK,
            spaceBefore=7,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            fontName="Body",
            fontSize=10.1,
            leading=13.6,
            textColor=INK,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "Small",
            fontName="Body",
            fontSize=8.5,
            leading=11.6,
            textColor=MUTED,
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "Caption",
            fontName="Sans",
            fontSize=8.5,
            leading=11.6,
            textColor=MUTED,
            spaceBefore=4,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "cell": ParagraphStyle(
            "Cell",
            fontName="Sans",
            fontSize=8.15,
            leading=10.7,
            textColor=INK,
            spaceAfter=0,
        ),
        "thead": ParagraphStyle(
            "TableHeading",
            fontName="Sans-Bold",
            fontSize=8.1,
            leading=10.7,
            textColor=INK,
            spaceAfter=0,
        ),
        "formula": ParagraphStyle(
            "Formula",
            fontName="Sans",
            fontSize=10.2,
            leading=15,
            textColor=INK,
            alignment=TA_CENTER,
            spaceBefore=5,
            spaceAfter=9,
        ),
    }


def inline(text):
    text = escape(text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<link href="\2" color="#234d66">\1</link>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r'<font name="Mono" size="8.5">\1</font>', text)
    return text


def formula(text):
    text = inline(text)
    replacements = {
        "x_(l+1)": "x<sub>l+1</sub>",
        "w_l^T": "w<sub>l</sub><super>T</super>",
        "x_l": "x<sub>l</sub>",
        "x0": "x<sub>0</sub>",
        "W_l": "W<sub>l</sub>",
        "b_l": "b<sub>l</sub>",
        "E_i": "E<sub>i</sub>",
        "V_i^T": "V<sub>i</sub><super>T</super>",
        "U_i": "U<sub>i</sub>",
        "C_i": "C<sub>i</sub>",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def make_table(lines, style):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    rows = [row for row in rows if not all(re.fullmatch(r":?-{2,}:?", cell) for cell in row)]
    count = len(rows[0])
    if any(len(row) != count for row in rows):
        raise ValueError("Inconsistent table column count")
    if count == 2:
        widths = [49 * mm, 121 * mm]
    elif count == 3:
        widths = (
            [34 * mm, 25 * mm, 111 * mm]
            if rows[0][0] == "Серия"
            else [61 * mm, 54.5 * mm, 54.5 * mm]
        )
    elif count == 4:
        if rows[0][0] == "Split":
            widths = [18 * mm, 47 * mm, 52.5 * mm, 52.5 * mm]
        elif rows[0][0] == "Сравнение":
            widths = [62 * mm, 25 * mm, 41.5 * mm, 41.5 * mm]
        else:
            widths = [47 * mm, 47 * mm, 47 * mm, 29 * mm]
    elif count == 5:
        widths = [26 * mm, 35 * mm, 43 * mm, 43 * mm, 23 * mm]
    else:
        widths = [WIDTH / count] * count
    contents = [
        [Paragraph(inline(cell), style["thead" if index == 0 else "cell"]) for cell in row]
        for index, row in enumerate(rows)
    ]
    table = Table(contents, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf0f3")),
                ("LINEABOVE", (0, 0), (-1, 0), 0.7, ACCENT),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, ACCENT),
                ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8f9")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return KeepTogether([table, Spacer(1, 5)])


def parse(markdown, style):
    story = []
    lines = markdown.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line == "<!-- PAGEBREAK -->":
            story.append(PageBreak())
        elif line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), style["title"]))
        elif line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), style["h1"]))
        elif line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), style["h2"]))
        elif line.startswith("| "):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            story.append(make_table(table_lines, style))
            continue
        elif line.startswith("SUBTITLE: "):
            story.append(Paragraph(inline(line[10:]), style["subtitle"]))
        elif line.startswith("CAPTION: "):
            story.append(Paragraph(inline(line[9:]), style["caption"]))
        elif line.startswith("FORMULA: "):
            story.append(Paragraph(formula(line[9:]), style["formula"]))
        elif line.startswith("NOTE: "):
            story.append(Paragraph(inline(line[6:]), style["small"]))
        elif line == "---":
            story.extend([HRFlowable(width="100%", thickness=0.5, color=RULE), Spacer(1, 9)])
        else:
            paragraph = [line]
            while index + 1 < len(lines) and lines[index + 1].strip():
                candidate = lines[index + 1].strip()
                if candidate.startswith(
                    ("#", "|", "<!--", "CAPTION:", "FORMULA:", "NOTE:", "SUBTITLE:")
                ):
                    break
                index += 1
                paragraph.append(candidate)
            story.append(Paragraph(inline(" ".join(paragraph)), style["body"]))
        index += 1
    return story


def page_chrome(canvas, document):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(20 * mm, height - 16 * mm, width - 20 * mm, height - 16 * mm)
    canvas.line(20 * mm, 15 * mm, width - 20 * mm, 15 * mm)
    canvas.setFont("Sans", 7.3)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, height - 12 * mm, "DCN V2 на MovieLens-1M")
    canvas.drawRightString(width - 20 * mm, height - 12 * mm, "МФТИ × Сбер | 9 декабря 2026")
    canvas.drawString(20 * mm, 10 * mm, "Рабочая версия для авторской вычитки")
    canvas.drawRightString(width - 20 * mm, 10 * mm, f"{document.page} / 8")
    canvas.restoreState()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "REPORT.md")
    parser.add_argument("--output", type=Path, default=HERE / "dcn_v2_report.pdf")
    args = parser.parse_args()
    markdown = args.source.read_text(encoding="utf-8")
    if markdown.count("<!-- PAGEBREAK -->") != 7:
        raise ValueError("The report source must define exactly eight reviewed pages")
    if any(character in markdown for character in "\u2010\u2011\u2012\u2013\u2014"):
        raise ValueError("Use ASCII hyphens in the report source")
    register_fonts()
    document = SimpleDocTemplate(
        str(args.output),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=22 * mm,
        bottomMargin=19 * mm,
        title="DCN V2 на MovieLens-1M: три гипотезы",
        author="Дмитрий Авербух; Иван Эйдлин",
        subject="Репликация с EMA, распределение rank и регуляризация эмбеддингов",
    )
    document.build(parse(markdown, styles()), onFirstPage=page_chrome, onLaterPages=page_chrome)
    reader = PdfReader(args.output)
    if len(reader.pages) != 8:
        raise ValueError(f"Expected 8 pages; rendered {len(reader.pages)}. Review page fit.")
    print(
        f"Built {args.output}: {len(reader.pages)} pages. Render and inspect every page before delivery."
    )


if __name__ == "__main__":
    main()
