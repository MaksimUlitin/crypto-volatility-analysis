"""Сборка пояснительной записки (.docx) из report_content_1.py и report_content_2.py.

Запуск: python tools/build_report.py [путь_к_docx]
Оформление: TNR 14, интервал 1,5, отступ 1,25 см, поля 30/10/20/20 мм,
номера страниц внизу по центру со 2-й страницы, подстрочные сноски,
названия таблиц над таблицами, подписи рисунков под рисунками.
"""
import re
import sys
import zipfile
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from report_content_1 import INTRO, CH1  # noqa: E402
from report_content_2 import CH2, CONCLUSION, REFERENCES, APPENDICES  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "Пояснительная_записка_Улитин_ИД24-1.docx"
FIG = ROOT / "figures"
FONT = "Times New Roman"
STUDENT = "Улитин М.Д."
TOPIC = "Анализ данных криптовалютного рынка для обнаружения волатильных паттернов и корреляций"

FOOTNOTES = []  # тексты сносок по порядку
FN_RE = re.compile(r"\[\^\s*(.+?)\s*\^\]")


# ---------- базовые стили ----------
def set_font(run_or_style, size=14, bold=None, name=FONT):
    f = run_or_style.font
    f.name = name
    f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    f.italic = False
    f.underline = False
    f.color.rgb = RGBColor(0, 0, 0)
    el = run_or_style.element if hasattr(run_or_style, "element") else run_or_style._element
    rpr = el.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), name)


def pf(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=1.25, spacing=1.5, before=0, after=0, keep=False):
    f = p.paragraph_format
    f.alignment = align
    f.first_line_indent = Cm(indent) if indent else Cm(0)
    f.line_spacing = spacing
    f.space_before = Pt(before)
    f.space_after = Pt(after)
    if keep:
        f.keep_with_next = True
    return p


def setup_styles(doc):
    st = doc.styles["Normal"]
    set_font(st, 14)
    pf_ = st.paragraph_format
    pf_.line_spacing = 1.5
    pf_.space_after = Pt(0)
    pf_.space_before = Pt(0)
    pf_.first_line_indent = Cm(1.25)
    pf_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf_.widow_control = True
    for name, align in (("Heading 1", WD_ALIGN_PARAGRAPH.CENTER), ("Heading 2", WD_ALIGN_PARAGRAPH.JUSTIFY)):
        h = doc.styles[name]
        set_font(h, 14, bold=True)
        f = h.paragraph_format
        f.alignment = align
        f.line_spacing = 1.5
        f.first_line_indent = Cm(0) if name == "Heading 1" else Cm(1.25)
        f.space_before = Pt(0)
        f.space_after = Pt(12)
        f.keep_with_next = True
    for i in (1, 2):
        try:
            t = doc.styles[f"TOC {i}"]
        except KeyError:
            t = doc.styles.add_style(f"TOC {i}", 1)
        set_font(t, 14)
        f = t.paragraph_format
        f.first_line_indent = Cm(0)
        f.left_indent = Cm(0 if i == 1 else 0.75)
        f.line_spacing = 1.5
        f.alignment = WD_ALIGN_PARAGRAPH.LEFT


# ---------- поля и колонтитулы ----------
def add_field(paragraph, instr, placeholder=""):
    r = paragraph.add_run()
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "begin"); r._r.append(fc)
    r2 = paragraph.add_run()
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {instr} "; r2._r.append(it)
    r3 = paragraph.add_run()
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "separate"); r3._r.append(fc)
    r4 = paragraph.add_run(placeholder)
    r5 = paragraph.add_run()
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "end"); r5._r.append(fc)
    for r in (r, r2, r3, r4, r5):
        set_font(r, 14)
    return paragraph


def setup_section(doc):
    s = doc.sections[0]
    s.page_height, s.page_width = Cm(29.7), Cm(21.0)
    s.left_margin, s.right_margin = Cm(3.0), Cm(1.0)
    s.top_margin, s.bottom_margin = Cm(2.0), Cm(2.0)
    s.different_first_page_header_footer = True
    fp = s.footer.paragraphs[0]
    pf(fp, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, spacing=1.0)
    add_field(fp, "PAGE", "2")


# ---------- текст со сносками ----------
def add_footnote_ref(p, text):
    FOOTNOTES.append(text)
    fid = len(FOOTNOTES)  # id 1.. ; -1 и 0 зарезервированы под разделители
    r = p.add_run()
    set_font(r, 14)
    rpr = r._r.get_or_add_rPr()
    va = OxmlElement("w:vertAlign"); va.set(qn("w:val"), "superscript"); rpr.append(va)
    ref = OxmlElement("w:footnoteReference"); ref.set(qn("w:id"), str(fid))
    r._r.append(ref)


def add_rich(p, text, size=14, bold=False):
    pos = 0
    for m in FN_RE.finditer(text):
        if m.start() > pos:
            set_font(p.add_run(text[pos:m.start()]), size, bold)
        add_footnote_ref(p, m.group(1))
        pos = m.end()
    if pos < len(text):
        set_font(p.add_run(text[pos:]), size, bold)
    return p


def para(doc, text, **kw):
    p = doc.add_paragraph()
    pf(p, **kw)
    return add_rich(p, text)


def page_break(doc):
    p = doc.add_paragraph()
    pf(p, indent=0, spacing=1.0)
    p.add_run().add_break(WD_BREAK.PAGE)


def heading(doc, text, level, new_page=False):
    if new_page:
        page_break(doc)
    h = doc.add_paragraph(style=f"Heading {level}")
    run = h.add_run(text.upper() if level == 1 else text)
    set_font(run, 14, bold=True)
    return h


# ---------- таблицы, рисунки, код ----------
def cell_text(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT):
    p = cell.paragraphs[0]
    pf(p, align=align, indent=0, spacing=1.0)
    add_rich(p, str(text), size=12, bold=bold)


def table(doc, caption, header, rows):
    cp = doc.add_paragraph()
    pf(cp, align=WD_ALIGN_PARAGRAPH.LEFT, indent=0, before=6, keep=True)
    set_font(cp.add_run(caption), 14)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, h in zip(t.rows[0].cells, header):
        cell_text(c, h, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    trpr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trpr.append(th)
    for row in rows:
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            cell_text(c, v)
    after = doc.add_paragraph()
    pf(after, indent=0, spacing=1.0)


def figure(doc, fname, caption):
    path = FIG / fname
    p = doc.add_paragraph()
    pf(p, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, spacing=1.0, before=6, keep=True)
    from PIL import Image
    w, h = Image.open(path).size
    width = min(16.0, 11.0 * w / h)  # высокие рисунки ограничиваем 11 см по высоте
    p.add_run().add_picture(str(path), width=Cm(width))
    c = doc.add_paragraph()
    pf(c, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, after=6)
    set_font(c.add_run(caption), 14)


def code(doc, text):
    for line in text.rstrip("\n").split("\n"):
        p = doc.add_paragraph()
        pf(p, align=WD_ALIGN_PARAGRAPH.LEFT, indent=0, spacing=1.0)
        set_font(p.add_run(line if line else " "), 10, name="Courier New")
    pf(doc.add_paragraph(), indent=0, spacing=1.0)


def render(doc, blocks, first_h1_new_page=True):
    for b in blocks:
        kind = b[0]
        if kind == "h1":
            heading(doc, b[1], 1, new_page=first_h1_new_page)
        elif kind == "h2":
            heading(doc, b[1], 2)
        elif kind == "p":
            para(doc, b[1])
        elif kind == "list":
            for item in b[1]:
                para(doc, "– " + item)
        elif kind == "table":
            table(doc, b[1], b[2], b[3])
        elif kind == "fig":
            figure(doc, b[1], b[2])
        elif kind == "code":
            code(doc, b[1])
        elif kind == "appendix":
            page_break(doc)
            h = doc.add_paragraph(style="Heading 1")
            set_font(h.add_run(b[1]), 14, bold=True)
            h.paragraph_format.space_after = Pt(0)
            t = doc.add_paragraph()
            pf(t, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, after=12)
            set_font(t.add_run(b[2]), 14, bold=True)
        else:
            raise ValueError(kind)


# ---------- титульный лист ----------
def title_page(doc):
    def line(text, align=WD_ALIGN_PARAGRAPH.CENTER, bold=False, size=14, before=0, after=0, left=0):
        p = doc.add_paragraph()
        pf(p, align=align, indent=0, spacing=1.0, before=before, after=after)
        if left:
            p.paragraph_format.left_indent = Cm(left)
        set_font(p.add_run(text), size, bold)
        return p

    line("Федеральное государственное бюджетное образовательное учреждение")
    line("высшего образования")
    line("«ФИНАНСОВЫЙ УНИВЕРСИТЕТ ПРИ ПРАВИТЕЛЬСТВЕ")
    line("РОССИЙСКОЙ ФЕДЕРАЦИИ»", after=24)
    line("Кафедра информационных технологий", after=120)
    line("Пояснительная записка к курсовому проекту", bold=True)
    line("по дисциплине «Технологии обработки больших данных»", after=12)
    line(f"на тему: «{TOPIC}»", bold=True, after=96)
    L = 8.5
    line("Выполнил:", align=WD_ALIGN_PARAGRAPH.LEFT, left=L)
    line("студент группы ИД24-1", align=WD_ALIGN_PARAGRAPH.LEFT, left=L)
    line("факультета информационных технологий", align=WD_ALIGN_PARAGRAPH.LEFT, left=L)
    line("и анализа больших данных", align=WD_ALIGN_PARAGRAPH.LEFT, left=L)
    line(f"______________ {STUDENT}", align=WD_ALIGN_PARAGRAPH.LEFT, left=L, before=6, after=18)
    line("Научный руководитель:", align=WD_ALIGN_PARAGRAPH.LEFT, left=L)
    line("доцент, к.ф.-м.н. Рычаго М.Е.", align=WD_ALIGN_PARAGRAPH.LEFT, left=L)
    line("______________________________", align=WD_ALIGN_PARAGRAPH.LEFT, left=L, before=6)
    # прижимаем год к низу страницы
    p = line("2026 г.", before=110)
    p.paragraph_format.page_break_before = False


# ---------- содержание ----------
def toc(doc, entries, pages=None):
    page_break(doc)
    h = doc.add_paragraph()
    pf(h, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, after=12)
    set_font(h.add_run("СОДЕРЖАНИЕ"), 14, bold=True)
    # поле TOC: Word пересчитывает его при открытии (updateFields в settings).
    # Внутрь поля кладём готовые строки, чтобы содержание было видно и без пересчёта.
    p = doc.add_paragraph(style="TOC 1")
    r = p.add_run(); fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "begin"); fc.set(qn("w:dirty"), "true"); r._r.append(fc)
    r = p.add_run(); it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = ' TOC \\o "1-2" \\h \\z \\u '; r._r.append(it)
    r = p.add_run(); fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "separate"); r._r.append(fc)
    first = True
    for level, text in entries:
        q = p if first else doc.add_paragraph(style=f"TOC {level}")
        first = False
        tabs = q.paragraph_format.tab_stops
        from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
        tabs.add_tab_stop(Cm(17.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        label = text
        num = (pages or {}).get(text)
        set_font(q.add_run(label + (f"\t{num}" if num else "")), 14)
        last = q
    r = last.add_run(); fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "end"); r._r.append(fc)


def toc_entries():
    out = []
    for blocks in (INTRO, CH1, CH2, CONCLUSION):
        for b in blocks:
            if b[0] == "h1":
                out.append((1, b[1].upper()))
            elif b[0] == "h2":
                out.append((2, b[1]))
    out.append((1, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ"))
    for b in APPENDICES:
        if b[0] == "appendix":
            out.append((1, f"{b[1]}"))
    return out


# ---------- сноски: дописываем часть footnotes.xml после сохранения ----------
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def footnotes_xml():
    def esc(s):
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    rf = (f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:cs="{FONT}" w:eastAsia="{FONT}"/>')
    parts = [
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:footnotes xmlns:w="{W}">',
        '<w:footnote w:type="separator" w:id="-1"><w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr><w:r><w:separator/></w:r></w:p></w:footnote>',
        '<w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr><w:r><w:continuationSeparator/></w:r></w:p></w:footnote>',
    ]
    for i, t in enumerate(FOOTNOTES, 1):
        parts.append(
            f'<w:footnote w:id="{i}"><w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>'
            f'<w:r><w:rPr>{rf}<w:sz w:val="20"/><w:vertAlign w:val="superscript"/></w:rPr><w:footnoteRef/></w:r>'
            f'<w:r><w:rPr>{rf}<w:sz w:val="20"/></w:rPr><w:t xml:space="preserve"> {esc(t)}</w:t></w:r></w:p></w:footnote>'
        )
    parts.append("</w:footnotes>")
    return "".join(parts)


def inject_footnotes(path):
    tmp = path.with_suffix(".tmp.docx")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                s = data.decode()
                if "footnotes.xml" not in s:
                    s = s.replace("</Types>", '<Override PartName="/word/footnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/></Types>')
                data = s.encode()
            elif item.filename == "word/_rels/document.xml.rels":
                s = data.decode()
                if "footnotes.xml" not in s:
                    s = s.replace("</Relationships>", '<Relationship Id="rIdFootnotes1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" Target="footnotes.xml"/></Relationships>')
                data = s.encode()
            elif item.filename == "word/settings.xml":
                s = data.decode()
                if "w:footnotePr" not in s:
                    fpr = '<w:footnotePr><w:footnote w:id="-1"/><w:footnote w:id="0"/></w:footnotePr>'
                    # footnotePr по схеме идёт перед endnotePr/compat; ставим перед compat
                    s = s.replace("<w:compat", fpr + "<w:compat", 1) if "<w:compat" in s else s.replace("</w:settings>", fpr + "</w:settings>")
                if "w:updateFields" not in s:
                    s = s.replace("</w:settings>", '<w:updateFields w:val="true"/></w:settings>')
                data = s.encode()
            elif item.filename == "word/footnotes.xml":
                continue
            zout.writestr(item, data)
        zout.writestr("word/footnotes.xml", footnotes_xml())
    tmp.replace(path)


def build(pages=None):
    FOOTNOTES.clear()
    doc = Document()
    setup_styles(doc)
    setup_section(doc)
    # убрать пустой первый абзац шаблона
    body = doc.element.body
    for p in list(body.iterchildren(qn("w:p"))):
        body.remove(p)

    title_page(doc)
    toc(doc, toc_entries(), pages)
    render(doc, INTRO)
    render(doc, CH1)
    render(doc, CH2)
    render(doc, CONCLUSION)

    heading(doc, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ", 1, new_page=True)
    for i, ref in enumerate(REFERENCES, 1):
        p = doc.add_paragraph()
        pf(p)
        set_font(p.add_run(f"{i}. {ref}"), 14)

    render(doc, APPENDICES)
    doc.save(OUT)
    inject_footnotes(OUT)


def main():
    from estimate_pages import estimate
    build()
    _, heads = estimate(str(OUT))
    build(heads)  # второй проход: номера страниц в содержании
    total, _ = estimate(str(OUT))
    print(f"Оценка объёма: {total} стр. всего")

    print(f"Сохранено: {OUT}; сносок: {len(FOOTNOTES)}")


if __name__ == "__main__":
    main()
