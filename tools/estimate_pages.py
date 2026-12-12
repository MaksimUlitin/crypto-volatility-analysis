# Оценка разбиения docx на страницы по метрикам шрифта Times New Roman (без Word/LibreOffice).
# Нужна, чтобы заранее проставить номера страниц в содержании; Word всё равно пересчитает их сам.
import sys, docx
from PIL import ImageFont
from docx.shared import Emu
F="/System/Library/Fonts/Supplemental/Times New Roman.ttf"
fonts={}
def font(sz, mono=False):
    k=(sz,mono)
    if k not in fonts: fonts[k]=ImageFont.truetype("/System/Library/Fonts/Supplemental/Courier New.ttf" if mono else F, int(sz*20))
    return fonts[k]
def nlines(text, width_pt, sz, first=0, mono=False):
    f=font(sz,mono); sc=1/20
    words=text.split(' '); lines=1; cur=first
    for w in words:
        wl=f.getlength(w+' ')*sc
        if cur+wl>width_pt and cur>0: lines+=1; cur=wl
        else: cur+=wl
    return lines
def estimate(path):
  global y,page
  d=docx.Document(path)
  W=17*28.35; H=25.7*28.35
  pages=[]; y=0; page=1
  heads={}
  body=d.element.body
  from docx.table import Table
  from docx.text.paragraph import Paragraph
  def newpage():
      global y,page; page+=1; y=0
  for el in body.iterchildren():
      tag=el.tag.split('}')[1]
      if tag=='p':
          p=Paragraph(el,d)
          if 'w:br' in el.xml and 'type="page"' in el.xml: newpage(); continue
          if el.xpath('.//w:drawing'):
              ext=el.xpath('.//wp:extent')[0]; h=int(ext.get('cy'))/12700+8
              if y+h>H: newpage()
              y+=h; continue
          t=p.text
          runs=p.runs; sz=(runs[0].font.size.pt if runs and runs[0].font.size else 14)
          mono=bool(runs and runs[0].font.name=='Courier New')
          ls=p.paragraph_format.line_spacing or 1.5
          if p.style.name.startswith('Heading'): ls=1.5
          lh=sz*1.15*ls
          ind=35.4 if (p.paragraph_format.first_line_indent is None or p.paragraph_format.first_line_indent>0) else 0
          n=nlines(t,W,sz,ind,mono) if t else 1
          extra=(p.paragraph_format.space_before.pt if p.paragraph_format.space_before else 0)+(p.paragraph_format.space_after.pt if p.paragraph_format.space_after else 0)
          if p.style.name.startswith('Heading'):
              heads[t]=page; extra+=12
          h=n*lh+extra
          while y+h>H:
              fit=int((H-y)//lh); h-=fit*lh; newpage()
          y+=h
      elif tag=='tbl':
          t=Table(el,d)
          for r in t.rows:
              cw=W/len(r.cells)-10
              h=max(nlines(c.text,cw,12) for c in r.cells)*12*1.15+6
              if y+h>H: newpage()
              y+=h

  return page, heads

if __name__=='__main__':
    n,h=estimate(sys.argv[1]); print('pages',n)
    for k,v in h.items(): print(v,k[:70])
