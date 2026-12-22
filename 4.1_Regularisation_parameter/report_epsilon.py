from pathlib import Path
import csv
from reportlab.pdfgen.canvas import Canvas
import pypdfium2 as pdf
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'summary.csv').open()))
assert all(r['tol']=='0.001' for r in rows)
out=root.parent/'figures/porto-epsilon.pdf'
c=Canvas(str(out),pagesize=(600,230))
c.setTitle('Porto Taxi | Zero initialisation at different regularisation parameters')
def text(x,y,s,size=12,font='Times-Roman',color='#202833'):
 c.setFillColor(color);c.setFont(font,size);c.drawCentredString(x,y,s)
for i,(key,title,limit) in enumerate([('whole_ms','(a) Overall runtime (s)',100),('cost','(b) Transportation cost (km²)',7)]):
 left=34+i*300
 text(left+119,211,title,14,'Times-Bold')
 for t in (range(0,101,20) if not i else range(0,8)):
  y=43+145*t/limit
  c.setStrokeColor('#ced4da' if t else '#343b43');c.setLineWidth(.5);c.line(left,y,left+252,y)
  text(left-15,y-4,str(t),11)
 for j,r in enumerate(rows):
  x=left+21+j*42
  col='#145b90' if j==2 else '#424951'
  text(x,28,r['eps'],12,'Times-Bold' if j==2 else 'Times-Roman',col)
  if int(r['passes'])!=3:
   text(x,55,'N/A',11,'Times-Italic');continue
  val=float(r[key])/(1 if i else 1000)
  h=145*val/limit
  c.setFillColor(col);c.rect(x-12,43,24,h,fill=1,stroke=0)
  text(x,48+h,format(val,'.3f' if i else '.2f'),11,'Times-Bold' if j==2 else 'Times-Roman',col)
 text(left+126,7,'Regularisation parameter (km²)')
c.save()
doc=pdf.PdfDocument(str(out));doc[0].render(scale=2).to_pil().save(out.with_suffix('.png'))
