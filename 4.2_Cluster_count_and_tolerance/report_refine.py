from pathlib import Path
import csv
from reportlab.pdfgen.canvas import Canvas
import pypdfium2 as pdf
p=Path(__file__).resolve().parent
rows=[r for r in csv.DictReader((p/'summary.csv').open()) if float(r['full'])==.001]
assert len(rows)==61 and all(int(r['passes'])==3 for r in rows)
out=p.parent/'figures/porto-refine.pdf'
c=Canvas(str(out),pagesize=(680,252))
c.setTitle('Porto Taxi | Median overall runtime (s)')
def txt(x,y,s,size=12,b=False,color='#192434'):
 c.setFillColor(color);c.setFont('Times-Bold' if b else 'Times-Roman',size);c.drawCentredString(x,y,s)
base=float(next(r for r in rows if r['method']=='zero')['whole_ms'])/1000
for j,m in enumerate(['direct','soft']):
 x=45+340*j
 txt(x+132,232,['(a) Direct cluster assignment','(b) Soft weighted c-transform'][j],15,True)
 txt(x+140,211,'Coarse stopping tolerance',13)
 txt(x-22,191,'K',13,True)
 for i,t in enumerate(['0.00001','0.00005','0.0001','0.0002','0.0005']):txt(x+28+56*i,191,t)
 rr=[r for r in rows if r['method']==m]
 best=min(float(r['whole_ms']) for r in rr)
 for k,K in enumerate([300,400,500,600,750,1000]):
  y=160-25*k
  txt(x-22,y+8,str(K))
  for i,t in enumerate([.00001,.00005,.0001,.0002,.0005]):
   r=next(r for r in rr if int(r['K'])==K and float(r['tolerance'])==t)
   v=float(r['whole_ms']);win=v==best
   if win or (K==500 and j):print(m,K,t,v,r['init_ms'],r['updates'])
   a=1-(v-best)/(max(float(q['whole_ms']) for q in rr)-best)
   c.setFillColorRGB(.93-.85*a,.96-.63*a,1-.46*a)
   c.rect(x+56*i,y,55,24,stroke=0,fill=1)
   if win:
    c.setLineWidth(1.3);c.setStrokeColor('black');c.rect(x+56*i,y,55,24,stroke=1,fill=0)
   txt(x+27.5+56*i,y+8,f'{v/1000:.3f}',12,win,'white' if a>.57 else '#152337')
 c.setFillColor('#343c46');c.rect(x,5,279,24,fill=1,stroke=0)
 txt(x+140,13,f'Zero initialisation: {base:.3f} s',13,True,'white')
c.save()
doc=pdf.PdfDocument(str(out));doc[0].render(scale=1.5).to_pil().save(out.with_suffix('.png'))
