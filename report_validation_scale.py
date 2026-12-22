import csv,math
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
import pypdfium2 as pdf
p=Path(__file__).resolve().parent
ks=[0,800,900,750,500]
names=['Zero','Grid direct 800','Grid soft 900','Grid soft 750','K-means soft 500']
cols=['#22252a','#b06926','#145c9b','#148473','#89599c']
def txt(x,y,s,b=False,size=12):
 c.setFont('Times-Bold' if b else 'Times-Roman',size);c.setFillColor('#192434');c.drawCentredString(x,y,s)
def line(x,y,u,v,col='#ccd3d9',w=.5):
 c.setStrokeColor(col);c.setLineWidth(w);c.line(x,y,u,v)
for mode,folder in enumerate(['4.4_Validation_and_accuracy','4.5_Scalability']):
 data={(r['sample'],float(r['full']),int(r['K'])):r for r in csv.DictReader((p/folder/'summary.csv').open())}
 print(sorted(set(int(r['updates']) for (s,t,k),r in data.items() if t==.0001 and k==750)))
 out=p/'figures'/('porto-scale.pdf' if mode else 'porto-validation.pdf')
 c=Canvas(str(out),pagesize=(680,294))
 for x,n,col in zip([28,114,254,388,526],names,cols):
  c.setFillColor(col);c.rect(x,273,11,11,stroke=0,fill=1);txt(x+18+c.stringWidth(n,'Times-Roman',13)/2,274,n,False,13)
 for j in range(2):
  l=43+337*j
  speed=mode and j
  txt(l+135,238,['(a) Overall runtime (s, log scale)','(b) Speedup over zero initialisation'][j] if mode else ['(a) Full tolerance = 0.001','(b) Full tolerance = 0.0001'][j],True,14)
  def y(v):return 48+181*(v/50 if speed else (math.log10(v)+1)/3.2)
  for tick in ([0,10,20,30,40,50] if speed else [0.1,0.3,1,3,10,30,100]):
   line(l,y(tick),l+270,y(tick));txt(l-16,y(tick)-4,str(tick))
  line(l,48,l,229,'#626970')
  samples=['10000','20000','35000','50000','75000','100000'] if mode else ['S1','S2','S3','S4','S5']
  prev={}
  for i,s in enumerate(samples):
   x=l+(7+256*(int(s)/1000-10)/90 if mode else 27+54*i)
   txt(x,30,str(int(s)//1000) if mode else s)
   for a,k in enumerate(ks):
    r=data[s,.0001 if j and not mode else .001,k]
    v=y(float(r['speedup']) if speed else float(r['whole_ms'])/1000)
    col=cols[a];c.setFillColor(col)
    if mode:
     if i:line(*prev[k],x,v,col,1.8)
     c.circle(x,v,2.8,stroke=0,fill=1);prev[k]=(x,v)
    else:c.rect(x-21+a*8.6,48,7.7,v-48,stroke=0,fill=1)
  txt(l+135,8,'Points per side (thousands)' if mode else 'Validation sample')
 if not mode:txt(340,261,'Median overall runtime (s, log scale)',False,11)
 c.save()
 doc=pdf.PdfDocument(str(out));doc[0].render(scale=1.3).to_pil().save(out.with_suffix('.png'))
