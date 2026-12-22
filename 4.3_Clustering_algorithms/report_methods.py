from pathlib import Path
import csv
from reportlab.pdfgen.canvas import Canvas
import pypdfium2 as pdf
p=Path(__file__).resolve().parent
r=[a for a in csv.DictReader((p/'summary.csv').open()) if float(a['full'])==.001]
out=p.parent/'figures/porto-methods.pdf'
c=Canvas(str(out),pagesize=(660,254))
def t(x,y,s,b=False,size=12):
 c.setFillColor('#172631');c.setFont('Times-Bold' if b else 'Times-Roman',size);c.drawCentredString(x,y,s)
def bar(x,y,w,h,col):
 c.setFillColor(col);c.rect(x,y,w,h,fill=1,stroke=0)
for i,(name,col) in enumerate(zip(['Initialisation','Full solver','Convergence checks'],['#1c507e','#87b9d2','#db842c'])):
 x=[137,264,385][i];bar(x,237,14,10,col);t(x+[54,48,73][i],238,name)
for j,(k,tol) in enumerate([(500,'0.0002'),(750,'0.0005')]):
 x=127+270*j
 t(x+124,211,f"({'ab'[j]})  K = {k}, coarse tolerance = {tol}",True,13)
 for v in range(5):
  bar(x+v*54,51,.4,150,'#bec9d0');t(x+v*54,37,str(v))
 for i,(method,alg,name) in enumerate([(m,a,n) for m in ('direct','soft') for a,n in [('lloyd','K-means'),('mini','Mini-batch'),('grid','Grid')]]):
  y=183-i*22-(14 if i>=3 else 0)
  if not j:t(83,y+2,name)
  a=next(a for a in r if a['algorithm']==alg and a['method']==method and int(a['K'])==k)
  q=x
  for key,col in zip(['init_ms','solver_ms','checks_ms'],['#1c507e','#87b9d2','#db842c']):
   w=float(a[key])*.054;bar(q,y,w,13,col);q+=w
  bar(q+3,y,36,13,'white');t(q+21,y+2,"%.3f"%(float(a['whole_ms'])/1000))
for y,name in [(159,'Direct'),(79,'Soft')]:t(25,y,name,True)
t(330,10,'Median overall runtime (s)      |      Zero initialisation: %.3f s for both panels'%(float(r[0]['whole_ms'])/1000),True,13)
c.save()
doc=pdf.PdfDocument(str(out));doc[0].render(scale=1.6).to_pil().save(out.with_suffix('.png'))
