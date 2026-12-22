from PIL import Image,ImageDraw,ImageFont
import numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent
def font(b=False):
    name='/System/Library/Fonts/Supplemental/Times New Roman'+(' Bold' if b else '')+'.ttf'
    return name if Path(name).exists() else ('DejaVuSerif-Bold.ttf' if b else 'DejaVuSerif.ttf')
pts=np.load(p/'points.npz')
pal=['#ffffff','#c4dcec','#8fbddc','#559bc7','#297bb2','#15518a','#102e5b','#080e28']
for scale,out in [(1,p/'report_preview.png'),(3,p/'../figures/porto-density.png')]:
 im=Image.new('RGB',(1000*scale,605*scale),'white')
 d=ImageDraw.Draw(im)
 def txt(x,y,msg,size=19,b=False,anchor='mm'):
    f=ImageFont.truetype(font(b),size*scale)
    d.text((x*scale,y*scale),msg,fill='#151515',font=f,anchor=anchor)
 def rect(x,y,w,h,c,edge=None):
    d.rectangle((x*scale,y*scale,(x+w)*scale-1,(y+h)*scale-1),fill=c,outline=edge,width=scale)
 for left,key,title in [(68,'x','(a) Pickups'),(560,'y','(b) Drop-offs')]:
    h=np.histogram2d(*pts[key].T,bins=120,range=[[-12,12],[-8,16]])[0]
    assert h.sum()==35000
    if scale==1:print(key,sorted(h.ravel())[-10:],sum(sorted(h.ravel())[-10:])/350)
    txt(left+210,16,title,23,True)
    ind=np.digitize(h,[1,2,5,10,25,100,250])
    for i,j in zip(*np.nonzero(h)):
        rect(left+3.5*i,41+3.5*(119-j),3.5,3.5,pal[ind[i,j]])
    rect(left,41,420,420,None,'#444444')
    for t in range(5):
        txt(left+105*t,479,str(-12+6*t))
        txt(left-10,461-105*t,str(-8+6*t),anchor='rm')
    txt(left+210,508,'East (km)',21)
 label=Image.new('RGB',(150*scale,26*scale),'white')
 ImageDraw.Draw(label).text((75*scale,13*scale),'North (km)',font=ImageFont.truetype(font(),21*scale),fill='black',anchor='mm')
 im.paste(label.transpose(Image.Transpose.ROTATE_90),(0,175*scale))
 txt(500,545,'Number of trips per 200 m × 200 m cell',20,True)
 for i,(x,s) in enumerate(zip([68,160,250,358,458,580,705,858],['0','1','2–4','5–9','10–24','25–99','100–249','250+'])):
    rect(x,570,30,20,pal[i],'#777777' if not i else None)
    txt(x+39,580,s,19,anchor='lm')
 im.save(out)
