"""Journal figures in millimetres (10 drawing units = 1 mm), PDF and SVG."""
import os, math, random, json, html, sys
from pathlib import Path
from statistics import mean
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'
OUT.mkdir(exist_ok=True)
(OUT/'pdf').mkdir(exist_ok=True)
(OUT/'svg').mkdir(exist_ok=True)
CM=72/254
for name,file in [('cn','msyh.ttc'),('cnb','msyhbd.ttc'),('ar','arial.ttf'),('arb','arialbd.ttf'),('ari','ariali.ttf')]:
    pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+file,subfontIndex=0))
ink='#14283F'; mute='#496075'; border='#C7D2DC'; gray='#77899A'; light='#EFF3F6'; white='#FFFFFF'
teal='#007D76'; navy='#224570'; coral='#BE482A'; indigo='#56509B'
W='#963F78'; R=teal; F='#225FA4'; S='#C04B28'
colors={'W':W,'R':R,'F':F,'S':S}
def fmt(x):
    d=Decimal(str(x)).quantize(Decimal('.001'),rounding=ROUND_HALF_UP)
    return format(d if d else abs(d),'.3f')
def pct(x):return fmt(100*x)+'%'
def rgb(s):return tuple(int(s[i:i+2],16) for i in (1,3,5))
def color(scale,q):
    q=max(0,min(1,float(q)))*(len(scale)-1)
    i=min(len(scale)-2,int(q))
    return '#%02x%02x%02x'%tuple(round(x+(y-x)*(q-i)) for x,y in zip(rgb(scale[i]),rgb(scale[i+1])))
div=['#193F72','#3D82AD','#92C6D7','#F6F6F2','#F3BE92','#D56C43','#962C23']
seq=['#F6F7F5','#C9E3E3','#76BDBD','#278C9C','#295989','#192D55']
fire=['#F9F8F4','#F6E3BC','#F2B462','#E97141','#B22F43','#6E244F','#341D49']
def hx(c): return 'none' if not c else c
class Art:
    def __init__(self,file,H,lang):
        self.h=H; self.w=1800; self.cn=lang=='zh'
        self.name=file+'_'+lang
        self.pdf=Canvas(str(OUT/'pdf'/(self.name+'.pdf')),pagesize=(CM*self.w,H*CM),invariant=1,pageCompression=1)
        self.pdf.setTitle(self.name)
        self.pdf.scale(CM,CM)
        self.pdf.setLineJoin(1); self.pdf.setLineCap(1)
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="180mm" height="{H/10}mm" viewBox="0 0 1800 {H}" stroke-linecap="round" stroke-linejoin="round">']
        self.rect(0,0,1800,H,white)
        self.boxes=[]
    def tr(self,z,e):return z if self.cn else e
    def draw(self,fill,stroke,lw):
        if stroke:
            self.pdf.setLineWidth(lw);self.pdf.setStrokeColor(HexColor(stroke))
        if fill:self.pdf.setFillColor(HexColor(fill))
        return f'fill="{hx(fill)}" stroke="{hx(stroke)}" stroke-width="{lw}"'
    def group(self,name):
        if len(self.svg)>2:self.svg.append('</g>')
        self.svg.append('<g id="'+name+'">')
    def rect(self,x,y,w,h,c=None,edge=None,lw=1.5,r=0):
        style=self.draw(c,edge,lw)
        self.pdf.roundRect(x,self.h-y-h,w,h,r,stroke=int(bool(edge)),fill=int(bool(c)))
        self.svg.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" rx="{r}" {style}/>')
    def ell(self,x,y,rx,ry,c,edge=None,lw=1.5):
        st=self.draw(c,edge,lw)
        self.pdf.ellipse(x-rx,self.h-y-ry,x+rx,self.h-y+ry,stroke=int(bool(edge)),fill=int(bool(c)))
        self.svg.append(f'<ellipse cx="{x:.2f}" cy="{y:.2f}" rx="{rx:.2f}" ry="{ry:.2f}" {st}/>')
    def dot(self,x,y,r,c,edge=None,lw=1.5):self.ell(x,y,r,r,c,edge,lw)
    def path(self,pts,fill=None,stroke=None,lw=2,close=False):
        st=self.draw(fill,stroke,lw)
        p=self.pdf.beginPath()
        svg=[]
        for i,t in enumerate(pts):
            if len(t)==6:
                k='C';p.curveTo(t[0],self.h-t[1],t[2],self.h-t[3],t[4],self.h-t[5])
            elif i: k='L'; p.lineTo(t[0],self.h-t[1])
            else: k='M';p.moveTo(t[0],self.h-t[1])
            svg.append(k+' '.join('%.3f'%x for x in t))
        if close:p.close();svg.append('Z')
        self.pdf.drawPath(p,fill=int(bool(fill)),stroke=int(bool(stroke)))
        self.svg.append('<path d="'+' '.join(svg)+'" '+st+'/>')
    def line(self,x,y,u,v,c=border,lw=2):self.path([(x,y),(u,v)],None,c,lw)
    def arrow(self,x,y,u,v,c=mute,lw=3,r=12):
        a=math.atan2(v-y,u-x)
        xx,yy=math.cos(a)*r,math.sin(a)*r
        self.line(x,y,u-.85*xx,v-.85*yy,c,lw)
        self.path([(u,v),(u-xx+.54*yy,v-yy-.54*xx),(u-xx-.54*yy,v-yy+.54*xx)],c,close=True)
    def label(self,x,y,text,sz=26,c=ink,b=False,anchor='middle',limit=None,italic=False,rot=0):
        t=str(text)
        chinese=any('\u3400'<=ch<='\u9fff' for ch in t)
        f=('cn' if chinese else 'ar')+('b' if b else 'i' if italic and not chinese else '')
        w=pdfmetrics.stringWidth(t,f,sz)
        if limit is not None and w>limit:sz*=limit/w; w=limit
        if sz<20:print('SMALL',self.name,round(sz,1),t)
        dx={'middle':-w/2,'start':0,'end':-w}[anchor]
        if not rot:
            if x+dx<1 or x+dx+w>1799 or y+sz*.6>self.h:print('out of bounds',t)
            self.boxes.append((x+dx,y-sz*.43,x+dx+w,y+sz*.43,t))
        dy=sz*(.354 if not chinese else .345)
        self.pdf.saveState();self.pdf.translate(x,self.h-y); self.pdf.rotate(-rot)
        self.pdf.setFont(f,sz);self.pdf.setFillColor(HexColor(c));self.pdf.drawString(dx,-dy,t);self.pdf.restoreState()
        font='Microsoft YaHei, Noto Sans CJK SC, sans-serif' if chinese else 'Arial, Helvetica, sans-serif'
        self.svg.append(f'<text x="{x}" y="{y+dy}" font-size="{sz:.3f}" font-family="{font}" fill="{c}" text-anchor="{anchor}" font-weight="{700 if b else 400}" font-style="{"italic" if italic else "normal"}" transform="rotate({rot} {x} {y})">{html.escape(t)}</text>')
    def title(self,letter,x,y,z,e,w):
        self.label(x,y,letter,45,ink,True,'start')
        self.label(x+47,y+1,self.tr(z,e),32,ink,True,'start',w-47)
    def legend(self,x,y,w,scale,ticks,sz=22):
        for i in range(100):self.rect(x+i*w/100,y,w/100+.25,14,color(scale,i/99))
        for i,t in enumerate(ticks):
            self.label(x+i*w/(len(ticks)-1),y+34,t,sz,mute)
    def mat(self,x,y,w,arr,scale=div,lo=-1,hi=1,mask=False,grid=0):
        a=np.asarray(arr);n=len(a);q=w/n
        for i,row in enumerate(a):
            for j,v in enumerate(row):
                col=color(scale,(v-lo)/(hi-lo))
                if mask and i==j:col=white
                self.rect(x+j*q+grid/2,y+i*q+grid/2,q-grid+(.16 if not grid else 0),q-grid+(.16 if not grid else 0),col)
        self.rect(x,y,w,w,None,'#ACBCC7',1.1)
    def finish(self):
        if any('<g id' in p for p in self.svg):self.svg.append('</g>')
        self.svg.append('</svg>')
        (OUT/'svg'/(self.name+'.svg')).write_text('\n'.join(self.svg),encoding='utf-8')
        self.pdf.showPage();self.pdf.save()
        for i,(l,t,r,b,s) in enumerate(self.boxes):
            for L,T,R,B,S in self.boxes[:i]:
                if min(R,r)-max(l,L)>2 and min(B,b)-max(t,T)>3:
                    print('collision?',self.name,s,'/',S)
def slide(p,x,y,s=1):
    # Schematic tissue section with gland-like contours, not a patient slide.
    p.rect(x-80*s,y-49*s,160*s,98*s,'#F6FBFD','#8199AD',2.6,6)
    p.rect(x-77*s,y-46*s,27*s,92*s,'#D6E5F1')
    for i in range(5):
        p.line(x+(-71+4*i)*s,y-32*s,x+(-71+4*i)*s,y+10*s,'#6A829B',1+(i%2))
    rng=random.Random(42)
    def tissue(cx,cy,rx,ry,seed,c,b=None):
        pts=[]
        for i in range(58):
            a=math.pi*2*i/58
            g=1+.12*math.sin(3*a+seed)+.11*math.cos(5*a-seed)+.055*math.sin(9*a)
            pts.append((x+s*(cx+rx*math.cos(a)*g),y+s*(cy+ry*math.sin(a)*g)))
        p.path(pts,c,b,1.3,True)
    tissue(11,0,48,35,2,'#F1B5CD','#C779A0')
    for j,(cx,cy,rx,ry) in enumerate([(-12,-12,12,9),(12,-17,10,9),(36,-6,10,14),(-14,12,9,7),(10,11,13,11),(34,17,6,5)]):
        tissue(cx,cy,rx,ry,j,'#D27EAB','#AC4981')
        tissue(cx,cy,rx*.50,ry*.50,j,'#FDEBF2')
        for i in range(13):
            a=rng.random()*6.28
            p.ell(x+s*(cx+.83*rx*math.cos(a)),y+s*(cy+.83*ry*math.sin(a)),s*1.4,s*2,'#814281')
    for _ in range(90):
        a=rng.random()*6.28;d=rng.random()**.5
        p.dot(x+s*(11+45*d*math.cos(a)),y+s*32*d*math.sin(a),s*rng.uniform(.6,1.5),'#853E82')
def transcript(p,x,y,s=1):
    # Single stranded RNA with nucleotide marks and a small expression track.
    pts=[]
    for i in range(77):
        t=i/76
        u=x+s*(t-.5)*152;v=y+s*(-7+17*math.sin(t*math.pi*3.15))
        pts.append((u,v))
        if i%4==1:
            p.line(u,v,u+2*s,v-14*s,color(['#55B99F','#027269'],(i%5)/4),4*s)
            p.dot(u+2*s,v-15*s,2.8*s,teal)
    p.path(pts,None,'#046C6B',4*s)
    for i,h in enumerate([6,10,9,12,18,21,12,9,7,5,6,13,10,6,4,10,16,14,11,6,8,5,13,17,16,12,6]):
        p.rect(x+s*(-76+i*5.7),y+s*(40-h),s*4.3,s*h,color(['#9DD8CC','#087E7A'],h/22))
def tokens(p,x,y,c,n=9,s=1):
    for i in range(n):
        p.rect(x+(i-(n-1)/2)*15*s-6.5*s,y-13*s,13*s,26*s,color([white,c],.25+.75*((i*17+3)%11)/10),r=2)
