"""Figures 4 and 5 for the main paper, at 160 mm. Python 3, Matplotlib, Arial.
Run in the artwork directory. Copy the two PDFs into main/ to recompile.
Values are transcribed at the precision of Tables 1, 2, 5, 6, 7 and Sect. 4.5.
"""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import to_rgb
from matplotlib.font_manager import findfont
mpl.rcParams.update({"font.family":"Arial","pdf.fonttype":42,"ps.fonttype":42,
                     "text.usetex":False, "pdf.compression":9,"hatch.linewidth":.32})
findfont("Arial",fallback_to_default=False)
out=Path(__file__).resolve().parent
W=160/25.4*72
ink="#152737"; blue="#255884";teal="#066E65";orange="#C87027";red="#A53826"
muted="#405568";line="#C4D0DA";pale="#EAF2F8";sea="#E3F3EE";sand="#FCF1DF"
def canvas(h):
    global fig,a
    fig=plt.figure(figsize=(W/72,h/72))
    a=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(h,0))
    a.axis("off")
def text(x,y,s,size=8.35,b=False,ha="left",c=ink,rot=0):
    a.text(x,y,s,fontsize=size,weight="bold" if b else "normal",ha=ha,va="center",color=c,
           rotation=rot,linespacing=1.10,zorder=9)
def panel(x,y,k,title):
    text(x,y,k,9.7,True,c=blue)
    text(x+14,y,title,9.45,True)
def rect(x,y,w,h,c,e="none",lw=.55):
    hatch = "////" if c=="#E7A24D" else ("..." if c=="#94C9C2" else ("////" if c==orange else None))
    a.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor=e if not hatch else "#FFFFFF",
                          linewidth=lw if e!="none" else 0,hatch=hatch))
def rule(x,y,u,v,c=line,lw=.50,ls="-"):
    a.plot([x,u],[y,v],lw=lw,color=c,ls=ls,solid_capstyle="butt",zorder=2)
def arrow(x,y,u,v,c=muted):
    a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",mutation_scale=8,
                lw=.8,color=c,shrinkA=0,shrinkB=0))
def dot(x,y,c=blue,mark="o",size=20,filled=True):
    a.scatter([x],[y],marker=mark,s=size,c=c if filled else "white",edgecolors=c,lw=.9,zorder=5)
def key(x,y,c,t):
    rect(x,y-3.2,9,6.4,c)
    text(x+12,y,t,8.25)
def save(n):
    fig.savefig(out/("Fig%d.pdf"%n),metadata={"Creator":"Python / Matplotlib","CreationDate":None})
    plt.close(fig)
def fig3():
    canvas(283)
    panel(1,6,"a","Immediate recall on SH17 (%)")
    panel(234,6,"b","SH17 violation transitions")
    rule(227,0,227,282);rule(1,146,452,146)
    X=lambda v:30+v*15.8
    Y=lambda v:114-(v-65)*3.25
    for t in (65,70,75,80,85,90,95):
        rule(X(0),Y(t),X(12),Y(t))
        text(26,Y(t),str(t),8.2,ha="right")
    for t in range(0,13,2):
        text(X(t),122,str(t),8.25,ha="center")
    rule(X(0),16,X(0),114,muted);rule(X(0),114,X(12),114,muted)
    rule(X(3),16,X(3),114,red,.75,(0,(3,2)))
    # The outcome and units are shown in the horizontal panel heading.
    text(122,136,"False alerts per 100 persons",8.45,ha="center")
    policies=[("v1",10.02,88.77,180,23),("Hungarian",10.86,88.95,190,53),
              ("v2",3.40,68.45,97,106),("v2 + screen",2.41,72.63,53.7,76),
              ("Hungarian + screen",5.38,88.22,117,23),("v1 + defer",5.60,85.97,119,60)]
    for lab,x,y,u,v in policies:
        col=teal if "screen" in lab else blue
        rule(X(x),Y(y),u,v+(5 if v<Y(y) else -5),muted,.6)
        dot(X(x),Y(y),col,"s" if "screen" in lab else "o",19)
        text(u,v,lab,7.95 if lab=="v2 + screen" else 8.2,lab=="v2 + screen","center")
    text(70,105,"F = 3",8.1,ha="right",c=red)
    counts=[[1475,13,0,5],[97,404,0,41],[12,1,15,0],[0,0,0,118]]
    text(257,22,"Before",8.3,True,"center",muted)
    text(369,20,"After screening",8.3,True,"center",muted)
    for j,k in enumerate("AUCM"):text(310+j*40,32,k,8.5,True,"center")
    for i,row in enumerate(counts):
        y=39+25*i
        text(284,y+12,"AUCM"[i]+" (%s)"%format(sum(row),","),8.2,ha="right")
        for j,n in enumerate(row):
            p=n/sum(row)
            color=[v*(1-p)+p*w for v,w in zip(to_rgb("#EFF4F7"),to_rgb("#17466F"))]
            rect(290+40*j,y,39,24,color)
            text(309.5+40*j,y+7.1,format(n,","),8.5,True,"center","white" if p>.56 else ink)
            text(309.5+40*j,y+17.2,f"{p*100:.1f}%",8.15,False,"center","white" if p>.56 else ink)
    panel(1,157,"c","Causes before pose on SH17 (%)")
    panel(234,157,"d","Video cases resolved (%)")
    models=["L, raw","L, screened","Stage2-B","R18","YOLO11m","YOLOv8m","YOLO11n"]
    vals=[[60.9,16.6,5.7,16.8],[73.0,7.7,12.2,7.1],[74.9,3.9,10.8,10.4],
          [64.0,7.9,15.7,12.4],[68.6,0,26.2,5.2],[68.6,0,26.0,5.4],[65.4,0,29.9,4.7]]
    colors=[blue,"#E7A24D","#94C9C2","#DFE5EA"]
    for x,y,c,k in zip([3,105,3,105],[172,172,184,184],colors,["Overlap","Duplicate","Head missing","Other"]):key(x,y,c,k)
    for i,(name,vs) in enumerate(zip(models,vals)):
        y=198+12.6*i
        text(50,y,name,8.2,ha="right")
        x=55
        for j,v in enumerate(vs):
            if v:
                rect(x,y-5.4,v*1.65,10.8,colors[j],"white",.32)
                if j==0:text(x+v*.825,y,f"{v:.1f}",8.15,j==0,"center","white" if j==0 else ink)
                x+=v*1.65
    for x,c,k in zip([240,306,381],[blue,orange,teal],["Pose","History","Both"]):key(x,174,c,k)
    for i,(name,vs) in enumerate(zip(["Multiple heads","Shared head","Weak helmet","Missing head"],[[85,18.6,93.6],[71.3,30.7,83.2],[0,57.7,64.1],[0,4.7,4.7]])):
        y=195+i*25
        text(293,y,name,8.25,ha="right")
        for j,(v,c) in enumerate(zip(vs,[blue,orange,teal])):
            yy=y+7.35*(j-1)
            rect(299,yy-3.1,128,6.2,"#F1F4F6")
            rect(299,yy-3.1,v*1.28,6.2,c)
            if j==2:text(451,yy,f"{v:.1f}",8.35,True,"right",teal)
    save(4)
def fig4():
    canvas(257)
    panel(1,6,"a","Inference time by device (ms)")
    dot(180,6,blue,"o",14);text(188,6,"Mean")
    dot(226,6,blue,"D",14,False);text(234,6,"P95")
    rule(266,6,285,6,red,.8,(0,(3,2)));text(289,6,"33.33 ms at 30 Hz",8.35,False,c=red)
    names=["YOLO11n","YOLO11n-Pose","RT-DETR-L","Stage2-B","YOLO11n","RT-DETR-R18",
           "RT-DETR-L","Stage2-B","YOLOv8m","YOLO11m","RT-DETR-L"]
    means=[5.70,5.82,24.13,77.04,21.33,58.90,75.00,102.48,20.02,22.34,31.80]
    p95s=[6.04,6.47,39.45,82.05,44.02,63.43,79.00,110.09,None,None,None]
    X=lambda v:116+v*2.09
    text(3,21,"Device",8.4,True);text(42,21,"Model",8.4,True)
    text(406,21,"Mean",8.4,True,"right");text(449,21,"P95",8.4,True,"right")
    for i in [0,2,4,6,8,10]:rect(1,28+11.5*i,451,11.5,"#F0F4F6")
    for v in range(0,121,20):
        text(X(v),21,str(v),8.2,ha="center");rule(X(v),28,X(v),154)
    for y in (28,74,120,154.5):rule(1,y,452,y,"#90A4B2")
    rule(X(33.33),28,X(33.33),154,red,.8,(0,(3,2)))
    for i,(name,m,p) in enumerate(zip(names,means,p95s)):
        y=33.75+11.5*i
        dev=(["ANE"]*4+["MPS"]*4+["A100"]*2+["T4"])[i]
        col=teal if i<4 else (blue if i<8 else "#99511E")
        text(3,y,dev,8.25,True,c=col);text(42,y,name,8.25)
        if p:
            rule(X(m),y,X(p),y,col,1.2)
            dot(X(p),y,col,"D",15,False)
        dot(X(m),y,col,"o",13)
        text(406,y,f"{m:.2f}",8.3,ha="right")
        text(449,y,f"{p:.2f}" if p else "–",8.3,ha="right")
    panel(1,168,"b","CPU time for ≥7 persons (µs)")
    panel(232,168,"c","Video latency at 5 Hz (ms)")
    rule(224,161,224,256)
    for j,(name,v) in enumerate([("v2",45.19),("Hungarian",96.01)]):
        y=193+j*30
        text(44,y,name,8.4,ha="right")
        rect(49,y-6,130,12,"#F0F4F6");rect(49,y-6,v*1.3,12,[teal,blue][j])
        text(212,y,f"{v:.2f}",8.5,True,"right")
    for x0,y0,span,ticks,mx in [(49,239,130,[0,25,50,75,100],100),(275,239,134,[0,10,20,30,40],45)]:
        rule(x0,y0,x0+span,y0,muted)
        for v in ticks:
            xx=x0+span*v/mx;rule(xx,y0,xx,y0+3,muted);text(xx,250,str(v),8.2,ha="center")
    for j,(name,v) in enumerate([("Median",23.61),("Mean",25.11),("P95",33.66),("P99",41.37)]):
        y=184+j*14.5
        text(268,y,name,8.4,ha="right")
        rect(275,y-4.5,134,9,"#F0F4F6");rect(275,y-4.5,134*v/45,9,teal if v<33.33 else blue)
        text(449,y,f"{v:.2f}",8.5,True,"right")
    x=275+134*33.33/45;rule(x,177,x,238,red,.9,(0,(3,1.5)))
    save(5)
if __name__=="__main__":
    fig3()
    fig4()

