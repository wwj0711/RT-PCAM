"""Redraw the four Hard Hats v2 cases at their publication size.

Use Python 3 with numpy, matplotlib, Pillow and an installed Arial, Liberation Sans
or DejaVu Sans font. Run python redraw_fig2.py [--wide-context] from any directory.
Input JPEGs are the unmodified public test records. Rectangles are in the native
640 x 640 coordinate system. No detection or resampling of source pixels is used
in the PDF. The preview PNG is for screen inspection only. See FIG2_SOURCE.md.
"""
from pathlib import Path
import json, argparse
import numpy as np
from PIL import Image
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import matplotlib.patheffects as effects

root = Path(__file__).resolve().parent
files = root / "inputs"
wide = argparse.ArgumentParser(description=__doc__)
wide.add_argument("--wide-context", action="store_true", help="Use wider fields of view for 600 ppi or more in every photograph")
wide = wide.parse_args().wide_context
for family in ("Arial", "Liberation Sans", "DejaVu Sans"):
    try:
        font_manager.findfont(family, fallback_to_default=False)
        break
    except ValueError:
        continue
mpl.rcParams.update({"font.family":family, "pdf.fonttype":42, "ps.fonttype":42,
                     "image.composite_image":False, "pdf.compression":8,
                     "text.color":"#1B242C", "lines.solid_capstyle":"butt",
                     "lines.dash_capstyle":"butt", "lines.scale_dashes":False})
records = json.loads((files / "cases.json").read_text())
# The three adjacent detail panels within a row use the very same native crop.
regions = {"H2":(180,237,640,467), "H3":(280,154,640,334),
           "H5":(0,325,360,505), "H6":(0,400,480,640)}
if wide:
    regions={"H2":(40,165,640,525), "H3":(40,68,640,428),
             "H5":(0,240,600,600), "H6":(0,280,600,640)}
W, H = 160, 75
h, w = 15.0, (25.0 if wide else 30.0)
spacing = 1.15
scene_left = 12.0 if not wide else 16.5
x0 = scene_left + h + spacing
xx = [x0+i*(w+spacing) for i in range(3)]
summary = (xx[-1]+w+W)/2
styles = {"reference":("#ffffff",(0,(3,1.8)),.90),
          "head":("#5BF2FF","solid",.88),
          "helmet":("#FFE354",(0,(4,1.35)),1.10),
          "person":("#ffffff",(0,(5,1.5,1,1.5)),.75),
          "other":("#FF9CFF",(0,(1.5,1.1)),1.05)}
ink = "#162635"
fig = plt.figure(figsize=(W/25.4,H/25.4), facecolor="white")
ax = fig.add_axes([0,0,1,1], frame_on=False, xlim=(0,W), ylim=(H,0))
ax.set_axis_off()
def label(x,y,t,bold=False,size=8.3,color=ink,align='center'):
    ax.text(x,y,t,fontsize=size,ha=align,va="center",color=color,
            fontweight="bold" if bold else "normal")
def stroke(item,key):
    c,style,lw=styles[key]
    item.set_linewidth(lw);item.set_linestyle(style);item.set_color(c)
    item.set_path_effects([effects.Stroke(linewidth=lw+0.95,foreground="#0E1924"),effects.Normal()])
def panel(x,y,im,roi,bounds,boxes):
    left,top,right,bottom=roi
    pa=fig.add_axes([x/W,1-(y+h)/H,bounds/W,h/H],frame_on=False)
    pa.set_axis_off()
    pa.imshow(np.asarray(im.crop(roi)),interpolation="none",aspect="auto",
              extent=(left,right,bottom,top),origin="upper")
    pa.set(xlim=(left,right),ylim=(bottom,top))
    for kind,(x1,y1,x2,y2) in boxes:
        r=Rectangle((x1,y1),x2-x1,y2-y1,fill=False,joinstyle="miter")
        stroke(r,kind); pa.add_patch(r)
    return min((right-left)*25.4/bounds,(bottom-top)*25.4/h)
def thin(y):
    ax.add_line(Line2D([0,160],[y,y],lw=.45,c="#7D8892"))
headers=["Case","Scene","Reference","Permissive v1","v2 at 0.50","Outcome (v1 → v2)"]
for x,t in zip([scene_left/2-.55,scene_left+h/2,*[p+w/2 for p in xx],summary],headers):
    label(x,2.35,t,True,8.4)
thin(4.68)
info={"H2":("Alert → alert","No helmet"),
      "H3":("Compliant → alert","Helmet score 0.35"),
      "H5":("Alert → unknown","Head proxy used"),
      "H6":("Alert → unmatched","Person score 0.36")}
for i,k in enumerate(["H2","H3","H5","H6"]):
    rec=records[k]
    im=Image.open(files/(k+".jpg"))
    assert im.size==(640,640) and im.mode=="RGB"
    y=5.6+i*(h+1.04)
    label(scene_left/2-.55,y+5.43,k,True,9)
    label(scene_left/2-.55,y+9.56,str(rec["image_id"]),size=8.05,color="#404D57")
    x1,y1,bw,bh=rec["reference_xywh"]
    ref=[("reference",(x1,y1,x1+bw,y1+bh))]
    box1=list(zip({"H2":["head"],"H3":["head","helmet"],"H5":["head"],
                   "H6":["person","head"]}[k],rec["v1_xyxy"],strict=True))
    box2=[("head" if k in ("H2","H3") else "other",rec["v2_xyxy"][0])]
    ppi=panel(scene_left,y,im,(0,0,640,640),h,ref)
    for x,boxes in zip(xx,[ref,box1,box2]):
        ppi=min(ppi,panel(x,y,im,regions[k],w,boxes))
    print(k,regions[k],f"{ppi:.1f} ppi minimum")
    label(summary,y+5.35,info[k][0],True,8.2)
    label(summary,y+9.76,info[k][1],size=8.05,color="#34434F")
thin(69.65)
for x,key,txt in [(1.1,"reference","Reference"),(28.1,"head","Selected head"),
                  (60.9,"helmet","Helmet"),(84.0,"person","Person"),(107.5,"other","Proxy or unassigned head")]:
    line=Line2D([x,x+6.05],[72.52]*2)
    stroke(line,key);ax.add_line(line)
    label(x+7.5,72.50,txt,size=8.1,align="left")
stem="Fig2_600ppi" if wide else "Fig2"
fig.savefig(root/(stem+".pdf"),dpi=600,metadata={"Title":"Hard Hats v2 test cases","Creator":"Matplotlib"})
fig.savefig(root/(stem+".png"),dpi=215)
