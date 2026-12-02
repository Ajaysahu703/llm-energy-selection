# Shared drawing helpers (Matplotlib), Okabe-Ito palette, Liberation Sans (Arial-metric)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams.update({"font.family":"Liberation Sans","font.size":8,"pdf.fonttype":42,"mathtext.fontset":"custom",
                     "mathtext.rm":"Liberation Sans","mathtext.it":"Liberation Sans:italic","mathtext.bf":"Liberation Sans:bold"})
OI={"blue":"#0072B2","sky":"#56B4E9","green":"#009E73","orange":"#E69F00","verm":"#D55E00","purple":"#CC79A7","yellow":"#F0E442","olive":"#7A6E00"}
TINT={"blue":"#D6EAF8","sky":"#E8F4FB","green":"#D1F0E6","orange":"#FCE9CC","verm":"#F9DDCC","purple":"#F5E1EC","yellow":"#FFFBE0","grey":"#F2F2F2"}
def box(ax,x,y,w,h,text,fc="white",ec="black",lw=1.0,fs=8,bold=False,round=True,ls="-",ha="center"):
    p=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.06" if round else "square,pad=0",fc=fc,ec=ec,lw=lw,ls=ls)
    ax.add_patch(p)
    tx=x+w/2 if ha=="center" else x+0.08
    ax.text(tx,y+h/2,text,ha=ha,va="center",fontsize=fs,weight="bold" if bold else "normal",linespacing=1.15)
    return (x,y,w,h)
def arrow(ax,p0,p1,color="black",ls="-",lw=1.2,text=None,tpos=0.5,toff=(0,0),fs=7.5,tha="left",tcol=None,style="-|>",conn="arc3,rad=0"):
    a=FancyArrowPatch(p0,p1,arrowstyle=style,mutation_scale=9,color=color,lw=lw,ls=ls,connectionstyle=conn,shrinkA=0,shrinkB=0)
    ax.add_patch(a)
    if text:
        mx=p0[0]+(p1[0]-p0[0])*tpos+toff[0]; my=p0[1]+(p1[1]-p0[1])*tpos+toff[1]
        ax.text(mx,my,text,ha=tha,va="center",fontsize=fs,color=tcol or color,linespacing=1.1)
def canvas(w_in,h_in,xmax,ymax):
    fig,ax=plt.subplots(figsize=(w_in,h_in)); ax.set_xlim(0,xmax); ax.set_ylim(0,ymax); ax.axis("off")
    fig.subplots_adjust(0,0,1,1); return fig,ax
