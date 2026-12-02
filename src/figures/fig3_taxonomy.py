# Fig. 3 taxonomy matrix of software-level energy-saving techniques
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family":"Liberation Sans","font.size":8,"pdf.fonttype":42})
fams=[("Model compression",[("Quantisation",1,"DEFC","RO","MoMe"),("Pruning",0,"DEFC","O",""),("Distillation",0,"DEFC","O","")]),
      ("Inference time",[("Token budget",1,"DEFC","R","MoMe"),("Batching",1,"EFC","I","RpMoMe"),("KV-cache reuse",0,"EFC","R",""),
                         ("Early exit",0,"DEFC","R",""),("Speculative decoding",0,"EFC","R","")]),
      ("System",[("Model-size selection",1,"DEFC","R","RpMo"),("Offloading and placement",1,"DEFC","R","MoSi"),
                 ("Autoscaling",0,"FC","I",""),("Consolidation",0,"FC","I","")]),
      ("Carbon-aware",[("Temporal shifting (deferral)",1,"FC","RI","Si"),("Spatial shifting",1,"EFC","R","MoSi")])]
cols=[("Device","D"),("Edge","E"),("Fog","F"),("Cloud","C"),("Per request","R"),("Per interval","I"),("Offline","O"),
      ("Measured*","Me"),("Modelled","Mo"),("Simulated","Si"),("Reported","Rp")]
groups=[("Tier",0,4),("Decision timescale",4,7),("Evidence in this study",7,11)]
nrows=sum(len(t) for _,t in fams)
fig,ax=plt.subplots(figsize=(6.3,4.75)); ax.set_xlim(-7.2,11.1); ax.set_ylim(-nrows-1.4,3.4); ax.axis("off")
x0=0
for g,a,b in groups:
    ax.add_patch(Rectangle((a,2.3),b-a,1.0,fc="#EEEEEE",ec="black",lw=0.8)); ax.text((a+b)/2,2.8,{"Decision timescale":"Decision\ntimescale","Evidence in this study":"Evidence in\nthis study"}.get(g,g),ha="center",va="center",weight="bold",fontsize=7.5)
for i,(c,_) in enumerate(cols):
    ax.add_patch(Rectangle((i,0),1,2.3,fc="white",ec="black",lw=0.6)); ax.text(i+0.5,0.1,c,ha="center",va="bottom",rotation=90,fontsize=7.5)
y=0
cmark={"D":"#56B4E9","E":"#0072B2","F":"#E69F00","C":"#009E73"}
for fam,techs in fams:
    ystart=y
    for name,used,tiers,ts,ev in techs:
        y-=1
        fc="#FCE9CC" if used else "white"
        ax.add_patch(Rectangle((-5.0,y),5.0,1,fc=fc,ec="black",lw=0.6,clip_on=False))
        if used: ax.plot(-4.65,y+0.5,marker="*",ms=8,mfc="#D55E00",mec="black",mew=0.5,clip_on=False)
        ax.text(-4.35,y+0.5,name,ha="left",va="center",weight="bold" if used else "normal",clip_on=False)
        for i,(c,k) in enumerate(cols):
            ax.add_patch(Rectangle((i,y),1,1,fc=fc,ec="#999999",lw=0.4))
            if i<4 and k in tiers: ax.plot(i+0.5,y+0.5,marker="o",ms=6,mfc=cmark[k],mec="black",mew=0.6)
            if 4<=i<7 and k in ts: ax.plot(i+0.5,y+0.5,marker="s",ms=5.5,mfc="#555555",mec="black",mew=0.6)
            if i>=7 and k in ev and used: ax.plot(i+0.5,y+0.5,marker="^",ms=6.5,mfc="#D55E00",mec="black",mew=0.6)
    ax.add_patch(Rectangle((-7.2,y),2.2,ystart-y,fc="#F2F2F2",ec="black",lw=0.8,clip_on=False))
    ax.text(-6.1,y+(ystart-y)/2,fam.replace(" ","\n"),ha="center",va="center",weight="bold",wrap=True,clip_on=False,fontsize=7.5)
    ax.plot([-7.2,11],[y,y],color="black",lw=0.9,clip_on=False)
ax.text(-7.2,-nrows-0.8,"Star and shading: used by the proposed framework.\n* Measured CPU time in the workspace for a mechanism check only; no hardware energy is measured.",
        fontsize=7,ha="left",va="center",clip_on=False)
fig.subplots_adjust(left=0.01,right=0.99,top=0.99,bottom=0.01)
fig.savefig("../out/Fig3_taxonomy.pdf"); fig.savefig("../out/Fig3_taxonomy.png",dpi=300)
