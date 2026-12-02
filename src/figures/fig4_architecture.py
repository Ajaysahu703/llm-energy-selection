from drawlib import *
fig,ax=canvas(6.3,4.97,13.0,10.25)
ax.set_ylim(-0.25,10.0)
layers=[("L1  Context sensing","blue",["request parser","load and queue\nmonitor","device and link\ntelemetry","carbon-intensity\nfeed and forecast"]),
        ("L2  Prediction","sky",["output-length\nquantile predictor","latency estimator\n(TTFT, TPOT)","phase-aware energy\nand carbon model","quality look-up\nQ(model, precision)"]),
        ("L3  Decision","orange",["constrained optimiser\n(Lagrangian score)","carbon-aware\ndeferral scheduler","safe-exploration\nbandit†"]),
        ("L4  Execution","grey",["router\n(edge, fog, cloud)","batcher and\ntoken-budget guard","model sizes and\nprecisions per tier"]),
        ("L5  Accounting and adaptation","purple",["energy ledger","carbon and\nSCI calculator","drift monitor†","multiplier update;\nretraining†"])]
X0,W=0.15,8.9; H=1.45; gap=0.55; top=9.85
ys=[]
for i,(name,col,comps) in enumerate(layers):
    y=top-(i+1)*H-i*gap; ys.append(y)
    ec=OI.get(col,"black")
    ax.add_patch(Rectangle((X0,y),W,H,fc=TINT[col],ec=ec,lw=1.4))
    ax.text(X0+0.1,y+H-0.2,name,fontsize=8.5,weight="bold",va="center")
    n=len(comps); cw=(W-0.3-0.15*(n-1))/n
    for j,c in enumerate(comps):
        box(ax,X0+0.15+j*(cw+0.15),y+0.12,cw,0.88,c,fc="white",ec="#333333",lw=0.8,fs=7.8,ls=("--" if "†" in c else "-"))
labels=["context vector $x_t$ (prompt length, queue, utilisation, bandwidth, $\\hat{I}(t)$)",
        "length quantiles $\\hat{n}_{out}^{(0.5,\\,0.9)}$; estimates $\\hat{E},\\hat{C},\\hat{L},\\hat{Q}$ per option",
        "action $a$ = (tier, model size, precision, batch cap, token cap) or defer($\\Delta t$)",
        "execution log: tokens, phase times, tier, utilisation"]
for i in range(4):
    y_from=ys[i]; y_to=ys[i+1]+H
    arrow(ax,(2.0,y_from),(2.0,y_to),text=labels[i],toff=(0.12,0),fs=7.5)
# feedback on right: elbow polylines
xr=X0+W
def elbow(xc,y0,y1,label,ly):
    ax.plot([xr,xc,xc],[y0,y0,y1],color=OI["verm"],ls="--",lw=1.2)
    arrow(ax,(xc,y1),(xr,y1),color=OI["verm"],ls="--")
    ax.text(xc+0.1,ly,label,color=OI["verm"],fontsize=7.5,ha="left",va="center")
elbow(xr+0.45,ys[4]+0.9,ys[2]+0.55,"dual\nmultipliers $\\lambda$",(ys[3]+ys[3]+H)/2+0.6)
elbow(xr+0.2,ys[4]+0.45,ys[1]+0.55,"",0)
ax.text(xr+0.55,ys[1]+0.15,"retrained\npredictor",color=OI["verm"],fontsize=7.5,ha="left",va="center")
# standards plane
sx=10.85; sw=2.1
ax.add_patch(Rectangle((sx,ys[4]),sw,top-ys[4]-0.0,fc="white",ec=OI["olive"],lw=1.2,ls="--"))
ax.text(sx+sw/2,top-0.35,"Standards and\nreporting plane",ha="center",va="center",fontsize=8,weight="bold")
for k,(t) in enumerate(["ISO/IEC\n21031:2024\nSoftware Carbon\nIntensity (SCI)","ISO/IEC\n30134-2:2026\nPower usage\neffectiveness\n(PUE)","GHG Protocol\nScope 2\nGuidance (2015)"]):
    box(ax,sx+0.08,top-2.35-k*2.45,sw-0.16,1.6,t,fc=TINT["yellow"],ec=OI["olive"],lw=0.8,fs=7.2,round=False)
arrow(ax,(sx,ys[4]+0.25),(xr,ys[4]+0.25),color=OI["olive"],ls=":")
ax.text(xr+0.55,ys[4]+0.45,"accounting\nrules",ha="left",fontsize=7,color=OI["olive"])
ax.text(X0,ys[4]-0.22,"† Specified in the design but not exercised in the experiments (dashed boxes).",fontsize=7.2,va="top")
fig.savefig("../out/Fig4_architecture.pdf"); fig.savefig("../out/Fig4_architecture.png",dpi=300)
