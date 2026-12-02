from drawlib import *
fig,ax=canvas(6.3,4.75,13.0,9.8)
# ---------- panel a ----------
ax.text(0.05,9.55,"a",fontsize=11,weight="bold"); ax.text(0.45,9.55,"Decision engine (per request)",fontsize=8.5,weight="bold",va="center")
r1=[("Context vector\n$x_t \\in \\mathbb{R}^{d}$","blue"),("Quantile predictor\n(gradient-boosted trees)\n$\\hat{n}_{out}$ at quantiles 0.1, 0.5, 0.9","sky"),
    ("Candidate options $\\mathcal{O}$\ntier × model × precision\n× batch, $|\\mathcal{O}| \\leq 108$","orange"),("Per-option estimates\n$\\hat{E},\\hat{C},\\hat{L},\\hat{Q} \\in \\mathbb{R}^{|\\mathcal{O}|}$","orange")]
r2=[("Feasibility filter\n$\\hat{L} \\leq$ SLO, $\\hat{Q} \\geq Q_{min}$,\nload $\\leq K_k$","orange"),
    ("Lagrangian score\n$J(o)=w_E\\hat{E}+w_C\\hat{C}$\n$+\\lambda_L(\\hat{L}-\\mathrm{SLO})^{+}$","orange"),
    ("Choose $o^{*}=\\arg\\min J$,\nor defer($\\Delta t$) if delay-tolerant\nand $\\hat{I}$ drops enough","verm")]
w,h=2.85,1.35; gx=0.35
for i,(t,c) in enumerate(r1):
    x=0.3+i*(w+gx); box(ax,x,7.75,w,h,t,fc=TINT[c],ec=OI.get(c,"black"),fs=7.6)
    if i: arrow(ax,(x-gx,7.75+h/2),(x,7.75+h/2))
w2=3.9
for i,(t,c) in enumerate(r2):
    x=0.3+i*(w2+0.35); box(ax,x,5.7,w2,h,t,fc=TINT[c],ec=OI.get(c,"black"),fs=7.6)
    if i: arrow(ax,(x-0.35,5.7+h/2),(x,5.7+h/2))
arrow(ax,(0.3+3*(w+gx)+w/2,7.75),(0.3+w2/2,5.7+h),conn="arc3,rad=0.0")
ax.text(0.3,5.45,"If no option is feasible, the SLO-safe default is used (cloud tier, largest model, FP16).",fontsize=7.2,color=OI["verm"],ha="left",va="center")
ax.plot([0.1,12.9],[5.25,5.25],color="#999999",lw=0.8)
# ---------- panel b ----------
ax.text(0.05,4.95,"b",fontsize=11,weight="bold"); ax.text(0.45,4.95,"Energy-accounting engine (per request, after execution)",fontsize=8.5,weight="bold",va="center")
terms=["prefill\n$e_p\\,n_{in}$","decode\n$e_d\\,n_{out}$","idle share\n$E_{idle}$","network\n$\\beta\\,D$"]
for i,t in enumerate(terms):
    box(ax,0.3,3.85-i*0.95,1.5,0.8,t,fc=TINT["blue"],ec=OI["blue"],fs=7.6)
    arrow(ax,(1.8,4.25-i*0.95),(2.3,2.85),lw=0.9)
box(ax,2.3,2.35,1.3,1.0,"IT energy\n$E_{IT}=\\Sigma$",fc="white",ec="black",fs=7.6)
arrow(ax,(3.6,2.85),(4.45,2.85)); ax.text(4.02,3.1,"× PUE$_k$",fontsize=7.5,ha="center")
box(ax,4.45,2.35,1.45,1.0,"facility\nenergy $E_{fac}$",fc="white",ec="black",fs=7.6)
arrow(ax,(5.9,2.85),(6.7,2.85)); ax.text(6.3,3.1,"× $I_k(t)$",fontsize=7.5,ha="center")
box(ax,6.7,2.35,1.5,1.0,"operational\ncarbon $C_{op}$",fc=TINT["green"],ec=OI["green"],fs=7.6)
box(ax,6.45,0.75,2.0,1.15,"embodied share\n$C_{emb}=M\\,t_{use}/T_{life}$",fc=TINT["green"],ec=OI["green"],fs=7.4)
box(ax,8.8,1.6,1.85,1.35,"SCI\n$(C_{op}+C_{emb})/R$\nper request and\nper 1,000 tokens",fc=TINT["purple"],ec=OI["purple"],fs=7.6)
arrow(ax,(8.2,2.85),(8.8,2.45)); arrow(ax,(8.45,1.33),(8.8,1.95))
box(ax,10.95,1.35,1.95,1.85,"uncertainty band\nMonte Carlo over\n$e_p$, $e_d$, $P_{idle}$,\nPUE$_k$, $I_k$\n→ 95% interval",fc=TINT["yellow"],ec=OI["olive"],fs=7.2,round=False)
arrow(ax,(10.65,2.28),(10.95,2.28))
ax.text(0.3,0.3,"Every output carries a provenance label (measured, modelled, simulated or reported); formulae are numbered in the Methodology.",fontsize=7,ha="left")
fig.savefig("../out/Fig5_internal_working.pdf"); fig.savefig("../out/Fig5_internal_working.png",dpi=300)
