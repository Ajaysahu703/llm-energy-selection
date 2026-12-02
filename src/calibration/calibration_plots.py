# S4 diagnostic figure (becomes Fig. 10a / Supplementary Fig.): calibration and validation of the energy models.
import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.linewidth':1})
OI=['#E69F00','#56B4E9','#009E73','#0072B2','#D55E00','#CC79A7']
d3=pd.read_csv('results/s4_d3_lomo_predictions.csv'); d4=pd.read_csv('results/s4_d4_lolo_predictions.csv')
m3=json.load(open('results/s4_d3_calibration.json'))['validation_LOMO']; m4=json.load(open('results/s4_d4_validation.json'))
mb=pd.DataFrame(json.load(open('results/s4_cpu_microbench.json'))['runs'])
f,ax=plt.subplots(1,4,figsize=(7.1,2.0),constrained_layout=True)
def sc(a,x,y,mk,c,lab,m):
    a.loglog(x,y,mk,ms=3,mfc='none',mec=c,mew=0.8); lo,hi=min(x.min(),y.min()),max(x.max(),y.max()); a.plot([lo,hi],[lo,hi],'k--',lw=1)
    a.set_xlabel(f'Reported {lab}'); a.set_ylabel(f'Modelled {lab}'); a.text(0.04,0.96,f"MAPE {m['MAPE_%']:.1f}%\nR$^2$(log) {m['R2_log']:.2f}",transform=a.transAxes,va='top')
sc(ax[0],d3.rep,d3['mod'],'o',OI[3],'J token$^{-1}$',m3); ax[0].set_title('a  D3, held-out models',loc='left',fontweight='bold')
sc(ax[1],d4.E_tot,d4.E_hat,'s',OI[0],'energy (J)',m4); ax[1].set_title('b  D4, held-out languages',loc='left',fontweight='bold')
r=np.log(d3['mod']/d3.rep); mn=np.log(np.sqrt(d3['mod']*d3.rep))
ax[2].semilogx(np.exp(mn),np.exp(r),'o',ms=3,mfc='none',mec=OI[3],mew=0.8)
for v,ls in [(r.mean(),'-'),(r.mean()-1.96*r.std(),'--'),(r.mean()+1.96*r.std(),'--')]: ax[2].axhline(np.exp(v),color='k',ls=ls,lw=1)
ax[2].set_yscale('log'); ax[2].set_xlabel('Mean energy (J token$^{-1}$)'); ax[2].set_ylabel('Modelled / reported'); ax[2].set_title('c  D3 agreement',loc='left',fontweight='bold')
for (p,g),c,mk in zip(mb.groupby('precision'),[OI[4],OI[2]],['o','^']):
    ax[3].plot(g.batch,1e3*g.decode_cpu_s_per_tok,mk+'-',color=c,ms=4,lw=1,label=p.replace('_dynamic',''))
ax[3].set_xlabel('Batch size'); ax[3].set_ylabel('Decode CPU time (ms token$^{-1}$)'); ax[3].legend(frameon=False); ax[3].set_ylim(bottom=0)
ax[3].set_title('d  CPU check',loc='left',fontweight='bold')
f.savefig('figs/S4_calibration.pdf'); f.savefig('figs/S4_calibration.png',dpi=300); print('saved')
