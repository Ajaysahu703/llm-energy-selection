# S5 results figures (Figs. 7-10). Okabe-Ito palette, sans-serif >= 7 pt at 180 mm width, lines >= 1 pt, marker redundancy.
import sys, json, glob; sys.path.insert(0,'code')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import agg
plt.rcParams.update({'font.family':'Liberation Sans','font.size':7.5,'axes.linewidth':1,'lines.linewidth':1.2,'xtick.major.width':1,'ytick.major.width':1,
                     'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42})
OI={'blk':'#000000','or':'#E69F00','sky':'#56B4E9','grn':'#009E73','yel':'#F0E442','blu':'#0072B2','ver':'#D55E00','pur':'#CC79A7','gry':'#999999'}
R='results/'; W=7.08   # 180 mm
SHORT={'B0_always_cloud_L':'Cloud-largest','B0_always_edge_S':'Edge-smallest','B0_round_robin':'Round-robin','B0_latency_greedy':'Latency-greedy',
       'B1_prompt_threshold':'Prompt threshold','B1_energy_greedy':'Energy-greedy','B1_carbon_greedy':'Carbon-greedy','B1_greedy_fixed_deferral':'Greedy + deferral',
       'B2_NSGA2_table':'NSGA-II table','B2_LinUCB':'LinUCB','B2_DQN':'DQN','P_proposed':'Proposed','P_proposed_deferral':'Proposed + deferral','R1_DynamoLLM':'DynamoLLM-adapted [10]','R2_A3C_R2N2':'A3C-R2N2-adapted [14]'}
COL=lambda p: OI['pur'] if p.startswith('R') else OI['ver'] if p.startswith('P_') else (OI['blu'] if p.startswith('B2') else (OI['sky'] if p.startswith('B1') else OI['gry']))
def S(scen): return pd.DataFrame(json.load(open(R+f'stats_{scen}.json')))
def panel(ax,l): ax.text(-0.16,1.04,l,transform=ax.transAxes,fontweight='bold',fontsize=9,va='bottom')
def fig7():
    T=S('main').set_index('policy'); f,ax=plt.subplots(2,2,figsize=(W,5.6),constrained_layout=True); ax=ax.ravel()
    o=T.sort_values('E_req_J').index; y=np.arange(len(o))
    e=T.loc[o,'E_req_J']; ci=np.array(T.loc[o,'E_req_CI'].tolist())
    ax[0].barh(y,e,xerr=[e-ci[:,0],ci[:,1]-e],color=[COL(p) for p in o],edgecolor='k',lw=0.6,error_kw=dict(lw=1,capsize=2))
    for i,p in enumerate(o):
        if T.loc[p,'SLO_att']<0.99: ax[0].text(e[p]+ci[i,1]-e[p]+15,i,f"SLO {100*T.loc[p,'SLO_att']:.0f}%",va='center',fontsize=6.5)
    ax[0].set_yticks(y,[SHORT[p] for p in o]); ax[0].invert_yaxis(); ax[0].set_xlabel('Energy per request (J, modelled)'); panel(ax[0],'a')
    # b carbon across grids (same-grid scaling is exact because decisions are invariant to the mean level; shift from its own run)
    reg=json.load(open('results/s4_splits_scenarios.json'))['carbon']['regions']; IN=reg['India']['I_mean_g_per_kWh']
    sel=['B0_always_cloud_L','B0_latency_greedy','B1_energy_greedy','B2_LinUCB','P_proposed']; Ts=S('shift').set_index('policy')
    grids=[('IN',1.0),('US',reg['United States']['I_mean_g_per_kWh']/IN),('FR',reg['France']['I_mean_g_per_kWh']/IN)]
    wdt=0.16; hatch=['','//','..','xx','']
    for j,p in enumerate(sel):
        vals=[(T.loc[p,'Cop_req_mg']*fac+(T.loc[p,'C_req_mg']-T.loc[p,'Cop_req_mg'])) for _,fac in grids]+[Ts.loc[p,'C_req_mg'] if p in Ts.index else np.nan]
        ax[1].bar(np.arange(4)+(j-2)*wdt,vals,wdt,color=COL(p) if p!='B0_always_cloud_L' else OI['gry'],hatch=hatch[j],edgecolor='k',lw=0.6,label=SHORT[p])
    ax[1].set_xticks(range(4),['India','USA','France','Edge/fog:\nIndia;\ncloud:\nFrance'],fontsize=6.5); ax[1].set_yscale('log'); ax[1].set_ylabel('Carbon per request (mgCO$_2$e, modelled)')
    ax[1].legend(fontsize=6.5,ncol=3,loc='upper center',bbox_to_anchor=(0.55,1.15)); ax[1].set_ylim(top=ax[1].get_ylim()[1]*1.3); panel(ax[1],'b')
    # c saving of the proposed method vs each baseline (energy and carbon) with 95% CI; oracle gap annotated
    B=T.drop(index=['P_proposed','P_proposed_deferral','B0_always_edge_S'],errors='ignore')
    try:
        R6=pd.DataFrame(json.load(open('results/stats_main.json'))).set_index('policy').loc[['R1_DynamoLLM','R2_A3C_R2N2']]; B=pd.concat([B,R6[B.columns.intersection(R6.columns)]])
    except Exception: pass
    B=B.sort_values('saving_E_vs_this'); y=np.arange(len(B))
    for k,(m,c,mk,dy) in enumerate([('E',OI['blu'],'o',-0.15),('C',OI['ver'],'s',0.15)]):
        v=100*B[f'saving_{m}_vs_this']; ci=100*np.array(B[f'saving_{m}_CI'].tolist())
        ax[2].errorbar(v,y+dy,xerr=[v-ci[:,0],ci[:,1]-v],fmt=mk,color=c,mfc='white' if k else c,ms=4,capsize=2,lw=1,label='Energy' if m=='E' else 'Carbon (operational + embodied)')
    ax[2].axvline(0,color='k',lw=1); ax[2].set_yticks(y,[SHORT[p] for p in B.index]); [t.set_fontweight('bold') for t,p in zip(ax[2].get_yticklabels(),B.index) if p.startswith('R')]; ax[2].set_xlabel('Saving of the proposed method (%, modelled)')
    try:
        og=pd.read_csv(R+'oracle_gap.csv'); g=og[og.policy=='P_proposed'].ratio_E
        tg=pd.read_csv('results/oracle_gap_tight.csv'); tg=tg[tg['info']=='true'].gap_pct
        ax[2].text(0.02,0.97,f'Gap to perfect-information MILP: {100*(g.mean()-1):.1f}% (capacity slack);\n{tg.mean():.1f}% (max {tg.max():.1f}%) with binding capacity; 20 instances each\nEdge-smallest omitted (−{-100*T.loc["B0_always_edge_S","saving_E_vs_this"]:.0f}%, SLO {100*T.loc["B0_always_edge_S","SLO_att"]:.0f}%)',transform=ax[2].transAxes,fontsize=6.3,va='top',bbox=dict(fc='white',ec='none',pad=1))
    except Exception: pass
    ax[2].legend(fontsize=6.5,loc='lower right'); ax[2].set_ylim(-0.6,len(B)+1.6); panel(ax[2],'c')
    # d Pareto: energy vs SLO violation; proposed front from rho_target sweep
    from pymoo.indicators.hv import HV
    pts=T[['E_req_J','SLO_att','Q_mean']].copy(); pts['viol']=100*(1-pts.SLO_att)
    try:
        Tp=S('pareto').set_index('policy'); pr=pd.concat([Tp[['E_req_J','SLO_att','Q_mean']],T.loc[['P_proposed'],['E_req_J','SLO_att','Q_mean']]]); pr['viol']=100*(1-pr.SLO_att)
    except Exception: pr=pts.loc[['P_proposed']]
    OFF={'B1_energy_greedy':(-48,14),'B1_carbon_greedy':(-8,8),'B1_greedy_fixed_deferral':(4,10),'B2_DQN':(-2,-11),'B2_LinUCB':(6,-2),'B0_round_robin':(-40,-13),'B1_prompt_threshold':(-30,9),'B0_always_cloud_L':(-20,-14)}
    for p in pts.index:
        if p.startswith('P_'): continue
        ax[3].scatter(pts.loc[p,'E_req_J'],pts.loc[p,'viol'],s=18+60*(pts.loc[p,'Q_mean']-0.75),color=COL(p),edgecolor='k',lw=0.6,marker='^' if p.startswith('B2') else ('D' if p.startswith('B1') else 'o'),zorder=3)
        if p in ('B1_carbon_greedy','B1_greedy_fixed_deferral'): continue
        ax[3].annotate(SHORT[p] if p!='B1_energy_greedy' else 'Energy-/carbon-greedy,\ngreedy + deferral',(pts.loc[p,'E_req_J'],pts.loc[p,'viol']),fontsize=6,xytext=OFF.get(p,(3,3)),textcoords='offset points')
    pr=pr.sort_values('E_req_J'); ax[3].plot(pr.E_req_J,pr.viol,'-o',color=OI['ver'],ms=4,label='Proposed (SLO margin ×0.8 to ×5)',zorder=4)
    ref=np.array([pts.E_req_J.max()*1.05,100.0])
    nd=lambda P_: P_[[not any((q[0]<=p_[0])&(q[1]<=p_[1])&((q[0]<p_[0])|(q[1]<p_[1])) for q in P_) for p_ in P_]]
    base=pts.loc[[p for p in pts.index if not p.startswith('P_')],['E_req_J','viol']].values; prop=pr[['E_req_J','viol']].values
    hv=HV(ref_point=ref); hb,hp=hv(nd(base)),hv(nd(np.vstack([base,prop])))
    ax[3].text(0.50,0.50,f'Normalised hypervolume: baselines {hb/ref.prod():.3f};\nbaselines + proposed {hp/ref.prod():.3f}',transform=ax[3].transAxes,fontsize=6.3,ha='left')
    ax[3].set_xscale('log'); ax[3].set_xticks([200,300,500,1000,1500],['200','300','500','1,000','1,500']); ax[3].minorticks_off(); ax[3].set_yscale('symlog',linthresh=0.1); ax[3].set_ylim(-0.005,100); ax[3].set_xlabel('Energy per request (J, modelled)'); ax[3].set_ylabel('SLO violations (%, simulated)')
    ax[3].legend(fontsize=6.5,loc='center right',bbox_to_anchor=(1,0.3)); ax[3].set_ylabel('SLO violations (%, simulated; symmetric-log axis)'); panel(ax[3],'d')
    json.dump({'hv_baselines':hb/ref.prod(),'hv_with_proposed':hp/ref.prod(),'ref':ref.tolist()},open(R+'hypervolume.json','w'))
    f.savefig('figs/Fig7.pdf'); f.savefig('figs/Fig7.png',dpi=300); plt.close(f)
def hourly(scen):
    df=agg.load(scen); g=df.groupby(['policy','hour_abs']).agg(n=('n','sum'),E=('E','sum'),C=('C','sum'),Cemb=('Cemb','sum'),slo=('slo','sum'),
        ne=('n_edge','sum'),nf=('n_fog','sum'),nc=('n_cloud','sum')).reset_index(); return g
def fig8():
    f,ax=plt.subplots(2,2,figsize=(W,5.4),constrained_layout=True); ax=ax.ravel()
    g=hourly('main'); pv=lambda m: g.pivot(index='hour_abs',columns='policy',values=m)
    E=pv('E')/pv('n'); h=(E.index-E.index.min())
    for b,c,ls,mk in [('B0_latency_greedy',OI['gry'],'-','o'),('B1_energy_greedy',OI['sky'],'--','s'),('B2_LinUCB',OI['blu'],':','^')]:
        ax[0].plot(h,100*(1-E['P_proposed']/E[b]),ls,color=c,marker=mk,ms=2.5,markevery=6,label=f'vs {SHORT[b]}')
    ax[0].axhline(0,color='k',lw=1); ax2=ax[0].twinx(); ax2.fill_between(h,pv('n')['P_proposed']/5,color=OI['yel'],alpha=0.35,lw=0); ax2.set_ylabel('Requests per hour (per seed)')
    ax2.spines['right'].set_visible(True); ax[0].set_zorder(ax2.get_zorder()+1); ax[0].patch.set_visible(False)
    ax[0].set_xlabel('Hour of the test period (days 4–6)'); ax[0].set_ylabel('Energy saving of the proposed method (%)'); ax[0].legend(fontsize=6.5,loc='lower center',bbox_to_anchor=(0.56,1.0),ncol=3,columnspacing=1.0); panel(ax[0],'a')
    # b transfer
    rows=[]
    for scen,lab in [('main','Azure 2024\n(test days)'),('cross_year','Azure 2023\n(cross-year)'),('cross_trace','BurstGPT\n(cross-trace)')]:
        try: T=S(scen).set_index('policy')
        except Exception: continue
        for b in ['B0_latency_greedy','B1_energy_greedy','B2_LinUCB','B2_DQN']:
            if b in T.index: rows.append(dict(scen=lab,b=b,v=100*T.loc[b,'saving_E_vs_this'],lo=100*T.loc[b,'saving_E_CI'][0],hi=100*T.loc[b,'saving_E_CI'][1],slo=T.loc['P_proposed','SLO_att']))
    Rr=pd.DataFrame(rows); labs=Rr.scen.unique(); wd=0.2
    for j,(b,hh) in enumerate(zip(['B0_latency_greedy','B1_energy_greedy','B2_LinUCB','B2_DQN'],['','//','..','xx'])):
        q=Rr[Rr.b==b].set_index('scen').reindex(labs)
        ax[1].bar(np.arange(len(labs))+(j-1.5)*wd,q.v,wd,yerr=[q.v-q.lo,q.hi-q.v],color=[OI['gry'],OI['sky'],OI['blu'],OI['pur']][j],hatch=hh,edgecolor='k',lw=0.6,capsize=2,label=f'vs {SHORT[b]}')
    ax[1].axhline(0,color='k',lw=1); ax[1].set_xticks(range(len(labs)),[l+f"\nSLO {100*Rr[Rr.scen==l].slo.iloc[0]:.2f}%" for l in labs],fontsize=6.5); ax[1].set_ylabel('Energy saving of the proposed method (%)'); ax[1].legend(fontsize=6.5,ncol=1,loc='lower right'); panel(ax[1],'b')
    # c load scaling: energy (lines) and SLO attainment (inset)
    L=[('load0.5',0.5),('main',1),('load2',2),('load4',4)]; pols=['P_proposed','B0_latency_greedy','B1_energy_greedy','B2_LinUCB','B2_DQN']
    data={}
    for sc,x in L:
        try: T=S(sc).set_index('policy'); data[x]=T
        except Exception: pass
    xs=sorted(data); ax[2].set_ylim(260,900); ins=ax[2].inset_axes([0.60,0.66,0.38,0.31])
    for p,mk,ls in zip(pols,['o','s','D','^','v'],['-','--','-.',':','--']):
        e=[data[x].loc[p,'E_req_J'] if p in data[x].index else np.nan for x in xs]; s_=[100*data[x].loc[p,'SLO_att'] if p in data[x].index else np.nan for x in xs]
        c=OI['ver'] if p=='P_proposed' else {'B0_latency_greedy':OI['gry'],'B1_energy_greedy':OI['sky'],'B2_LinUCB':OI['blu'],'B2_DQN':OI['pur']}[p]
        ax[2].plot(xs,e,ls,marker=mk,color=c,ms=4,label=SHORT[p]); ins.plot(xs,s_,ls,marker=mk,color=c,ms=3)
    ax[2].set_xscale('log',base=2); ax[2].set_xticks(xs,[f'×{x:g}' for x in xs]); ax[2].set_xlabel('Offered load'); ax[2].set_ylabel('Energy per request (J, modelled)')
    ins.set_xscale('log',base=2); ins.set_xticks(xs,[f'{x:g}' for x in xs]); ins.set_ylabel('SLO met (%)',fontsize=6.5); ins.tick_params(labelsize=6.5); ax[2].legend(fontsize=6,ncol=5,loc='upper center',bbox_to_anchor=(0.5,-0.17),columnspacing=0.8,handlelength=2.2); panel(ax[2],'c')
    # d tornado
    tr=pd.read_csv(R+'tornado.csv'); tr=tr[tr.baseline=='B0_latency_greedy']; nom=100*tr[tr.param=='nominal'].dE.iloc[0]
    lab={'eta':'Bandwidth efficiency η','P':'Power P₀, P₁','k':'Per-sequence cost k','mfu':'Prefill utilisation (MFU)','pue':'PUE overhead','emb':'Embodied carbon','beta':'Network energy β'}
    pr=[k for k in lab]; lo=[100*tr[(tr.param==k)&(tr.factor==0.8)].dE.iloc[0] for k in pr]; hi=[100*tr[(tr.param==k)&(tr.factor==1.2)].dE.iloc[0] for k in pr]
    o=np.argsort([abs(a-b) for a,b in zip(lo,hi)]); y=np.arange(len(pr))
    ax[3].barh(y,[lo[i]-nom for i in o],left=nom,color=OI['sky'],edgecolor='k',lw=0.6,label='−20%'); ax[3].barh(y,[hi[i]-nom for i in o],left=nom,color=OI['or'],edgecolor='k',lw=0.6,hatch='//',label='+20%')
    ax[3].axvline(nom,color='k',lw=1); ax[3].set_yticks(y,[lab[pr[i]] for i in o]); ax[3].set_xlabel('Energy saving vs latency-greedy (%, modelled)'); ax[3].legend(fontsize=6.5); panel(ax[3],'d')
    f.savefig('figs/Fig8.pdf'); f.savefig('figs/Fig8.png',dpi=300); plt.close(f)
def fig9():
    f,ax=plt.subplots(2,2,figsize=(W,5.4),constrained_layout=True); ax=ax.ravel()
    r=pd.read_parquet(R+'requests_main_s0_d4_P_proposed.parquet'); r['cfg']=r.model+'-'+r.prec.str.upper()
    r['lb']=pd.qcut(r.n_in,5,duplicates='drop'); r['rb']=pd.cut(r.rho,[0,0.3,0.5,0.7,10],include_lowest=True)
    top=r.cfg.value_counts().index[0]
    H_=r.groupby(['lb','rb'],observed=False).cfg.apply(lambda x: (x!=top).mean() if len(x) else np.nan).unstack()
    N_=r.groupby(['lb','rb'],observed=False).size().unstack()
    im=ax[0].imshow(100*H_.values,cmap='cividis',aspect='auto',vmin=0)
    for i in range(H_.shape[0]):
        for j in range(H_.shape[1]):
            if N_.values[i,j]>=20: ax[0].text(j,i,f'{100*H_.values[i,j]:.0f}',ha='center',va='center',fontsize=6.5,color='w' if H_.values[i,j]<0.5 else 'k')
    ax[0].set_xticks(range(H_.shape[1]),['≤0.3','0.3–0.5','0.5–0.7','>0.7'][:H_.shape[1]]); ax[0].set_yticks(range(H_.shape[0]),[f'{int(i.left)}–{int(i.right)}' for i in H_.index])
    ax[0].set_xlabel('Cloud utilisation in the interval (simulated)'); ax[0].set_ylabel('Prompt length (tokens)')
    cb=f.colorbar(im,ax=ax[0],shrink=0.8); cb.set_label(f'Requests not on {top} (%)'); panel(ax[0],'a')
    # b configuration chosen by the proposed method per prompt-length bin and request type (all requests ran in the cloud tier)
    import exp as X
    k=X.stream(0,[4]).kind.values; r['kind']=np.where(k=='code','Code','Chat'); r['lb2']=pd.cut(r.n_in,[0,1000,2000,4000,6000,1e5],labels=['≤1k','1–2k','2–4k','4–6k','>6k'])
    cfgs=r.cfg.value_counts().index[:4]; cols=[OI['blu'],OI['ver'],OI['or'],OI['pur']]; hat=['','//','..','xx']; x0=0; ticks=[]; tl=[]
    for kind in ['Chat','Code']:
        q=r[r.kind==kind]; sh=pd.crosstab(q.lb2,q.cfg,normalize='index').reindex(columns=cfgs,fill_value=0)
        xs=np.arange(len(sh))+x0; bot=np.zeros(len(sh))
        for c_,col,hh in zip(cfgs,cols,hat):
            ax[1].bar(xs,100*sh[c_].values,0.8,bottom=bot,color=col,hatch=hh,edgecolor='k',lw=0.5,label=c_ if kind=='Chat' else None); bot+=100*sh[c_].values
        ticks+=list(xs); tl+=list(sh.index.astype(str)); ax[1].text(xs.mean(),104,kind+' (TTFT SLO '+('2 s' if kind=='Chat' else '1 s')+')',ha='center',fontsize=6.5,va='bottom'); x0+=len(sh)+1
    ax[1].set_xticks(ticks,tl,fontsize=6.5); ax[1].set_ylim(0,130); ax[1].set_xlabel('Prompt length (tokens)'); ax[1].set_ylabel('Share of requests (%)')
    ax[1].legend(fontsize=6.5,loc='upper center',ncol=4,title='Model–precision chosen (all in the cloud tier)',title_fontsize=6.5)
    panel(ax[1],'b')
    # c deferral vs diurnal amplitude
    rows=[]
    for sc,a in [('amp0',0),('amp0.10',0.10),('main',0.25),('amp0.40',0.40)]:
        try: d=agg.load(sc)
        except Exception: continue
        gg=d.groupby(['policy','seed','day']).agg(C=('C','sum'),n=('n','sum')).reset_index(); pv=gg.pivot_table(index=['seed','day'],columns='policy',values='C')
        for (p0,p1,lab) in [('P_proposed','P_proposed_deferral','Proposed'),('B1_energy_greedy','B1_greedy_fixed_deferral','Energy-greedy')]:
            if p0 in pv and p1 in pv: v=100*(1-pv[p1]/pv[p0]); rows.append(dict(a=a,lab=lab,m=v.mean(),lo=np.percentile(v,2.5),hi=np.percentile(v,97.5)))
    Q=pd.DataFrame(rows)
    for lab,c,mk in [('Proposed',OI['ver'],'o'),('Energy-greedy',OI['sky'],'s')]:
        q=Q[Q.lab==lab]; ax[2].errorbar(100*q.a,q.m,yerr=[q.m-q.lo,q.hi-q.m],fmt='-'+mk,color=c,capsize=2,ms=4,label=f'{lab} + deferral')
    ax[2].axhline(0,color='k',lw=1); ax[2].set_xlabel('Diurnal amplitude of carbon intensity (%)'); ax[2].set_ylabel('Operational carbon saved by deferral (%)'); ax[2].legend(fontsize=6.5); panel(ax[2],'c')
    # d TTFT ECDF
    for p,c,ls in [('P_proposed',OI['ver'],'-'),('B0_latency_greedy',OI['gry'],'--'),('B1_energy_greedy',OI['sky'],'-.'),('B0_always_cloud_L',OI['blk'],':')]:
        q=pd.read_parquet(R+f'requests_main_s0_d4_{p}.parquet'); x=np.sort(np.minimum(q.ttft.values,1e3)); ax[3].plot(x,np.arange(1,len(x)+1)/len(x),ls,color=c,label=f"{SHORT[p]} (p99 TPOT {1e3*np.percentile(q.tpot,99):.0f} ms)")
    ax[3].axvline(1.0,color='k',lw=0.8,ls=(0,(1,2))); ax[3].axvline(2.0,color='k',lw=0.8,ls=(0,(1,2))); ax[3].text(0.95,0.5,'code SLO',fontsize=6.5,rotation=90,ha='right'); ax[3].text(2.1,0.5,'chat SLO',fontsize=6.5,rotation=90)
    ax[3].set_xscale('log'); ax[3].set_xlim(0.01,100); ax[3].set_xlabel('Time to first token (s, simulated)'); ax[3].set_ylabel('Cumulative share of requests'); ax[3].legend(fontsize=6,loc='upper left'); panel(ax[3],'d')
    f.savefig('figs/Fig9.pdf'); f.savefig('figs/Fig9.png',dpi=300); plt.close(f)
def fig10():
    f,ax=plt.subplots(2,2,figsize=(W,5.4),constrained_layout=True); ax=ax.ravel()
    d3=pd.read_csv('results/s4_d3_lomo_predictions.csv'); d4=pd.read_csv('results/s4_d4_lolo_predictions.csv')
    m3=json.load(open('results/s4_d3_calibration.json'))['validation_LOMO']; m4=json.load(open('results/s4_d4_validation.json'))
    ax[0].loglog(d4.E_tot/d4.E_tot.median(),d4.E_hat/d4.E_tot.median(),'s',ms=3,mfc='none',mec=OI['or'],label=f"CPU programs, D4 held-out languages (MAPE {m4['MAPE_%']:.1f}%, R²$_{{log}}$ {m4['R2_log']:.2f})")
    ax[0].loglog(d3.rep/d3.rep.median(),d3['mod']/d3.rep.median(),'o',ms=3.5,color=OI['blu'],mec='k',mew=0.4,label=f"LLM decode, D3 held-out models (MAPE {m3['MAPE_%']:.1f}%, R²$_{{log}}$ {m3['R2_log']:.2f})",zorder=3)
    lim=[1e-3,1e3]; ax[0].plot(lim,lim,'k-',lw=1); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel('Reported energy (normalised to median)'); ax[0].set_ylabel('Modelled energy (normalised)'); ax[0].legend(fontsize=6,loc='upper left'); panel(ax[0],'a')
    mc=pd.read_csv(R+'mc_uncertainty.csv'); bl=['B0_latency_greedy','B2_LinUCB','B1_energy_greedy','B0_always_cloud_L']
    parts=ax[1].violinplot([100*mc[mc.baseline==b].dE for b in bl],showmedians=True,widths=0.7)
    for pc in parts['bodies']: pc.set_facecolor(OI['sky']); pc.set_edgecolor('k'); pc.set_alpha(0.8)
    tr=pd.read_csv(R+'tornado.csv'); nom=tr[tr.param=='nominal'].set_index('baseline').dE
    ax[1].plot(range(1,len(bl)+1),[100*nom[b] for b in bl],'D',color=OI['ver'],ms=4,label='Nominal parameters')
    for i,b in enumerate(bl): v=100*mc[mc.baseline==b].dE; ax[1].text(i+1,v.max()+2,f'[{np.percentile(v,2.5):.1f}, {np.percentile(v,97.5):.1f}]',ha='center',fontsize=6)
    ax[1].axhline(0,color='k',lw=1); ax[1].set_xticks(range(1,len(bl)+1),[SHORT[b].replace('-','-\n') for b in bl]); ax[1].set_title('Monte Carlo, 100 draws (seed 0, day 4)',fontsize=7); ax[1].set_ylabel('Energy saving of the proposed method (%)'); ax[1].legend(fontsize=6.5,loc='upper center'); panel(ax[1],'b')
    T=S('main').set_index('policy'); o=T.sort_values('SCI_mg_per_1k_tok').index; tokr=T.loc[o,'SCI_mg_per_1k_tok']/T.loc[o,'C_req_mg']
    op=T.loc[o,'Cop_req_mg']*tokr; em=(T.loc[o,'C_req_mg']-T.loc[o,'Cop_req_mg'])*tokr; y=np.arange(len(o))
    ax[2].barh(y,op,color=OI['blu'],edgecolor='k',lw=0.6,label='Operational'); ax[2].barh(y,em,left=op,color=OI['or'],hatch='//',edgecolor='k',lw=0.6,label='Embodied')
    ax[2].set_yticks(y,[SHORT[p] for p in o]); ax[2].invert_yaxis(); ax[2].set_xlabel('SCI (mgCO$_2$e per 1,000 output tokens, modelled)'); ax[2].legend(fontsize=6.5,loc='upper right'); panel(ax[2],'c')
    A=S('ablation').set_index('policy'); full=A.loc['P_proposed']; ab=[p for p in A.index if p!='P_proposed']
    lab={'P_abl_no_load':'No load context','P_abl_no_carbon':'No carbon context','P_abl_no_prompt_len':'No prompt length','P_abl_no_predictor':'No length predictor',
         'P_abl_fp16_only':'FP16 only','P_abl_batch8_only':'Batch cap 8 only','P_abl_cloud_only':'Cloud only','P_abl_largest_model_only':'Largest model only','P_token_cap':'Token cap 2×q$_{0.9}$'}
    dE=[100*(A.loc[p,'E_req_J']/full.E_req_J-1) for p in ab]; dS=[100*(A.loc[p,'SLO_att']-full.SLO_att) for p in ab]; o=np.argsort(dE); y=np.arange(len(ab))
    ax[3].barh(y-0.18,[dE[i] for i in o],0.36,color=OI['blu'],edgecolor='k',lw=0.6,label='Δ energy per request (%)')
    ax[3].barh(y+0.18,[dS[i] for i in o],0.36,color=OI['ver'],hatch='//',edgecolor='k',lw=0.6,label='Δ SLO attainment (pp)')
    ax[3].axvline(0,color='k',lw=1); ax[3].set_yticks(y,[lab[ab[i]] for i in o]); ax[3].set_xlabel('Change against the full method'); ax[3].legend(fontsize=6.5,loc="center right",bbox_to_anchor=(1,0.62))
    ov=json.load(open(R+'overhead_summary.json')); ax[3].text(0.30,0.04,f"Decision overhead {ov['P_us_mean']:.0f} µs per request\n(≈{ov['P_overhead_J_per_req']:.3f} J; {ov['P_overhead_share_%']:.4f}% of request energy)",transform=ax[3].transAxes,fontsize=6.5,va="bottom")
    panel(ax[3],'d')
    f.savefig('figs/Fig10.pdf'); f.savefig('figs/Fig10.png',dpi=300); plt.close(f)

if __name__=='__main__':
    for fn in sys.argv[1:]: globals()[fn]()
