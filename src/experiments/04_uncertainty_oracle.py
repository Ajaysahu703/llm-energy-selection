# S5 uncertainty (Monte Carlo + one-at-a-time +/-20%) on the main-scenario decisions (seed 0, day 4), and oracle-gap instances.
import sys, json; sys.path.insert(0,'code')
import numpy as np, pandas as pd
import exp as X, policies as P, harness as H
from tiers import option_table
P.set_qmin(0.85)
d=X.predict(X.stream(0,[4]),X.predictor(0)); d['t_exec']=d.t_s; I,If=X.carbon('same',0.25,0)
key=['tier','model','prec','batch']; idx=H.OPT.reset_index().set_index(key)['index']
POL=['P_proposed','B0_always_cloud_L','B1_energy_greedy','B0_latency_greedy','B2_LinUCB']
CH={p:idx.loc[list(map(tuple,pd.read_parquet(f'results/requests_main_s0_d4_{p}.parquet')[key].values))].values for p in POL}
PARS=['eta','P','k','mfu','pue','emb','beta']
def ev(scale,Ifac=1.0):
    opt=pd.DataFrame(option_table(scale=scale)); opt['k']=opt.tier.map(H.TIER_IDX); opt['d']=opt.tier.map(H.RTT); out={}
    for p in POL:
        r=H.evaluate(d,CH[p],X.CLU,I*Ifac,opt=opt); out[p]=(r.E_J.sum(),r.C_g.sum()+r.C_emb_g.sum(),r.slo_ok.mean())
    return out
rng=np.random.default_rng(42); rows=[]
nom=ev({})
for i in range(100):
    sc={k:rng.uniform(0.8,1.2) for k in PARS}; f=rng.uniform(0.8,1.2); o=ev(sc,f)
    for p in POL[1:]: rows.append(dict(draw=i,baseline=p,dE=1-o['P_proposed'][0]/o[p][0],dC=1-o['P_proposed'][1]/o[p][1],slo_P=o['P_proposed'][2],slo_b=o[p][2],**sc,Ifac=f))
mc=pd.DataFrame(rows); mc.to_csv('results/mc_uncertainty.csv',index=False)
tor=[]
for k in PARS:
    for v in (0.8,1.2):
        o=ev({k:v})
        for p in POL[1:]: tor.append(dict(param=k,factor=v,baseline=p,dE=1-o['P_proposed'][0]/o[p][0],dC=1-o['P_proposed'][1]/o[p][1]))
for p in POL[1:]: tor.append(dict(param='nominal',factor=1.0,baseline=p,dE=1-nom['P_proposed'][0]/nom[p][0],dC=1-nom['P_proposed'][1]/nom[p][1]))
pd.DataFrame(tor).to_csv('results/tornado.csv',index=False)
print(mc.groupby('baseline')[['dE','dC']].describe(percentiles=[.025,.5,.975]).round(4).T,flush=True)
# ---- oracle gap: 20 instances of 150 consecutive requests at different hours of test day 4 (perfect information MILP, HiGHS)
og=[]
for j,h in enumerate(np.linspace(0,23,20).astype(int)):
    sm=d[d.hour==h].head(150).copy()
    oc,st=P.milp_oracle(sm,X.CLU,I); pol=P.Proposed(X.CLU); pc,_=pol.decide_interval(sm,If)
    res={'oracle':oc,'P_proposed':pc,'B1_energy_greedy':P.b1_energy_greedy(sm),'B0_latency_greedy':P.b0_latency_greedy(sm)}
    v={}
    for k,ch in res.items():
        r=H.evaluate(sm,ch,X.CLU,I); E=r.E_J.sum(); Cc=(r.C_g+r.C_emb_g).sum(); v[k]=(E,Cc,r.slo_ok.mean())
    for k in res: og.append(dict(inst=j,hour=h,policy=k,E=v[k][0],C=v[k][1],slo=v[k][2],ratio_E=v[k][0]/v['oracle'][0],ratio_C=v[k][1]/v['oracle'][1],status=st))
og=pd.DataFrame(og); og.to_csv('results/oracle_gap.csv',index=False)
print(og.groupby('policy')[['ratio_E','ratio_C','slo']].agg(['mean','min','max']).round(3))
