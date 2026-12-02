# Oracle gap with binding capacity: same 20 instances as s5_04 but tier capacity reduced so that the GPU-time constraint binds.
import sys; sys.path.insert(0,'code')
import numpy as np, pandas as pd, exp as X, policies as P, harness as H
P.set_qmin(0.85)
d=X.predict(X.stream(0,[4]),X.predictor(0)); d['t_exec']=d.t_s; I,If=X.carbon('same',0.25,0); og=[]
for fac in (0.25,0.1):
    clu=H.Cluster({'edge':8*fac,'fog':4*fac,'cloud':4*fac})
    for j,h in enumerate(np.linspace(0,23,20).astype(int)):
        sm=d[d.hour==h].head(150).copy(); oc,st=P.milp_oracle(sm,clu,I)
        pol=P.Proposed(clu); pol.rho_prev=np.zeros(3)
        # give the proposed engine the same information horizon as one control interval: two passes so its duals react to the instance load
        pc,_=pol.decide_interval(sm,If); pc,_=pol.decide_interval(sm,If)
        span=max(sm.t_exec.max()-sm.t_exec.min(),H.DT)
        for k,ch in {'oracle':oc,'P_proposed':pc,'B1_energy_greedy':P.b1_energy_greedy(sm)}.items():
            E,G,_=H.per_option(sm.n_in.values.astype(float),sm.n_out.values.astype(float)); E=E*H.OPT.PUE.values
            r=np.arange(len(sm)); e=E[r,ch].sum(); g=np.bincount(H.OPT.k.values[ch],G[r,ch],3)/(0.75*clu.N*span)
            og.append(dict(fac=fac,inst=j,policy=k,E=e,max_cap_use=g.max(),status=st))
og=pd.DataFrame(og); base=og[og.policy=='oracle'].set_index(['fac','inst']).E
og['ratio_E']=og.apply(lambda r: r.E/base[(r.fac,r.inst)],axis=1); og.to_csv('results/oracle_gap_tight.csv',index=False)
print(og.groupby(['fac','policy'])[['ratio_E','max_cap_use']].agg(['mean','min','max']).round(3))
