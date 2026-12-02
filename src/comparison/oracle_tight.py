# Oracle gap under BINDING capacity, with one consistent GPU-time definition (nominal batch) for the MILP and the engine.
# Tests the Lagrangian core of Algorithm 2: per-request scores + projected subgradient on tier capacity duals + greedy repair.
import sys; sys.path.insert(0,'code')
import numpy as np, pandas as pd, json
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
import exp as X, policies as P, harness as H
P.set_qmin(0.85)
d=X.predict(X.stream(0,[4]),X.predictor(0)); d['t_exec']=d.t_s; I,If=X.carbon('same',0.25,0)
def model(sm,nout):
    E,G,_=H.per_option(sm.n_in.values.astype(float),nout); E=E*H.OPT.PUE.values
    h=((sm.t_exec.values%86400)//3600).astype(int); C=E*I[H.OPT.k.values][:,h].T
    code=(sm.kind.values=='code')[:,None]
    feas=(H.OPT.d.values+sm.n_in.values[:,None]*H.OPT.tp_s.values<=np.where(code,1.0,2.0))&(H.OPT.itl_s.values<=np.where(code,0.05,0.20))&P.QOK
    return E,C,G,feas
def solve_milp(cost,G,feas,cap):
    R=cost.shape[0]; rr,oo=np.nonzero(feas); nv=len(rr); A=lil_matrix((R+3,nv)); A[rr,np.arange(nv)]=1; kk=H.OPT.k.values[oo]
    for k in range(3): A[R+k,np.where(kk==k)[0]]=G[rr,oo][kk==k]
    s=milp(cost[rr,oo],constraints=LinearConstraint(A.tocsr(),np.r_[np.ones(R),np.zeros(3)],np.r_[np.ones(R),cap]),integrality=np.ones(nv),bounds=Bounds(0,1),options={'time_limit':120})
    if s.x is None: return None,None
    ch=np.full(R,-1); sel=s.x>0.5; ch[rr[sel]]=oo[sel]; return ch,s.fun
def lagrangian(cost,G,feas,cap,iters=300):
    R=cost.shape[0]; lam=np.zeros(3); best=None; bestv=np.inf; dual=-np.inf; r=np.arange(R); kk=H.OPT.k.values
    for t in range(1,iters+1):
        sc=np.where(feas,cost+lam[kk]*G,np.inf); ch=sc.argmin(1)
        use=np.bincount(kk[ch],G[r,ch],3); dual=max(dual,sc[r,ch].sum()-lam@cap)
        ch=repair(ch,cost,G,feas,cap); 
        if ch is not None:
            v=cost[r,ch].sum()
            if v<bestv: bestv,best=v,ch.copy()
        lam=np.maximum(0,lam+(1.0/np.sqrt(t))*(use-cap)/np.maximum(cap,1e-9)*np.abs(cost).mean()/np.maximum(G.mean(),1e-9))
    return best,bestv,dual
def repair(ch,cost,G,feas,cap):
    ch=ch.copy(); r=np.arange(len(ch)); kk=H.OPT.k.values
    for _ in range(len(ch)*3):
        use=np.bincount(kk[ch],G[r,ch],3); over=np.where(use>cap+1e-9)[0]
        if not len(over): return ch
        k=over[0]; cand=np.where(kk[ch]==k)[0]; best=(np.inf,None,None)
        for i in cand:                                           # cheapest move per GPU-second freed on the over-full tier
            alt=np.where(feas[i]&((kk!=k)|(G[i]<G[i,ch[i]])))[0]
            for o in alt:
                nu=np.bincount(kk[[o]],[G[i,o]],3); freed=G[i,ch[i]]-(G[i,o] if kk[o]==k else 0)
                if freed<=0 or np.any((use+nu-np.where(np.arange(3)==k,G[i,ch[i]],0))[np.arange(3)!=k]>cap[np.arange(3)!=k]): continue
                rate=(cost[i,o]-cost[i,ch[i]])/freed
                if rate<best[0]: best=(rate,i,o)
        if best[1] is None: return None
        ch[best[1]]=best[2]
    return None
rows=[]
for j,h in enumerate(np.linspace(0,23,20).astype(int)):
    sm=d[d.hour==h].head(150).copy()
    for info,nout in (('true',sm.n_out.values.astype(float)),('predicted',sm.q50.values.astype(float)),('predicted_q90_capacity',sm.q50.values.astype(float))):
        E,C,G,feas=model(sm,nout); cost=E/E.mean()+C/C.mean()
        if info=='predicted_q90_capacity': G=model(sm,sm.q90.values.astype(float))[2]       # as in the engine: capacity term uses q0.9
        r=np.arange(len(sm)); free=np.where(feas,cost,np.inf).argmin(1); use=np.bincount(H.OPT.k.values[free],G[r,free],3)
        cap=np.maximum(use*np.array([1,1,0.5]),0)+np.array([1,1,0])*0.75*X.CLU.N*H.DT   # cloud capacity = 50% of its unconstrained use -> binding
        Et,Ct,Gt,ft=model(sm,sm.n_out.values.astype(float)); costT=Et/Et.mean()+Ct/Ct.mean()   # score every plan with TRUE lengths
        f=0.5
        while True:                                              # tighten the cloud as far as the MILP stays feasible (start at 50%)
            cap[2]=f*use[2]; oc,ov=solve_milp(costT,Gt,ft,cap)
            if oc is not None: break
            f+=0.05
        lc,lv,dv=lagrangian(cost,G,feas,cap)
        ok=lc is not None
        eng=costT[r,lc].sum() if ok else np.nan; useT=np.bincount(H.OPT.k.values[lc],Gt[r,lc],3) if ok else np.full(3,np.nan)
        rows.append(dict(inst=j,hour=h,info=info,milp_obj=ov,engine_obj=eng,gap_pct=100*(eng/ov-1),dual_gap_pct=100*(lv/dv-1) if info=='true' else np.nan,
                         cloud_cap_use_engine=useT[2]/cap[2],cloud_cap_use_milp=np.bincount(H.OPT.k.values[oc],Gt[r,oc],3)[2]/cap[2],cloud_cap_factor=f))
og=pd.DataFrame(rows); og.to_csv('results/oracle_gap_tight.csv',index=False)
print(og.groupby('info')[['gap_pct','dual_gap_pct','cloud_cap_use_engine','cloud_cap_use_milp','cloud_cap_factor']].describe(percentiles=[.5]).round(3).T)
