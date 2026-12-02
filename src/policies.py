"""Policies: B0 static, B1 heuristics, B2 MILP oracle (small instance), Proposed (Lagrangian + deferral). LinUCB/NSGA-II/DRL: S5."""
import numpy as np, pandas as pd, time
from tiers import decode_at
from harness import OPT, NO, per_option, wait_time, SLO, QMIN, DT, default_option
QOK=OPT.Q.values>=QMIN
def set_qmin(q):
    global QOK; QOK=OPT.Q.values>=q
def pick(tier,model,prec,b): return int(OPT[(OPT.tier==tier)&(OPT.model==model)&(OPT.prec==prec)&(OPT.batch==b)].index[0])
def b0_cloud_L(req,**k):   return np.full(len(req),default_option())
def b0_edge_S(req,**k):    return np.full(len(req),pick('edge','S','fp16',4))
def b0_round_robin(req,**k):
    a=np.array([pick('edge','S','int8',4),pick('fog','M','int4',4),pick('cloud','L','fp16',8)]); return a[np.arange(len(req))%3]
def b1_len_threshold(req,**k):
    c=np.where(req.n_in.values<512,pick('edge','S','int8',4),np.where(req.n_in.values<2048,pick('fog','M','int4',4),default_option()))
    return c
def _est(req,q='q50'):
    E,G,S=per_option(req.n_in.values.astype(float),req[q].values.astype(float)); return E*OPT.PUE.values,G,S
def b1_energy_greedy(req,**k):
    E,_,_=_est(req); E[:,~QOK]=np.inf; return E.argmin(1)
def b1_carbon_greedy(req,I_fc=None,**k):
    E,_,_=_est(req); h=((req.t_s.values%86400)//3600).astype(int)
    C=E*I_fc[OPT.k.values][:,h].T; C[:,~QOK]=np.inf; return C.argmin(1)
def b0_latency_greedy(req,**k):
    _,_,S=_est(req,'q90'); L=OPT.d.values+S; L[:,~QOK]=np.inf; return L.argmin(1)
class Proposed:
    """Algorithms 1-2: feasibility filter with n_0.9, Lagrangian score with n_0.5, per-tier capacity duals, carbon deferral."""
    def __init__(s,clu,wE=1.0,wC=1.0,rho_tgt=0.75,eta=2.0,defer_W_h=4,defer_min=0.10,allow=None,use_load=True,use_carbon=True,nin_const=None,slo_scale=1.0):
        s.allow=np.ones(len(OPT),bool) if allow is None else allow; s.use_load=use_load; s.use_carbon=use_carbon; s.nin_const=nin_const; s.ks=slo_scale
        s.clu=clu; s.wE,s.wC=wE,wC; s.rho_tgt,s.eta=rho_tgt,eta; s.lam=np.zeros(3); s.rho_prev=np.zeros(3); s.ES_prev=np.ones(3)
        s.W=defer_W_h; s.dmin=defer_min; s.overhead=[]; s.conc_prev=np.ones(3)
    def decide_interval(s,req,I_fc):
        t0=time.process_time()
        h=((req.t_exec.values%86400)//3600).astype(int)
        nin=req.n_in.values.astype(float) if s.nin_const is None else np.full(len(req),float(s.nin_const))   # ablation: prompt length hidden
        E,G,_=per_option(nin,req.q50.values.astype(float))
        if not s.use_load: s.conc_prev[:]=1.0; s.rho_prev[:]=0.0; s.lam[:]=0.0                       # ablation: load context hidden
        beff=np.clip(s.conc_prev[OPT.k.values],1.0,OPT.batch.values)                   # expected achieved batch (previous interval)
        itl_e,ed_e=decode_at({c:OPT[c].values for c in ('n_gpu','tw','kc','P0s','P1s','b50')},beff); E=(OPT.e_p_J.values*nin[:,None]+ed_e*req.q50.values[:,None])*OPT.PUE.values+OPT.net_J_per_tok.values*(nin[:,None]+req.q50.values[:,None])
        G=OPT.n_gpu.values*(nin[:,None]*OPT.tp_s.values+req.q50.values[:,None]*itl_e)/beff
        G9=OPT.n_gpu.values*(nin[:,None]*OPT.tp_s.values+req.q90.values[:,None]*itl_e)/beff     # conservative (q0.9) GPU-time for the capacity term
        Wq=wait_time(s.rho_prev,s.clu.N*8,s.ES_prev)[OPT.k.values]
        ttft=Wq+OPT.d.values+nin[:,None]*OPT.tp_s.values
        code=(req.kind.values=='code')[:,None]
        feas=(ttft<=s.ks*np.where(code,SLO['code']['ttft'],SLO['conv']['ttft']))&(itl_e<=s.ks*np.where(code,SLO['code']['tpot'],SLO['conv']['tpot']))&QOK&s.allow   # ks: SLO margin (1 = exact)
        Inorm=I_fc[OPT.k.values][:,h].T/ I_fc.mean() if s.use_carbon else np.ones((len(req),len(OPT)))
        Cemb=G*OPT.emb_g_per_gpu_s.values; Cop=E*Inorm*I_fc.mean()/3.6e6
        score=s.wE*E/E.mean()+s.wC*(Cop+Cemb)/np.maximum((Cop+Cemb).mean(),1e-12)+s.lam[OPT.k.values]*G9/np.maximum(G9.mean(),1e-9)
        score=score-1e-9*OPT.batch.values                                          # tie-break toward the larger batch cap
        score[~feas]=np.inf
        ch=score.argmin(1); none=~np.isfinite(score.min(1)); ch[none]=default_option()   # SLO-safe fallback
        s.overhead.append((time.process_time()-t0)/max(len(req),1))
        # dual update on tier load (projected)
        g=G[np.arange(len(req)),ch]; k=OPT.k.values[ch]
        rho=np.bincount(k,g,3)/(s.clu.N*DT); s.lam=np.maximum(0,s.lam+s.eta*(rho-s.rho_tgt))
        S=req.n_in.values*OPT.tp_s.values[ch]+req.q50.values*OPT.itl_s.values[ch]   # predicted service time (no future truth)
        cnt=np.bincount(k,minlength=3); s.conc_prev=np.maximum(1.0,np.bincount(k,S,3)/DT); s.ES_prev=np.where(cnt>0,np.bincount(k,S,3)/np.maximum(cnt,1),s.ES_prev); s.rho_prev=rho
        return ch,none.sum()
    def defer(s,req,I_fc):
        """delay-tolerant requests move to the forecast-lowest-carbon hour within W h (local grid forecast)."""
        t=req.t_s.values.copy(); dt=req.delay_tol.values
        if dt.any():
            h=((t[dt]%86400)//3600).astype(int); cand=(h[:,None]+np.arange(s.W+1))%24
            If=I_fc[0][cand]; j=If.argmin(1); gain=1-If[np.arange(len(j)),j]/If[:,0]
            shift=np.where(gain>=s.dmin,j,0); t[dt]=t[dt]+shift*3600.0
        return t
def milp_oracle(req,clu,I_tier,time_limit=120):
    """Perfect-information MILP on one small instance (true n_out), solved with HiGHS via scipy.optimize.milp:
    min sum (E/Ebar + C/Cbar) x  s.t. one option per request, SLO (TTFT without queue, TPOT), Q >= Q_min, GPU-time capacity <= 0.75 N_k span."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    E,G,_=per_option(req.n_in.values.astype(float),req.n_out.values.astype(float)); E=E*OPT.PUE.values
    h=((req.t_exec.values%86400)//3600).astype(int); C=E*I_tier[OPT.k.values][:,h].T
    ttft=OPT.d.values+req.n_in.values[:,None]*OPT.tp_s.values; code=(req.kind.values=='code')[:,None]
    feas=(ttft<=np.where(code,SLO['code']['ttft'],SLO['conv']['ttft']))&(OPT.itl_s.values<=np.where(code,SLO['code']['tpot'],SLO['conv']['tpot']))&QOK
    R=len(req); rr,oo=np.nonzero(feas); nv=len(rr)
    cost=(E/E.mean()+C/C.mean())[rr,oo]
    A=lil_matrix((R+3,nv)); A[rr,np.arange(nv)]=1
    span=max(req.t_exec.max()-req.t_exec.min(),DT); kk=OPT.k.values[oo]
    for k in range(3): A[R+k,np.where(kk==k)[0]]=G[rr,oo][kk==k]
    lo=np.r_[np.ones(R),np.zeros(3)]; hi=np.r_[np.ones(R),0.75*clu.N*span]
    sol=milp(cost,constraints=LinearConstraint(A.tocsr(),lo,hi),integrality=np.ones(nv),bounds=Bounds(0,1),options={'time_limit':time_limit})
    ch=np.full(R,default_option())
    if sol.x is not None:
        sel=sol.x>0.5; ch[rr[sel]]=oo[sel]
    return ch,sol.message

class LinUCB:
    """B2 contextual bandit (disjoint LinUCB) over a reduced arm set; reward = -(normalised energy) - 5*1[SLO miss] (no-queue estimate),
    observed after execution with the true output length (bandit feedback only for the pulled arm)."""
    def __init__(s,arms,alpha=0.5,seed=0):
        s.arms=np.array(arms); s.alpha=alpha; d=6; s.A=np.stack([np.eye(d)]*len(arms)); s.bv=np.zeros((len(arms),d)); s.overhead=[]
    def ctx(s,req):
        h=req.hour.values; return np.c_[np.ones(len(req)),np.log1p(req.n_in.values)/8,np.log1p(req.q50.values)/7,(req.kind.values=='code'),np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24)]
    def decide_interval(s,req,I_fc=None):
        t0=time.process_time(); X=s.ctx(req); Ai=np.linalg.inv(s.A); th=np.einsum('aij,aj->ai',Ai,s.bv)
        ucb=X@th.T+s.alpha*np.sqrt(np.einsum('ri,aij,rj->ra',X,Ai,X)); a=ucb.argmax(1); s.overhead.append((time.process_time()-t0)/max(len(req),1))
        # feedback (true n_out, after completion)
        E,_,S=per_option(req.n_in.values.astype(float),req.n_out.values.astype(float)); E=E*OPT.PUE.values
        o=s.arms[a]; r=np.arange(len(req)); code=req.kind.values=='code'
        miss=(OPT.d.values[o]+req.n_in.values*OPT.tp_s.values[o]>np.where(code,SLO['code']['ttft'],SLO['conv']['ttft']))|(OPT.itl_s.values[o]>np.where(code,SLO['code']['tpot'],SLO['conv']['tpot']))
        rew=-E[r,o]/np.median(E[:,default_option()])-5*miss
        for j in np.unique(a):
            m=a==j; s.A[j]+=X[m].T@X[m]; s.bv[j]+=X[m].T@rew[m]
        return o,0
