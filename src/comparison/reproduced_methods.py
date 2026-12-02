"""Published methods reproduced on the same traces, energy model and SLOs (adapted to the knob space of this study).
R1  DynamoLLM-adapted (Stojkovic et al., HPCA 2025): requests binned by input length x predicted output length (3x3 classes);
    every re-planning period (5 min) each class gets the energy-minimal option that meets the SLO and Q_min at the class's
    expected load; one configuration per class (instance pool), not per request. DVFS and tensor parallelism are outside this
    study's knob space and are not modelled.
R2  A3C-R2N2-adapted (Tuli et al., IEEE TMC 2022): actor-critic scheduler with a recurrent (GRU) state of tier utilisation and
    energy, trained on tune days with a weighted energy + SLO-violation reward. One synchronous worker (A2C) replaces the
    asynchronous workers (single CPU); actions = the 8 arms used by the other learned baselines.
R3  CICS-adapted (Radovanovic et al., IEEE TPWRS 2023): day-ahead virtual capacity curve (VCC) for delay-tolerant requests from
    the carbon-intensity forecast (linear programme: minimise forecast carbon of flexible volume subject to daily volume
    conservation and an hourly cap); flexible requests are released FIFO under the curve within the same day."""
import numpy as np, pandas as pd, time, torch, torch.nn as nn
from scipy.optimize import linprog
from harness import OPT, evaluate, per_option, wait_time, SLO, DT, default_option
from tiers import decode_at
import policies as P
NIN_BINS=[512,2048]; NOUT_BINS=[32,256]
DEC={c:OPT[c].values for c in ('n_gpu','tw','kc','P0s','P1s','b50')}
class DynamoAdapted:
    def __init__(s,clu,period_s=300):
        s.clu=clu; s.T=period_s; s.table={}; s.overhead=[]; s.rho_prev=np.zeros(3); s.ES_prev=np.ones(3)
    def cls(s,d): return np.digitize(d.n_in.values,NIN_BINS)*3+np.digitize(d.q50.values,NOUT_BINS)
    def plan(s,d):
        """per class (largest volume first): min-energy option meeting the SLO at the class's p99 prompt length and Q_min,
        subject to remaining tier GPU-time capacity (0.75 x devices x period), with the class's pool concurrency setting the batch."""
        c=s.cls(d); left=0.75*s.clu.N*s.T; tab={}
        ks,cnt=np.unique(c,return_counts=True)
        for k in ks[np.argsort(-cnt)]:
            g=d[c==k]; ni=g.n_in.values.astype(float); no=g.q50.values.astype(float); code=(g.kind.values=='code').any()
            S=ni.sum()*OPT.tp_s.values+no.sum()*OPT.itl_s.values          # total service time of the class on each option
            beff=np.clip(S/s.T,1,OPT.batch.values); itl,ed=decode_at(DEC,beff)
            E=(OPT.e_p_J.values*ni.sum()+ed*no.sum())*OPT.PUE.values
            G=OPT.n_gpu.values*(ni.sum()*OPT.tp_s.values+no.sum()*itl)/beff
            Wq=wait_time(s.rho_prev,s.clu.N*8,s.ES_prev)[OPT.k.values]
            slo_t=SLO['code']['ttft'] if code else SLO['conv']['ttft']; slo_p=SLO['code']['tpot'] if code else SLO['conv']['tpot']
            ok=(Wq+OPT.d.values+np.quantile(ni,0.99)*OPT.tp_s.values<=slo_t)&(itl<=slo_p)&P.QOK&(G<=left[OPT.k.values])
            E=E-1e-9*OPT.batch.values                                    # tie-break toward the larger batch cap
            if not ok.any(): ok=(itl<=slo_p)&P.QOK                           # queue cannot be met: fall back to the cheapest SLO-capable option
            o=int(np.argmin(np.where(ok,E,np.inf))) if ok.any() else default_option()
            tab[k]=o; left[OPT.k.values[o]]-=G[o]
        s.table=tab
    def run(s,d):
        ch=np.empty(len(d),int); idx=0; per=(d.t_exec//s.T).astype(int)
        prev=None
        for p,g in d.groupby(per,sort=True):
            t=time.process_time()
            if prev is not None: s.plan(prev)                         # plan for this period from the previous period's requests (load forecast = last period)
            c=s.cls(g); out=np.array([s.table.get(k,default_option()) for k in c]); s.overhead.append((time.process_time()-t)/len(g))
            r=evaluate(g,out,s.clu,np.ones((3,24)))                   # observe own utilisation of the finished period (load signal)
            s.rho_prev=np.array([r.rho[r.tier==k].max() if (r.tier==k).any() else 0. for k in ('edge','fog','cloud')]); s.rho_prev=np.minimum(s.rho_prev,0.99)
            ch[idx:idx+len(g)]=out; idx+=len(g); prev=g
        return ch
class A3CAdapted:
    def __init__(s,clu,qmin,seed=0,lr=2e-3,w_e=1.0,w_slo=5.0):
        torch.manual_seed(seed); s.clu=clu; s.rng=np.random.default_rng(seed)
        arms=[P.pick(*a) for a in __import__('baselines2').ARMS]; s.arms=np.array([a for a in arms if OPT.Q.values[a]>=qmin] or [default_option()])
        s.gru=nn.GRUCell(6,16); s.h=torch.zeros(1,16)
        s.body=nn.Sequential(nn.Linear(9+16,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU()); s.pi=nn.Linear(64,len(s.arms)); s.v=nn.Linear(64,1)
        s.opt=torch.optim.Adam(list(s.gru.parameters())+list(s.body.parameters())+list(s.pi.parameters())+list(s.v.parameters()),lr=lr)
        s.host=np.zeros(6); s.overhead=[]; s.train_mode=False; s.w_e,s.w_slo=w_e,w_slo
    def feats(s,d,I_fc):
        h=((d.t_exec.values%86400)//3600).astype(int); If=I_fc[:,h].T/I_fc.mean()
        return torch.tensor(np.c_[np.log1p(d.n_in.values)/8,np.log1p(d.q50.values)/7,np.log1p(d.q90.values)/7,d.kind.values=='code',np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24),If],dtype=torch.float32)
    def decide_interval(s,d,I_fc,I_true=None):
        t=time.process_time()
        hs=s.gru(torch.tensor(s.host,dtype=torch.float32)[None],s.h)            # residual-recurrent host state (R2N2 analogue)
        X=torch.cat([s.feats(d,I_fc),hs.expand(len(d),-1)],1); z=s.body(X); logits=s.pi(z)
        if s.train_mode: a=torch.distributions.Categorical(logits=logits).sample().numpy()
        else: a=logits.argmax(1).numpy(); s.overhead.append((time.process_time()-t)/max(len(d),1))
        o=s.arms[a]; r=evaluate(d,o,s.clu,I_true if I_true is not None else I_fc)
        rho=np.array([r.rho[r.tier==k].max() if (r.tier==k).any() else 0. for k in ('edge','fog','cloud')])
        if s.train_mode:
            rew=torch.tensor(-s.w_e*(r.E_J.values/s.Eref)-s.w_slo*(~r.slo_ok.values),dtype=torch.float32)
            v=s.v(z).squeeze(1); adv=rew-v.detach(); lp=torch.log_softmax(logits,1)[torch.arange(len(d)),torch.tensor(a)]
            ent=-(torch.softmax(logits,1)*torch.log_softmax(logits,1)).sum(1).mean()
            loss=-(lp*adv).mean()+0.5*((rew-v)**2).mean()-0.01*ent; s.opt.zero_grad(); loss.backward(); s.opt.step()
        s.h=hs.detach(); s.host=np.r_[np.minimum(rho,2.0),r.E_J.mean()/s.Eref,r.slo_ok.mean(),len(d)/200.0]
        return o,0
    def train(s,d,I_true,I_fc,passes=3):
        E,_,_=per_option(d.n_in.values.astype(float),d.q50.values.astype(float))
        s.Eref=float(np.median(E[:,P.pick('cloud','M','int8',16)])); s.train_mode=True
        for p in range(passes):
            s.h=torch.zeros(1,16); s.host[:]=0
            for iv,g in d.groupby('interval',sort=True): s.decide_interval(g,I_fc,I_true)
        s.train_mode=False; s.h=torch.zeros(1,16); s.host[:]=0
def cics_release(d,I_fc,flex_profile,cap_factor=1.5):
    """CICS-adapted: day-ahead VCC for flexible (delay-tolerant) requests. flex_profile = expected flexible requests per hour
    (from tune days). LP: min sum_h I_fc[h]*F[h] s.t. sum F = sum profile, 0 <= F[h] <= cap_factor*mean(profile),
    cumulative F <= cumulative arrivals (no work before it arrives). Requests are then released FIFO under F."""
    I=I_fc[0]; A=flex_profile; n=24; cap=cap_factor*A.mean()
    Aub=np.tril(np.ones((n,n))); bub=np.cumsum(A)                       # cumulative release <= cumulative arrival
    res=linprog(I,A_ub=Aub,b_ub=bub,A_eq=np.ones((1,n)),b_eq=[A.sum()],bounds=[(0,cap)]*n,method='highs'); F=res.x
    t=d.t_s.values.copy(); fl=np.where(d.delay_tol.values)[0]; fl=fl[np.argsort(t[fl])]
    day0=(t[fl]//86400)*86400; out=t.copy()
    for day in np.unique(day0):
        idx=fl[day0==day]; quota=F/F.sum()*len(idx); cum=np.cumsum(quota); k=0
        for h in range(24):
            while k<len(idx) and k<cum[h]:
                arr=t[idx[k]]; out[idx[k]]=max(arr,day+h*3600.0); k+=1
        out[idx[k:]]=t[idx[k:]]
    return out,F
