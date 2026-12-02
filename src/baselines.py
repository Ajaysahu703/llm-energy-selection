"""B2 baselines tuned/trained on TUNE days only: NSGA-II routing table (pymoo) and a DQN-style value network (PyTorch, CPU).
NSGA-II: 6 request classes (kind x prompt-length bin) -> one option each; objectives = modelled energy per request, simulated SLO-violation rate.
DQN: one-step (discount 0) value network over 8 arms; state = prompt length, predicted lengths, kind, hour, carbon forecast, own tier utilisation
     of the previous interval; trained online with epsilon-greedy exploration and bandit feedback (reward of the pulled arm only)."""
import numpy as np, pandas as pd, time, torch, torch.nn as nn
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.optimize import minimize
from harness import OPT, evaluate, DT, default_option
import policies as P
BINS=[512,2048]
def req_class(d): return (d.kind.values=='code').astype(int)*3+np.digitize(d.n_in.values,BINS)
class NSGATable:
    def __init__(s,table): s.table=np.asarray(table); s.overhead=[]
    def __call__(s,d,**k):
        t=time.process_time(); c=s.table[req_class(d)]; s.overhead.append((time.process_time()-t)/max(len(d),1)); return c
def tune_nsga(d,clu,I,qmin,pop=40,gen=40,seed=0,slo_cap=0.01):
    allowed=np.where(OPT.Q.values>=qmin)[0]
    class Pr(Problem):
        def __init__(s): super().__init__(n_var=6,n_obj=2,xl=0,xu=len(allowed)-1,vtype=int)
        def _evaluate(s,X,out,*a,**k):
            F=[]
            for x in X:
                r=evaluate(d,allowed[x.astype(int)][req_class(d)],clu,I); F.append([r.E_J.mean(),1-r.slo_ok.mean()])
            out['F']=np.array(F)
    alg=NSGA2(pop_size=pop,sampling=IntegerRandomSampling(),crossover=SBX(prob=0.9,eta=15,vtype=float,repair=RoundingRepair()),
              mutation=PM(eta=20,vtype=float,repair=RoundingRepair()),eliminate_duplicates=True)
    res=minimize(Pr(),alg,('n_gen',gen),seed=seed,verbose=False)
    X,F=np.atleast_2d(res.X),np.atleast_2d(res.F); ok=F[:,1]<=slo_cap
    j=np.argmin(np.where(ok,F[:,0],np.inf)) if ok.any() else np.argmin(F[:,1])
    return allowed[X[j].astype(int)],F,j
ARMS=[('edge','M','int8',4),('edge','L','int4',4),('fog','M','int8',8),('fog','L','int4',8),('cloud','M','int8',16),('cloud','M','fp16',8),('cloud','L','int8',16),('cloud','L','fp16',8)]
class DQN:
    def __init__(s,clu,qmin,seed=0,eps=0.15,lr=3e-3):
        torch.manual_seed(seed); s.rng=np.random.default_rng(seed); s.clu=clu
        arms=[P.pick(*a) for a in ARMS]; s.arms=np.array([a for a in arms if OPT.Q.values[a]>=qmin] or [default_option()])
        s.net=nn.Sequential(nn.Linear(12,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,len(s.arms)))
        s.opt=torch.optim.Adam(s.net.parameters(),lr=lr); s.eps=eps; s.rho=np.zeros(3); s.overhead=[]; s.train_mode=False
    def state(s,d,I_fc):
        h=((d.t_exec.values%86400)//3600).astype(int); If=I_fc[:,h].T/I_fc.mean()
        X=np.c_[np.log1p(d.n_in.values)/8,np.log1p(d.q50.values)/7,np.log1p(d.q90.values)/7,d.kind.values=='code',np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24),If,np.tile(s.rho,(len(d),1))]
        return torch.tensor(X,dtype=torch.float32)
    def decide_interval(s,d,I_fc,I_true=None):
        t=time.process_time(); X=s.state(d,I_fc)
        with torch.no_grad(): a=s.net(X).argmax(1).numpy()
        if s.train_mode:
            ex=s.rng.random(len(d))<s.eps; a[ex]=s.rng.integers(0,len(s.arms),ex.sum())
        else: s.overhead.append((time.process_time()-t)/max(len(d),1))
        o=s.arms[a]; r=evaluate(d,o,s.clu,I_true if I_true is not None else I_fc)
        s.rho=np.array([r.rho[r.tier==k].max() if (r.tier==k).any() else 0.0 for k in ('edge','fog','cloud')])
        s.rho=np.minimum(s.rho,2.0)
        if s.train_mode:                                    # bandit feedback for the pulled arm only
            ref=s.Eref; rew=-(r.E_J.values/ref)-(r.C_g.values+r.C_emb_g.values)/s.Cref-5.0*(~r.slo_ok.values)
            q=s.net(X)[torch.arange(len(d)),torch.tensor(a)]
            loss=((q-torch.tensor(rew,dtype=torch.float32))**2).mean(); s.opt.zero_grad(); loss.backward(); s.opt.step()
        return o,0
    def train(s,d,I_true,I_fc,passes=2):
        s.train_mode=True
        from harness import per_option
        E,_,_=per_option(d.n_in.values.astype(float),d.q50.values.astype(float))
        s.Eref=float(np.median(E[:,P.pick('cloud','M','int8',16)]*OPT.PUE.values[P.pick('cloud','M','int8',16)]))   # reward scale: typical request on a mid option
        s.Cref=s.Eref*float(I_true.mean())/3.6e6
        for p in range(passes):
            s.rho[:]=0
            for iv,g in d.groupby('interval',sort=True): s.decide_interval(g,I_fc,I_true)
        s.train_mode=False; s.rho[:]=0
