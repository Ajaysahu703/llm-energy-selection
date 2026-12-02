"""Trace-driven evaluation harness (interval-based, vectorised).  All energy/carbon outputs: MODELLED; latency: SIMULATED.
Per request r and option o:  E = (e_p*n_in + e_d(b)*n_out)*PUE_k + E_net ;  C = E*I_k(t)/3.6e6 [g]
GPU-time g = n_gpu*(n_in*tp + n_out*itl)/b ;  tier utilisation rho_k = sum g / (N_k*dt)
TTFT = W_k(rho) + d_path + n_in*tp   (Sakasegawa M/G/c waiting-time approximation) ; TPOT = itl(b)."""
import numpy as np, pandas as pd, time, json
from tiers import option_table, TIERS, decode_at
OPT=pd.DataFrame(option_table()); NO=len(OPT)
TIER_IDX={t:i for i,t in enumerate(TIERS)}; OPT['k']=OPT.tier.map(TIER_IDX)
RTT={'edge':0.005,'fog':0.020,'cloud':0.080}                 # one-way path delay s (assumption; S2 link model)
OPT['d']=OPT.tier.map(RTT)
SLO={'conv':dict(ttft=2.0,tpot=0.20),'code':dict(ttft=1.0,tpot=0.05)}   # design choice; swept in S5
QMIN=0.85; DT=60.0                                          # quality floor (swept 0.75/0.85/0.95 in S5); control interval s
def default_option():   # SLO-safe default: cloud, largest model, FP16, b=8
    return int(OPT[(OPT.tier=='cloud')&(OPT.model=='L')&(OPT.prec=='fp16')&(OPT.batch==8)].index[0])
def wait_time(rho,c,ES,cs2=1.0):
    rho=np.minimum(rho,0.999); return (rho**(np.sqrt(2*(c+1))-1))/(c*(1-rho))*ES*(1+cs2)/2
class Cluster:
    def __init__(s,N): s.N=np.array([N['edge'],N['fog'],N['cloud']],float)   # devices (GPUs) per tier
def per_option(n_in,n_out):
    """matrices (R x O) of energy [J, before PUE, network added], gpu-time [s], service time [s]"""
    ni=n_in[:,None]; no=n_out[:,None]
    E=OPT.e_p_J.values*ni+OPT.e_d_J.values*no+OPT.net_J_per_tok.values*(ni+no)/OPT.PUE.values
    S=ni*OPT.tp_s.values+no*OPT.itl_s.values
    G=OPT.n_gpu.values*S/OPT.batch.values
    return E,G,S
def evaluate(req,choice,clu,I_tier,cap=None,opt=None):
    """Ground-truth accounting for chosen options. req: DataFrame(t_s,n_in,n_out,kind,interval). Returns per-request frame."""
    o=(OPT if opt is None else opt).iloc[np.asarray(choice)].reset_index(drop=True); n_out=req.n_out.values.astype(float)
    trunc=np.zeros(len(req),bool)
    if cap is not None: trunc=n_out>cap; n_out=np.minimum(n_out,cap)
    # achieved batch: streams of the same option in an interval share instances (Little's law: concurrency = sum S / dt)
    S0=req.n_in.values*o.tp_s.values+n_out*o.itl_s.values
    # requests on the same (tier, model, precision) share one instance pool; the batch knob caps each request's batch
    b=o.batch.values.astype(float)
    grp=pd.DataFrame({'iv':req.interval.values,'pool':(o.tier+o.model+o.prec).values,'S':S0,'b':b})
    gg=grp.groupby(['iv','pool']); conc=gg.S.transform('sum').values/DT; bmax=gg.b.transform('max').values
    m_inst=np.ceil(np.maximum(conc,1e-9)/bmax); beff=np.clip(conc/m_inst,1.0,b)
    itl,e_d=decode_at(o,beff)
    E_it=o.e_p_J.values*req.n_in.values+e_d*n_out
    E_net=o.net_J_per_tok.values*(req.n_in.values+n_out)
    E=E_it*o.PUE.values+E_net
    hour=((req.t_exec.values%86400)//3600).astype(int)
    C=E/3.6e6*I_tier[o.k.values,hour]                        # g CO2e (I in g/kWh)
    S=req.n_in.values*o.tp_s.values+n_out*itl; G=o.n_gpu.values*S/beff
    C_emb=G*o.emb_g_per_gpu_s.values                           # embodied share (g CO2e)
    df=pd.DataFrame({'interval':req.interval.values,'k':o.k.values,'G':G,'S':S})
    agg=df.groupby(['interval','k']).agg(G=('G','sum'),ES=('S','mean'),n=('S','size')).reset_index()
    agg['rho']=agg.G/(clu.N[agg.k]*DT); agg['W']=wait_time(agg.rho.values,clu.N[agg.k]*8,agg.ES.values)
    agg.loc[agg.rho>=1,'W']=np.inf
    W=df.merge(agg[['interval','k','W','rho']],on=['interval','k'],how='left')
    ttft=W.W.values+o.d.values+req.n_in.values*o.tp_s.values
    tpot=itl
    slo_t=np.where(req.kind=='code',SLO['code']['ttft'],SLO['conv']['ttft']); slo_p=np.where(req.kind=='code',SLO['code']['tpot'],SLO['conv']['tpot'])
    ok=(ttft<=slo_t)&(tpot<=slo_p)
    return pd.DataFrame({'E_J':E,'E_net_J':E_net,'C_g':C,'C_emb_g':C_emb,'n_in':req.n_in.values,'hour_abs':(req.t_s.values//3600).astype(int),'ttft':ttft,'tpot':tpot,'slo_ok':ok,'Q':o.Q.values,'trunc':trunc,'tier':o.tier.values,
                         'model':o.model.values,'prec':o.prec.values,'batch':o.batch.values,'n_out':n_out,'rho':W.rho.values,'beff':beff})
def summary(res,name):
    tok=res.n_out.sum()
    return dict(policy=name,n=len(res),E_req_J=res.E_J.mean(),E_per_1k_tok_J=1000*res.E_J.sum()/tok,C_req_mg=1000*res.C_g.mean(),Cemb_req_mg=1000*res.C_emb_g.mean(),SCI_mg_per_1k_tok=1e6*(res.C_g.sum()+res.C_emb_g.sum())/tok,
                slo_att=res.slo_ok.mean(),Q_mean=res.Q.mean(),trunc_rate=res.trunc.mean(),
                share_edge=(res.tier=='edge').mean(),share_fog=(res.tier=='fog').mean(),share_cloud=(res.tier=='cloud').mean(),
                beff_mean=res.beff.mean(),ttft_p95=np.percentile(res.ttft[np.isfinite(res.ttft)],95) if np.isfinite(res.ttft).any() else np.inf,rho_max=res.rho.max())
