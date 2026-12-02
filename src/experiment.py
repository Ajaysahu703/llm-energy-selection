"""S5 experiment engine: seeded streams, predictor, carbon scenarios, policy runs, hourly aggregation with checkpoints.
Labels: energy/carbon = modelled; latency/SLO = simulated; decision time = measured CPU time."""
import sys, os, json, time
import numpy as np, pandas as pd, lightgbm as lgb
import harness as H, policies as P
from harness import OPT, Cluster, evaluate, DT, default_option
CLU=Cluster(json.load(open('results/cluster_sizing.json'))['devices'])
SC=json.load(open('results/s4_splits_scenarios.json'))['carbon']['regions']
REG={'IN':SC['India']['I_mean_g_per_kWh'],'US':SC['United States']['I_mean_g_per_kWh'],'FR':SC['France']['I_mean_g_per_kWh']}
FEAT=['log_in','hour','is_code','prev_med']
def stream(seed,days,L=1.0,src='d1'):
    if src=='d1':
        d=pd.read_parquet(f'data/sample_seed{seed}.parquet'); d=d[(d.u<0.02*L)&d.day.isin(days)].copy()
    return add_features(d)
def add_features(d):
    d=d.sort_values('t_s',kind='stable').reset_index(drop=True)
    d['interval']=(d.t_s//DT).astype(int); d['is_code']=(d.kind=='code').astype(int); d['log_in']=np.log1p(d.n_in)
    pm=d.groupby(['kind','interval']).n_out.median().groupby(level=0).shift(1).rename('prev_med').reset_index()   # completed requests only
    d=d.merge(pm,on=['kind','interval'],how='left'); d['prev_med']=d.prev_med.fillna(d.groupby('kind').n_out.transform('median'))
    return d
_PRED={}
def predictor(seed):
    if seed in _PRED: return _PRED[seed]
    tr=stream(seed,[0,1,2,3])
    m={a:lgb.LGBMRegressor(objective='quantile',alpha=a,n_estimators=200,learning_rate=0.05,num_leaves=31,verbose=-1,random_state=seed).fit(tr[FEAT],tr.n_out) for a in (0.5,0.9)}
    m['const']=dict(q50=float(tr.n_out.median()),q90=float(tr.n_out.quantile(0.9)),n_in=float(tr.n_in.median())); _PRED[seed]=m; return m
def predict(d,m):
    d['q50']=np.maximum(1,m[0.5].predict(d[FEAT])); d['q90']=np.maximum(d.q50,m[0.9].predict(d[FEAT])); return d
def carbon(place='same',a=0.25,seed=0,region='IN'):
    """3x24 realised and forecast intensity (g/kWh). Tiers on the same grid share one realised series and one forecast.
    place: same = all tiers on `region`; shift = edge and fog on `region`, cloud on FR (low-carbon)."""
    rng=np.random.default_rng(500+seed); h=np.arange(24)
    def grid(I0):
        e=rng.standard_normal(24); ar=np.zeros(24)
        for t in range(24): ar[t]=(0.9*ar[t-1] if t else 0)+np.sqrt(1-0.81)*e[t]
        prof=I0*(1+a*np.cos(2*np.pi*(h-19)/24)); return prof*(1+0.03*ar), prof*(1+0.05*rng.standard_normal(24))
    loc=grid(REG[region]); rem=grid(REG['FR']) if place=='shift' else loc
    I_true=np.vstack([loc[0],loc[0],rem[0]]); I_fc=np.vstack([loc[1],loc[1],rem[1]])
    return I_true,I_fc
def run_seq(pol,d,I_fc):
    ch=np.empty(len(d),int); idx=0; nfb=0
    for iv,g in d.groupby('interval',sort=True):
        c,n=pol.decide_interval(g,I_fc); ch[idx:idx+len(g)]=c; idx+=len(g); nfb+=n
    return ch,nfb
def hourly(res,name,meta):
    r=res.assign(tok=res.n_out,e=(res.tier=='edge'),f=(res.tier=='fog'),c=(res.tier=='cloud'))
    g=r.groupby('hour_abs').agg(n=('E_J','size'),E=('E_J','sum'),Enet=('E_net_J','sum'),C=('C_g','sum'),Cemb=('C_emb_g','sum'),tok=('tok','sum'),
        slo=('slo_ok','sum'),Q=('Q','sum'),trunc=('trunc','sum'),n_edge=('e','sum'),n_fog=('f','sum'),n_cloud=('c','sum'),
        ttft_p95=('ttft',lambda x: np.percentile(np.where(np.isfinite(x),x,1e6),95))).reset_index()
    for k,v in meta.items(): g[k]=v
    g['policy']=name; return g
