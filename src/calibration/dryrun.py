# S4 step 7: train length predictor (tune days only), dry run all implemented policies on ONE test day of D1-2024 (thinned).
import sys; sys.path.insert(0,'code')
import numpy as np, pandas as pd, lightgbm as lgb, json, time, resource
from harness import OPT, Cluster, evaluate, summary, DT, default_option, per_option
import policies as P
SEED=0; rng=np.random.default_rng(SEED); THIN=0.02; TEST_DAY=4
def load(kind):
    d=pd.read_parquet(f'data/proc/d1_2024_{kind}.parquet'); d['kind']=kind; return d
D=pd.concat([load('conv'),load('code')]); D=D.sort_values('t_s').reset_index(drop=True)
D=D[rng.random(len(D))<THIN].reset_index(drop=True)                # Bernoulli thinning keeps burst shape
# --- context feature: previous-interval median output length per kind (known at decision time: completed requests)
D['interval']=(D.t_s//DT).astype(int)
pm=D.groupby(['kind','interval']).n_out.median().groupby(level=0).shift(1).rename('prev_med').reset_index()
D=D.merge(pm,on=['kind','interval'],how='left'); D['prev_med']=D.prev_med.fillna(D.n_out.median())
D['is_code']=(D.kind=='code').astype(int); D['log_in']=np.log1p(D.n_in)
X=['log_in','hour','is_code','prev_med']
tr=D[D.day.isin([0,1,2,3])]; te=D[D.day==TEST_DAY].copy()
mods={}
for a in (0.5,0.9):
    mods[a]=lgb.LGBMRegressor(objective='quantile',alpha=a,n_estimators=200,learning_rate=0.05,num_leaves=31,verbose=-1,random_state=SEED).fit(tr[X],tr.n_out)
te['q50']=np.maximum(1,mods[0.5].predict(te[X])); te['q90']=np.maximum(te.q50,mods[0.9].predict(te[X]))
cov=float((te.n_out<=te.q90).mean()); mae50=float((te.n_out-te.q50).abs().mean())
pin=lambda y,q,a: np.mean(np.maximum(a*(y-q),(a-1)*(y-q)))
pred_rep={'train_rows':len(tr),'test_rows':len(te),'coverage_q90':cov,'MAE_q50':mae50,'pinball_q50':pin(te.n_out,te.q50,0.5),'pinball_q90':pin(te.n_out,te.q90,0.9),
          'naive_pinball_q50':pin(te.n_out,np.full(len(te),tr.n_out.median()),0.5)}
print('predictor',pred_rep,flush=True)
# --- carbon scenario: IN grid (670 g/kWh, 2025, reported) for all tiers, diurnal a=0.25 peak 19 h (modelled)
sc=json.load(open('results/s4_splits_scenarios.json')); Im=sc['carbon']['regions']['India']['I_mean_g_per_kWh']
hrs=np.arange(24); prof=Im*(1+0.25*np.cos(2*np.pi*(hrs-19)/24))
I_true=np.vstack([prof*(1+0.03*rng.standard_normal(24))]*3)          # realised (used for accounting)
I_fc=np.vstack([prof*(1+0.05*rng.standard_normal(24))]*3)            # forecast (used for decisions; never the truth)
te['delay_tol']=rng.random(len(te))<0.20                               # scenario: 20% delay-tolerant (labelled)
te['t_exec']=te.t_s; te['interval']=(te.t_exec//DT).astype(int)
# --- cluster sizing: always-cloud-L at mean load uses 60% of cloud GPU-time (design choice, labelled)
_,G,_=per_option(te.n_in.values.astype(float),te.n_out.values.astype(float)); g=G[:,default_option()].sum()/(86400)
Nc=int(4*np.ceil(g/0.6/4));                                         # whole 4-GPU cloud instances
clu=Cluster({'edge':2*Nc,'fog':Nc,'cloud':Nc}); print('devices',clu.N,flush=True)
out=[]; res_all={}
for name,f in [('B0_always_cloud_L',P.b0_cloud_L),('B0_always_edge_S',P.b0_edge_S),('B0_round_robin',P.b0_round_robin),
               ('B0_latency_greedy',P.b0_latency_greedy),('B1_prompt_threshold',P.b1_len_threshold),('B1_energy_greedy',P.b1_energy_greedy),
               ('B1_carbon_greedy',P.b1_carbon_greedy)]:
    t=time.process_time(); ch=f(te,I_fc=I_fc); r=evaluate(te,ch,clu,I_true); s=summary(r,name); s['decide_cpu_us_per_req']=1e6*(time.process_time()-t)/len(te); out.append(s); res_all[name]=r; print(name,'done',flush=True)
# --- proposed (sequential over intervals), with and without deferral
for defer in (False,True):
    pol=P.Proposed(clu); tt=te.copy()
    if defer: tt['t_exec']=pol.defer(tt,I_fc); tt['interval']=(tt.t_exec//DT).astype(int); tt=tt.sort_values('t_exec')
    ch=np.empty(len(tt),int); nfb=0; idx=0
    for iv,g_ in tt.groupby('interval',sort=True):
        c,n=pol.decide_interval(g_,I_fc); ch[idx:idx+len(g_)]=c; idx+=len(g_); nfb+=n
    r=evaluate(tt,ch,clu,I_true); name='P_proposed'+('_deferral' if defer else '')
    s=summary(r,name); s['decide_cpu_us_per_req']=1e6*float(np.mean(pol.overhead)); s['fallback_rate']=nfb/len(tt); out.append(s); res_all[name]=r
# --- B2 LinUCB: warm-started online on the last tune day, then evaluated on the test day
arms=[P.pick(t,m,q,b) for t,m,q,b in [('edge','M','int8',4),('edge','L','int4',4),('fog','M','int8',8),('fog','L','int4',8),
      ('cloud','M','int8',16),('cloud','M','fp16',8),('cloud','L','int8',16),('cloud','L','fp16',8)]]
ub=P.LinUCB(arms); warm=D[D.day==3].copy(); warm['q50']=np.maximum(1,mods[0.5].predict(warm[X]))
for iv,g_ in warm.groupby('interval'): ub.decide_interval(g_)
ub.overhead=[]; ch=np.empty(len(te),int); idx=0
for iv,g_ in te.groupby('interval',sort=True): c,_=ub.decide_interval(g_); ch[idx:idx+len(g_)]=c; idx+=len(g_)
r=evaluate(te.sort_values('interval',kind='stable'),ch,clu,I_true); s_=summary(r,'B2_LinUCB'); s_['decide_cpu_us_per_req']=1e6*float(np.mean(ub.overhead)); out.append(s_)
# --- MILP oracle on a small instance (first 150 requests of the busiest test hour), compared with proposed on the same requests
hh=te.groupby('hour').size().idxmax(); small=te[te.hour==hh].head(150).copy()
t=time.time(); ch,st=P.milp_oracle(small,clu,I_true); t_milp=time.time()-t
ro=evaluate(small,ch,clu,I_true); pol=P.Proposed(clu); cp,_=pol.decide_interval(small,I_fc); rp=evaluate(small,cp,clu,I_true)
orc={'status':st,'n':len(small),'solve_s':t_milp,'oracle_obj_E_J':ro.E_J.sum(),'proposed_E_J':rp.E_J.sum(),'ratio_E':rp.E_J.sum()/ro.E_J.sum(),
     'oracle_C_g':ro.C_g.sum(),'proposed_C_g':rp.C_g.sum(),'ratio_C':rp.C_g.sum()/ro.C_g.sum(),'oracle_slo':ro.slo_ok.mean(),'proposed_slo':rp.slo_ok.mean()}
S=pd.DataFrame(out); pd.set_option('display.width',250); print(S.round(4).to_string()); print('oracle',orc)
S.to_csv('results/s4_dryrun_summary.csv',index=False)
json.dump({'predictor':pred_rep,'oracle_small':orc,'thinning':THIN,'test_day':TEST_DAY,'devices':clu.N.tolist(),'n_test':len(te),
           'peak_RSS_MB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
           'labels':{'energy/carbon':'modelled','latency':'simulated','decision time':'measured CPU time'}},open('results/s4_dryrun_meta.json','w'),indent=1,default=float)
