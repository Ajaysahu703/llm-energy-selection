# S5 cross-year (Azure 2023 hour) and cross-trace (BurstGPT test days 47-60) transfer; predictor and learned baselines trained on D1-2024 tune days.
import sys, os, json; sys.path.insert(0,'code')
import numpy as np, pandas as pd
import s5_02_run as R, exp as X, policies as P
from harness import Cluster, per_option, default_option
P.set_qmin(0.85); C=dict(R.SCEN['main']); C['pol']=R.SWEEPPOL
os.makedirs('results/runs/cross_year',exist_ok=True); os.makedirs('results/runs/cross_trace',exist_ok=True)
pp='data/proc/'
y=pd.concat([pd.read_parquet(pp+'d1_2023_conv.parquet').assign(kind='conv'),pd.read_parquet(pp+'d1_2023_code.parquet').assign(kind='code')])
y['t_s']=y.t_s+18.25*3600                                     # trace starts 2023-11-16 18:15 UTC: align hour of day
rate24=json.load(open('results/cluster_sizing.json')); r24=np.mean([len(pd.read_parquet(f'data/sample_seed0.parquet',columns=['u','day']).query('u<0.02 and day in [4,5,6]'))])/(3*86400)
thin=r24/(len(y)/(y.t_s.max()-y.t_s.min())); print('2023 thinning to match x1 rate',round(thin,3),flush=True)
b=pd.read_parquet(pp+'d2_burstgpt.parquet'); b['kind']='conv'
tune=b[b.day<=46]; _,G,_=per_option(tune.n_in.values.astype(float),tune.n_out.values.astype(float))
g=G[:,default_option()].sum()/(47*86400); Nc=int(4*np.ceil(g/0.6/4)); clu2={'edge':2*Nc,'fog':Nc,'cloud':Nc}
json.dump({'thin_2023':thin,'d2_devices':clu2,'d2_gpu_demand':g},open('results/cross_setup.json','w'),indent=1); print('D2 devices',clu2,flush=True)
CLU1=X.CLU
for seed in range(5):
    mods=X.predictor(seed); out=f'results/runs/cross_year/s{seed}_d2023.parquet'
    if not os.path.exists(out):
        X.CLU=CLU1; u=np.random.default_rng(3000+seed).random(len(y)); d=X.predict(X.add_features(y[u<thin].copy()),mods); R.run_one(d,C,'cross_year',seed,2023,mods,out)
    out=f'results/runs/cross_trace/s{seed}_d47.parquet'
    if seed<3 and not os.path.exists(out):
        X.CLU=Cluster(clu2); d=X.predict(X.add_features(b[b.day>=47].copy()),mods); R.run_one(d,C,'cross_trace',seed,47,mods,out); X.CLU=CLU1
