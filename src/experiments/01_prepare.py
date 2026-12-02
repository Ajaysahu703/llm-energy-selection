# S5 step 1: seeded nested samples (load x0.5..x4 via thinning u < 0.02*L), cluster sizing on TUNE days only.
import sys; sys.path.insert(0,'code')
import numpy as np, pandas as pd, json
from harness import per_option, default_option
P='data/proc/'
D=pd.concat([pd.read_parquet(P+'d1_2024_conv.parquet').assign(kind='conv'),pd.read_parquet(P+'d1_2024_code.parquet').assign(kind='code')])
D=D.sort_values('t_s',kind='stable').reset_index(drop=True)
for c in ('n_in','n_out'): D[c]=D[c].astype('int32')
for s in range(5):
    u=np.random.default_rng(1000+s).random(len(D),dtype=np.float32)
    m=u<0.08; out=D[m].copy(); out['u']=u[m]; out.to_parquet(f'data/sample_seed{s}.parquet',index=False); print('seed',s,len(out),flush=True)
# cluster sizing: always-cloud-largest at mean x1 load uses 60% of cloud GPU time, measured on tune days 0-3 (seed 0)
x=pd.read_parquet('data/sample_seed0.parquet'); x=x[(x.u<0.02)&x.day.isin([0,1,2,3])]
_,G,_=per_option(x.n_in.values.astype(float),x.n_out.values.astype(float)); g=G[:,default_option()].sum()/(4*86400)
Nc=int(4*np.ceil(g/0.6/4)); N={'edge':2*Nc,'fog':Nc,'cloud':Nc}
json.dump({'devices':N,'rule':'always-cloud-L uses 60% of cloud GPU-time at mean x1 load on tune days; edge = 2x, fog = 1x cloud GPU count',
           'x1_thinning':0.02,'mean_gpu_demand_cloudL':g},open('results/cluster_sizing.json','w'),indent=1); print(N)
