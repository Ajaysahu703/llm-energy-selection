"""Phase-aware energy / latency estimator for every option o=(tier, model, precision, batch).
Decode: ITL(b) = t_w + k*b*(W/16e9)^g*cf   (calibrated on D3 H100, eqs. (2)-(3) of S3)
        e_d    = P(b)*ITL(b)/b,  P(b) = n*(P0 + P1*b/(b+b50)) scaled by tier TDP
Prefill: compute-bound, t_p per token = 2*N_active/(F_dense*MFU); e_p = P_peak*t_p   (modelled, MFU range 0.3-0.7)
All outputs are MODELLED; parameters and sources in results/power_model_params.json."""
import json, numpy as np, itertools
CAL=json.load(open('results/s4_d3_calibration.json'))['params_H100']
V={k:v['value'] for k,v in CAL.items()}
H100_TDP=700.0
TIERS={ # bandwidth B/s, dense FP16 FLOP/s, TDP W, memory B, max GPUs, PUE, eta scale (bandwidth efficiency rel. H100)
 'edge':dict(hw='Jetson AGX Orin 64GB (60 W mode)',BW=204.8e9,F=42.5e12,TDP=60.0,MEM=64e9,NMAX=1,PUE=1.0,M_kg=150.0,NET=0.0),
 'fog': dict(hw='NVIDIA L4 24GB',BW=300e9,F=121e12,TDP=72.0,MEM=24e9,NMAX=2,PUE=1.5,M_kg=1400.0,NET=1.0),
 'cloud':dict(hw='NVIDIA H100 SXM 80GB',BW=3.35e12,F=989e12,TDP=700.0,MEM=80e9,NMAX=8,PUE=1.2,M_kg=462.5,NET=1.0)}
LIFE_S=6*365.25*86400*0.85                              # 6-year life at 85% use (Luccioni et al. 2023)
BETA_J_PER_B=2.65e-3*3.6e6/1e9; S_TOK=4.0               # 2.65 Wh/GB (Aslan et al. 2018, extrapolated to 2024); 4 B/token
MODELS={'S':8e9,'M':32e9,'L':70e9}                        # dense, active = total params
PREC={'fp16':2.0,'int8':1.0,'int4':0.5}
DEQ={'fp16':1.0,'int8':1.0,'int4':1.10}                  # int4 de-quantisation overhead on weight-read time (assumption)
BATCH=[1,4,8,16]
QUAL={'S':0.80,'M':0.92,'L':1.00}; DQ={'fp16':0.0,'int8':0.01,'int4':0.03}   # provisional normalised quality proxy (to be sourced)
def n_gpus(t,m,q):
    need=1.2*MODELS[m]*PREC[q]                               # weights + 20% KV/activation headroom
    n=1
    while n*TIERS[t]['MEM']<need: n*=2
    return n if n<=TIERS[t]['NMAX'] else None
def option_table(p=V, mfu=0.5, scale=None):
    sc=dict(eta=1,P=1,k=1,mfu=1,pue=1,emb=1,beta=1); sc.update(scale or {})
    p=dict(p); p['eta']*=sc['eta']; p['P0_W']*=sc['P']; p['P1_W']*=sc['P']; p['k_s_per_seq']*=sc['k']; mfu=mfu*sc['mfu']
    rows=[]
    for t,m,q,b in itertools.product(TIERS,MODELS,PREC,BATCH):
        T=TIERS[t]; n=n_gpus(t,m,q)
        if n is None: continue                               # does not fit in memory -> infeasible option
        W=MODELS[m]*PREC[q]; s=T['TDP']/H100_TDP; cf=989e12/T['F']   # compute-time scaling vs H100
        tw=W/(n*T['BW']*p['eta'])*DEQ[q]
        itl=tw+p['k_s_per_seq']*cf*b/n*(W/16e9)**p['k_size_exp']
        P=n*s*(p['P0_W']+p['P1_W']*(b/n)/(b/n+p['b50']))
        e_d=P*itl/b
        tp=2*MODELS[m]/(n*T['F']*mfu)                         # s per prompt token
        e_p=n*T['TDP']*tp                                     # J per prompt token at peak power
        rows.append(dict(tier=t,model=m,prec=q,batch=b,n_gpu=n,itl_s=itl,tp_s=tp,e_d_J=e_d,e_p_J=e_p,P_W=P,
                         tw=tw,kc=p['k_s_per_seq']*cf*(W/16e9)**p['k_size_exp'],P0s=s*p['P0_W'],P1s=s*p['P1_W'],b50=p['b50'],
                         Q=QUAL[m]-DQ[q],PUE=1+(T['PUE']-1)*sc['pue'],
                         emb_g_per_gpu_s=sc['emb']*T['M_kg']*1e3/LIFE_S, net_J_per_tok=sc['beta']*T['NET']*BETA_J_PER_B*S_TOK))
    return rows
if __name__=='__main__':
    import pandas as pd; df=pd.DataFrame(option_table()); pd.set_option('display.width',200)
    print(len(df),'feasible options'); print(df[df.batch.isin([1,16])].round(5).to_string())

def decode_at(opt,beff):
    """itl and e_d at an achieved batch beff (<= nominal b); vectorised over option rows (DataFrame or dict of arrays)."""
    n=opt['n_gpu']; itl=opt['tw']+opt['kc']*beff/n
    P=n*(opt['P0s']+opt['P1s']*(beff/n)/(beff/n+opt['b50'])); return itl, P*itl/beff
