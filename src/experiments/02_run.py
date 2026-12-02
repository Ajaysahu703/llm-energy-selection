# S5 runner: python3 code/s5_02_run.py <scenario> ; checkpoints results/runs/<scen>/s{seed}_d{day}.parquet (hourly, per policy)
import sys, os, json, time; sys.path.insert(0,'code')
import numpy as np, pandas as pd, torch
import harness as H, policies as P, exp as X, baselines2 as B2
from harness import OPT, evaluate, default_option
torch.set_num_threads(1)
MAINPOL=['B0_always_cloud_L','B0_always_edge_S','B0_round_robin','B0_latency_greedy','B1_prompt_threshold','B1_energy_greedy','B1_carbon_greedy',
         'B1_greedy_fixed_deferral','B2_NSGA2_table','B2_LinUCB','B2_DQN','P_proposed','P_proposed_deferral']
SWEEPPOL=['B0_always_cloud_L','B0_latency_greedy','B1_energy_greedy','B1_carbon_greedy','B1_greedy_fixed_deferral','B2_NSGA2_table','B2_LinUCB','B2_DQN','P_proposed','P_proposed_deferral']
ABL={'P_abl_no_load':dict(use_load=False),'P_abl_no_carbon':dict(use_carbon=False),'P_abl_no_prompt_len':'nin','P_abl_no_predictor':'pred',
     'P_abl_fp16_only':dict(allow=(OPT.prec=='fp16').values),'P_abl_batch8_only':dict(allow=(OPT.batch==8).values),
     'P_abl_cloud_only':dict(allow=(OPT.tier=='cloud').values),'P_abl_largest_model_only':dict(allow=(OPT.model=='L').values),'P_token_cap':'cap'}
SCEN={'main':dict(place='same',a=0.25,qmin=0.85,L=1.0,seeds=[0,1,2,3,4],pol=MAINPOL),
      'shift':dict(place='shift',a=0.25,qmin=0.85,L=1.0,seeds=[0,1,2],pol=SWEEPPOL),
      'load0.5':dict(place='same',a=0.25,qmin=0.85,L=0.5,seeds=[0,1,2],pol=SWEEPPOL),
      'load2':dict(place='same',a=0.25,qmin=0.85,L=2.0,seeds=[0,1,2],pol=SWEEPPOL),
      'load4':dict(place='same',a=0.25,qmin=0.85,L=4.0,seeds=[0,1,2],pol=SWEEPPOL),
      'shift_load4':dict(place='shift',a=0.25,qmin=0.85,L=4.0,seeds=[0,1,2],pol=SWEEPPOL),
      'amp0':dict(place='same',a=0.0,qmin=0.85,L=1.0,seeds=[0,1,2],pol=['B1_energy_greedy','B1_greedy_fixed_deferral','P_proposed','P_proposed_deferral']),
      'amp0.10':dict(place='same',a=0.10,qmin=0.85,L=1.0,seeds=[0,1,2],pol=['B1_energy_greedy','B1_greedy_fixed_deferral','P_proposed','P_proposed_deferral']),
      'amp0.40':dict(place='same',a=0.40,qmin=0.85,L=1.0,seeds=[0,1,2],pol=['B1_energy_greedy','B1_greedy_fixed_deferral','P_proposed','P_proposed_deferral']),
      'qmin0.75':dict(place='same',a=0.25,qmin=0.75,L=1.0,seeds=[0,1,2],pol=SWEEPPOL),
      'qmin0.95':dict(place='same',a=0.25,qmin=0.95,L=1.0,seeds=[0,1,2],pol=SWEEPPOL),
      'pareto':dict(place='same',a=0.25,qmin=0.85,L=1.0,seeds=[0,1,2],pol=['P_slack0.8','P_slack1.5','P_slack2.5','P_slack5']),
      'ablation':dict(place='same',a=0.25,qmin=0.85,L=1.0,seeds=[0,1,2],pol=['P_proposed']+list(ABL))}
DAYS=[4,5,6]
def nsga_table(qmin,place,a):
    f=f'results/nsga_table_q{qmin}_{place}.json'
    if os.path.exists(f): return np.array(json.load(open(f))['table'])
    d=X.stream(0,[3]); d=d[(d.hour>=8)&(d.hour<20)].copy(); d['t_exec']=d.t_s; I,_=X.carbon(place,a,0)
    t=time.time(); tab,F,j=B2.tune_nsga(d,X.CLU,I,qmin)
    json.dump({'table':tab.tolist(),'front':F.tolist(),'chosen':int(j),'tune':'seed0 day3 08-20h','cpu_s':time.time()-t},open(f,'w')); return tab
def dqn(seed,qmin,place,a):
    f=f'results/dqn_s{seed}_q{qmin}_{place}.pt'; m=B2.DQN(X.CLU,qmin,seed)
    if os.path.exists(f): m.net.load_state_dict(torch.load(f)); return m
    d=X.predict(X.stream(seed,[2,3]),X.predictor(seed)); d['t_exec']=d.t_s; I,If=X.carbon(place,a,seed)
    m.train(d,I,If,passes=3); torch.save(m.net.state_dict(),f); return m
def run_one(d,c,scen,seed,day,mods,out):
    t0=time.time()
    rng=np.random.default_rng(7000+seed*10+day); d['delay_tol']=rng.random(len(d))<0.20; d['t_exec']=d.t_s
    I,If=X.carbon(c['place'],c['a'],seed); meta=dict(scen=scen,seed=seed,day=day); rows=[]; ovh={}
    def add(name,ch,dd=d,extra=None,cap=None):
        r=evaluate(dd,ch,X.CLU,I,cap=cap); rows.append(X.hourly(r,name,meta))
        if scen=='main' and seed==0 and day==4: r.assign(policy=name)[['policy','tier','model','prec','batch','n_in','ttft','tpot','slo_ok','hour_abs','rho']].to_parquet(f'results/requests_main_s0_d4_{name}.parquet',index=False)
    def deferred(pol):
        dd=d.copy(); dd['t_exec']=pol.defer(dd,If); dd['interval']=(dd.t_exec//H.DT).astype(int); return dd.sort_values('t_exec',kind='stable').reset_index(drop=True)
    for name in c['pol']:
        t=time.process_time()
        SIMPLE={'B0_always_cloud_L':P.b0_cloud_L,'B0_always_edge_S':P.b0_edge_S,'B0_round_robin':P.b0_round_robin,'B0_latency_greedy':P.b0_latency_greedy,
                'B1_prompt_threshold':P.b1_len_threshold,'B1_energy_greedy':P.b1_energy_greedy,'B1_carbon_greedy':P.b1_carbon_greedy}
        if name in SIMPLE:
            t=time.process_time(); ch=SIMPLE[name](d,I_fc=If); ovh[name]=(time.process_time()-t)/len(d); add(name,ch); continue
        if name=='B1_greedy_fixed_deferral':
            dd=deferred(P.Proposed(X.CLU)); t=time.process_time(); ch=P.b1_energy_greedy(dd); ovh[name]=(time.process_time()-t)/len(dd); add(name,ch,dd); continue
        elif name=='B2_NSGA2_table':
            tab=B2.NSGATable(nsga_table(c['qmin'],c['place'],c['a'])); add(name,tab(d)); ovh[name]=float(np.mean(tab.overhead)); continue
        elif name=='B2_LinUCB':
            ub=P.LinUCB([P.pick(*a) for a in B2.ARMS if OPT.Q.values[P.pick(*a)]>=c['qmin']] or [default_option()])
            w=X.predict(X.stream(seed,[3],c['L']),mods)
            for iv,g in w.groupby('interval'): ub.decide_interval(g)
            ub.overhead=[]; ch,_=X.run_seq(ub,d,If); add(name,ch); ovh[name]=float(np.mean(ub.overhead)); continue
        elif name=='B2_DQN':
            m=dqn(seed,c['qmin'],c['place'],c['a']); ch,_=X.run_seq(m,d,If); add(name,ch); ovh[name]=float(np.mean(m.overhead)); continue
        elif name in ('P_proposed','P_proposed_deferral'):
            pol=P.Proposed(X.CLU); dd=deferred(pol) if name.endswith('deferral') else d
            ch,nfb=X.run_seq(pol,dd,If); add(name,ch,dd); ovh[name]=float(np.mean(pol.overhead)); ovh[name+'_fallback']=nfb/len(dd); continue
        elif name.startswith('P_slack'):
            pol=P.Proposed(X.CLU,slo_scale=float(name[7:])); ch,_=X.run_seq(pol,d,If); add(name,ch); ovh[name]=float(np.mean(pol.overhead)); continue
        elif name.startswith('P_rho'):
            pol=P.Proposed(X.CLU,rho_tgt=float(name[5:])); ch,_=X.run_seq(pol,d,If); add(name,ch); ovh[name]=float(np.mean(pol.overhead)); continue
        elif name in ABL:
            a_=ABL[name]; dd=d
            if a_=='nin': pol=P.Proposed(X.CLU,nin_const=mods['const']['n_in'])
            elif a_=='pred': pol=P.Proposed(X.CLU); dd=d.copy(); dd['q50']=mods['const']['q50']; dd['q90']=mods['const']['q90']
            elif a_=='cap': pol=P.Proposed(X.CLU)
            else: pol=P.Proposed(X.CLU,**a_)
            ch,_=X.run_seq(pol,dd,If); add(name,ch,dd,cap=(np.maximum(2*dd.q90.values,64) if a_=='cap' else None)); ovh[name]=float(np.mean(pol.overhead)); continue

    df=pd.concat(rows); df.to_parquet(out,index=False)
    json.dump({k:v for k,v in ovh.items()},open(out.replace('.parquet','_overhead.json'),'w'))
    print(scen,seed,day,len(d),f'{time.time()-t0:.0f}s',flush=True)
def run(scen):
    c=SCEN[scen]; P.set_qmin(c['qmin']); os.makedirs(f'results/runs/{scen}',exist_ok=True)
    for seed in c['seeds']:
        mods=X.predictor(seed)
        for day in DAYS:
            out=f'results/runs/{scen}/s{seed}_d{day}.parquet'
            if os.path.exists(out): continue
            d=X.predict(X.stream(seed,[day],c['L']),mods); run_one(d,c,scen,seed,day,mods,out)
if __name__=='__main__':
    for s in sys.argv[1:]: run(s)
