# S6 runner: reproduced methods (R1 DynamoLLM-adapted, R2 A3C-R2N2-adapted, R3 CICS-adapted deferral) + proposed, same harness.
import sys, os, json, time; sys.path.insert(0,'code'); sys.path.insert(0,'code')
import numpy as np, pandas as pd, torch
import harness as H, policies as P, exp as X, reproduced as RP
import s5_02_run as R5
torch.set_num_threads(1)
SC={'main':dict(base='main',seeds=[0,1,2,3,4],pol=['P_proposed','R1_DynamoLLM','R2_A3C_R2N2']),
    'load2':dict(base='load2',seeds=[0,1,2],pol=['P_proposed','R1_DynamoLLM','R2_A3C_R2N2']),
    'load4':dict(base='load4',seeds=[0,1,2],pol=['P_proposed','R1_DynamoLLM','R2_A3C_R2N2']),
    'def25':dict(base='main',seeds=[0,1,2],pol=['P_proposed','P_proposed_deferral','R3_CICS']),
    'def40':dict(base='amp0.40',seeds=[0,1,2],pol=['P_proposed','P_proposed_deferral','R3_CICS'])}
def a3c(seed,qmin,place,a):
    f=f'results/a3c_s{seed}.pt'; m=RP.A3CAdapted(X.CLU,qmin,seed)
    mods=[m.gru,m.body,m.pi,m.v]
    if os.path.exists(f):
        ck=torch.load(f)
        for mm,sd in zip(mods,ck['sd']): mm.load_state_dict(sd)
        m.Eref=ck['Eref']; return m
    d=X.predict(X.stream(seed,[2,3]),X.predictor(seed)); d['t_exec']=d.t_s; I,If=X.carbon(place,a,seed)
    t=time.time(); m.train(d,I,If,passes=3); torch.save({'sd':[mm.state_dict() for mm in mods],'Eref':m.Eref},f); print('a3c trained',seed,round(time.time()-t),'s',flush=True); return m
def flex_profile(seed):
    tr=X.stream(seed,[0,1,2,3]); return np.bincount(tr.hour.values,minlength=24)/4*0.20     # expected flexible requests per hour (20% share)
def run(name):
    c=SC[name]; b=R5.SCEN[c['base']]; P.set_qmin(b['qmin']); os.makedirs(f'results/runs/{name}',exist_ok=True)
    rev=bool(os.environ.get('REV'))
    for seed in (c['seeds'][::-1] if rev else c['seeds']):
        mods=X.predictor(seed)
        for day in (R5.DAYS[::-1] if rev else R5.DAYS):
            out=f'results/runs/{name}/s{seed}_d{day}.parquet'
            if os.path.exists(out): continue
            t0=time.time(); d=X.predict(X.stream(seed,[day],b['L']),mods)
            rng=np.random.default_rng(7000+seed*10+day); d['delay_tol']=rng.random(len(d))<0.20; d['t_exec']=d.t_s
            I,If=X.carbon(b['place'],b['a'],seed); meta=dict(scen=name,seed=seed,day=day); rows=[]; ovh={}
            for pol in c['pol']:
                if pol in ('P_proposed','P_proposed_deferral'):
                    p=P.Proposed(X.CLU); dd=d
                    if pol.endswith('deferral'):
                        dd=d.copy(); dd['t_exec']=p.defer(dd,If); dd['interval']=(dd.t_exec//H.DT).astype(int); dd=dd.sort_values('t_exec',kind='stable').reset_index(drop=True)
                    ch,_=X.run_seq(p,dd,If); ovh[pol]=float(np.mean(p.overhead))
                elif pol=='R1_DynamoLLM':
                    p=RP.DynamoAdapted(X.CLU); dd=d; ch=p.run(dd); ovh[pol]=float(np.mean(p.overhead))
                elif pol=='R2_A3C_R2N2':
                    p=a3c(seed,b['qmin'],b['place'],b['a']); dd=d; ch,_=X.run_seq(p,dd,If); ovh[pol]=float(np.mean(p.overhead))
                elif pol=='R3_CICS':
                    dd=d.copy(); te,F=RP.cics_release(dd,If,flex_profile(seed)); dd['t_exec']=te; dd['interval']=(dd.t_exec//H.DT).astype(int)
                    dd=dd.sort_values('t_exec',kind='stable').reset_index(drop=True); p=P.Proposed(X.CLU); ch,_=X.run_seq(p,dd,If); ovh[pol]=float(np.mean(p.overhead))
                r=H.evaluate(dd,ch,X.CLU,I); rows.append(X.hourly(r,pol,meta))
            pd.concat(rows).to_parquet(out,index=False); json.dump(ovh,open(out.replace('.parquet','_overhead.json'),'w'))
            print(name,seed,day,len(d),f'{time.time()-t0:.0f}s',flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]: run(s)
