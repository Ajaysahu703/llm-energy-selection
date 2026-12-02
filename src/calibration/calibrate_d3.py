# S4 step 4: calibrate the phase-aware LLM energy model on D3 (reported), validate on held-out models.
# Physics form (S3 eqs.): ITL(b) = t_w + k*b  [s/step]; P(b) = n*(P0 + P1*b/(b+b50)) [W]; e_tok = P*ITL/b [J/token]
# t_w = W/(n*BW*eta)  with W = active params x bytes/param.   Fitted on H100 text tasks; leave-one-model-out CV.
import pandas as pd, numpy as np, json
from scipy.optimize import least_squares
d=pd.read_csv('data/proc/d3_llm_configs.csv')
d=d[(d.gpu=='H100')&d.task.isin(['lm-arena-chat','gpqa'])&(d.precision!='mxfp4')&(d.arch=='Dense Transformer')].dropna(subset=['e_tok_j','itl_med_ms','avg_batch','power_w']).copy()
BW=3.35e12                                     # H100 SXM HBM3 bandwidth, B/s (reported, NVIDIA datasheet; verified S2)
d['bpp']=np.where(d.precision=='fp8',1.0,2.0); d['W']=d.active_b*1e9*d.bpp
d['moe']=(d.arch=='MoE').astype(float); d['itl']=d.itl_med_ms/1e3; d['b']=d.avg_batch; d['n']=d.num_gpus
def pred(th,x):
    eta,k,P0,P1,b50,km=th
    tw=x.W/(x.n*BW*eta)
    itl=tw+k*x.b/x.n*(x.W/16e9)**km             # per-sequence (KV/attention+compute) cost grows with model size
    P=x.n*(P0+P1*x.b/x.n/(x.b/x.n+b50))
    return itl,P,P*itl/x.b
def res(th,x):
    itl,P,e=pred(th,x)
    return np.r_[np.log(itl/x.itl),np.log(P/x.power_w),np.log(e/x.e_tok_j)]
th0=[0.6,2e-4,150,500,20,0.5]; lb=[0.05,0,50,0,1,0]; ub=[1,1e-2,700,700,500,2]
fit=lambda x: least_squares(res,th0,args=(x,),bounds=(lb,ub)).x
th=fit(d)
# leave-one-model-out
out=[]
for m in d.model_id.unique():
    tr,te=d[d.model_id!=m],d[d.model_id==m]; t=fit(tr); _,_,e=pred(t,te)
    out.append(pd.DataFrame({'model':m,'b':te.b,'rep':te.e_tok_j,'mod':e}))
cv=pd.concat(out)
ape=np.abs(cv['mod']-cv.rep)/cv.rep
r2=lambda a,b: 1-np.sum((a-b)**2)/np.sum((a-a.mean())**2)
la,lm=np.log(cv.rep),np.log(cv['mod']); diff=lm-la                 # Bland-Altman on log scale (ratio)
met={'n_configs':len(cv),'n_models':int(cv.model.nunique()),'MAPE_%':100*ape.mean(),'MdAPE_%':100*ape.median(),
     'R2_log':r2(la,lm),'R2_lin':r2(cv.rep,cv['mod']),
     'BA_bias_ratio':float(np.exp(diff.mean())),'BA_LoA_ratio':[float(np.exp(diff.mean()-1.96*diff.std())),float(np.exp(diff.mean()+1.96*diff.std()))]}
# low-batch subset (closest to our knobs b<=16)
lo=cv[cv.b<=40]; met['MAPE_%_b<=40']=100*float((np.abs(lo['mod']-lo.rep)/lo.rep).mean()); met['n_b<=40']=len(lo)
# bootstrap parameter uncertainty (resample models)
rng=np.random.default_rng(1); ms=d.model_id.unique(); B=[]
for i in range(200):
    s=rng.choice(ms,len(ms)); B.append(fit(pd.concat([d[d.model_id==m] for m in s])))
B=np.array(B); names=['eta','k_s_per_seq','P0_W','P1_W','b50','k_size_exp']
par={n:{'value':float(v),'ci95':[float(np.percentile(B[:,i],2.5)),float(np.percentile(B[:,i],97.5))]} for i,(n,v) in enumerate(zip(names,th))}
json.dump({'params_H100':par,'validation_LOMO':met,'label':'modelled (calibrated on reported D3)'},open('results/s4_d3_calibration.json','w'),indent=1)
cv.to_csv('results/s4_d3_lomo_predictions.csv',index=False)
print(json.dumps(met,indent=1)); print({k:round(v['value'],5) for k,v in par.items()})
