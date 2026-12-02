# S4 step 5: validate the CPU-time-to-energy model on D4 (reported RAPL energy of 27+ languages x 10 benchmarks).
# Model (S3 eq. (1) with u=1 on a busy core): E_pkg+dram = P_cpu * t, P_cpu fitted on training languages only (leave-one-language-out).
import pandas as pd, numpy as np, glob, os, json
rows=[]
for f in glob.glob('data/raw/D4_energylang/*/*.csv'):
    if os.path.basename(f).startswith('x'): continue          # alternative-implementation files excluded
    d=pd.read_csv(f,sep=';',header=None,skipinitialspace=True,on_bad_lines='skip')
    if d.shape[1]<6: print('skipped (format):',f); continue      # malformed file
    d=d.iloc[:,:6]
    d.columns=['bench','pkg_J','core_J','gpu_J','dram_J','time_ms']; d['lang']=os.path.basename(os.path.dirname(f))
    rows.append(d)
d=pd.concat(rows); d['bench']=d.bench.str.strip()
for c in ['pkg_J','core_J','gpu_J','dram_J','time_ms']: d[c]=pd.to_numeric(d[c],errors='coerce')
d=d.dropna(subset=['pkg_J','time_ms']); d=d[(d.time_ms>0)&(d.pkg_J>0)]
g=d.groupby(['lang','bench']).agg(E=('pkg_J','mean'),Ed=('dram_J','mean'),t=('time_ms','mean'),n=('pkg_J','size')).reset_index()
g['E_tot']=g.E+g.Ed.fillna(0); g['t_s']=g.t/1e3; nneg=int((g.E_tot<=0).sum()); g=g[g.E_tot>0]   # drop RAPL counter-wrap artefacts
pred=[]
for L in g.lang.unique():
    tr,te=g[g.lang!=L],g[g.lang==L]
    P=np.median(tr.E_tot/tr.t_s)                               # robust average power (W) on training languages
    pred.append(te.assign(E_hat=P*te.t_s,P_train=P))
cv=pd.concat(pred)
ape=(cv.E_hat-cv.E_tot).abs()/cv.E_tot; la,lm=np.log(cv.E_tot),np.log(cv.E_hat); df=lm-la
r2=lambda a,b:1-((a-b)**2).sum()/((a-a.mean())**2).sum()
met={'n_lang':int(g.lang.nunique()),'n_lang_bench':len(g),'n_runs':len(d),'P_cpu_W_median':float(cv.P_train.median()),
     'MAPE_%':100*ape.mean(),'MdAPE_%':100*ape.median(),'R2_log':r2(la,lm),'R2_lin':r2(cv.E_tot,cv.E_hat),
     'BA_bias_ratio':float(np.exp(df.mean())),'BA_LoA_ratio':[float(np.exp(df.mean()-1.96*df.std())),float(np.exp(df.mean()+1.96*df.std()))],
     'label':'modelled vs reported (D4)','dropped_nonpositive':nneg}
json.dump(met,open('results/s4_d4_validation.json','w'),indent=1); cv.to_csv('results/s4_d4_lolo_predictions.csv',index=False)
print(json.dumps(met,indent=1))
