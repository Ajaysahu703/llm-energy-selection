# S5 statistics: unit = test hour (72 h, days 4-6), seed-averaged; paired two-sided Wilcoxon signed-rank, Holm correction,
# matched-pairs rank-biserial effect size, moving-block bootstrap (6-h blocks, 2,000 resamples) 95% CIs; Friedman across policies.
import sys, json; sys.path.insert(0,'code')
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
from statsmodels.stats.multitest import multipletests
import agg
B=2000; RNG=np.random.default_rng(2026)
def hourly_metrics(df,unit='hour_abs'):
    g=df.groupby(['policy',unit]).agg(n=('n','sum'),E=('E','sum'),C=('C','sum'),Cemb=('Cemb','sum'),tok=('tok','sum'),slo=('slo','sum'),Q=('Q','sum')).reset_index()
    g['E_req']=g.E/g.n; g['C_req']=1e3*(g.C+g.Cemb)/g.n; g['Cop_req']=1e3*g.C/g.n; g['slo_r']=g.slo/g.n; return g
def block_idx(n,bl=6):
    bl=min(bl,max(1,n//6))
    starts=RNG.integers(0,n-bl+1,int(np.ceil(n/bl))); return np.concatenate([np.arange(s,s+bl) for s in starts])[:n]
def ci_ratio(num,den):
    """bootstrap CI of sum(num)/sum(den) over hours"""
    v=[num[i].sum()/den[i].sum() for i in (block_idx(len(num)) for _ in range(B))]; return np.percentile(v,[2.5,97.5])
def policy_table(df,ref='P_proposed'):
    unit='hour_abs' if df.hour_abs.nunique()>=24 else 'seed'          # cross-year trace spans ~1 h: seeds become the unit
    h=hourly_metrics(df,unit); hrs=np.sort(h[unit].unique()); pols=h.policy.unique()
    W={m:h.pivot(index=unit,columns='policy',values=m).loc[hrs] for m in ['E','C','Cemb','n','tok','slo','Q']}
    rows=[]
    for p in pols:
        n=W['n'][p].values; E=W['E'][p].values; Ct=(W['C'][p]+W['Cemb'][p]).values
        r=dict(policy=p,n_req=int(n.sum()),E_req_J=E.sum()/n.sum(),E_req_CI=ci_ratio(E,n).tolist(),
               C_req_mg=1e3*Ct.sum()/n.sum(),C_req_CI=(1e3*ci_ratio(Ct,n)).tolist(),Cop_req_mg=1e3*W['C'][p].sum()/n.sum(),
               SCI_mg_per_1k_tok=1e6*Ct.sum()/W['tok'][p].sum(),SLO_att=W['slo'][p].sum()/n.sum(),SLO_CI=ci_ratio(W['slo'][p].values,n).tolist(),Q_mean=W['Q'][p].sum()/n.sum())
        if p!=ref and ref in pols:
            for m,num in (('E',W['E']),('C',None)):
                a=(W['E'][ref]/W['n'][ref]).values if m=='E' else ((W['C'][ref]+W['Cemb'][ref])/W['n'][ref]).values
                b=(W['E'][p]/W['n'][p]).values if m=='E' else ((W['C'][p]+W['Cemb'][p])/W['n'][p]).values
                st=wilcoxon(a,b,alternative="two-sided",zero_method='wilcox'); dlt=b-a; rk=pd.Series(np.abs(dlt)).rank().values   # dlt>0: proposed lower (better)
                rb=(rk[dlt>0].sum()-rk[dlt<0].sum())/rk.sum()                                  # matched-pairs rank-biserial
                Pa=(W['E'][ref] if m=='E' else W['C'][ref]+W['Cemb'][ref]).values; Pb=(W['E'][p] if m=='E' else W['C'][p]+W['Cemb'][p]).values
                sav=1-(Pa.sum()/W['n'][ref].sum())/(Pb.sum()/W['n'][p].sum())
                bs=[]; 
                for _ in range(B):
                    i=block_idx(len(Pa)); bs.append(1-(Pa[i].sum()/W['n'][ref].values[i].sum())/(Pb[i].sum()/W['n'][p].values[i].sum()))
                r.update({f'saving_{m}_vs_this':sav,f'saving_{m}_CI':np.percentile(bs,[2.5,97.5]).tolist(),f'W_{m}':float(st.statistic),f'P_{m}':float(st.pvalue),f'rb_{m}':float(rb)})
            r['SLO_diff_pp']=100*(W['slo'][ref].sum()/W['n'][ref].sum()-W['slo'][p].sum()/W['n'][p].sum())
        rows.append(r)
    T=pd.DataFrame(rows)
    for m in ('E','C'):
        if f'P_{m}' not in T: continue
        msk=T[f'P_{m}'].notna(); T.loc[msk,f'P_{m}_holm']=multipletests(T.loc[msk,f'P_{m}'],method='holm')[1]
    E=W['E']/W['n']; fr=friedmanchisquare(*[E[p].values for p in pols])
    return T,dict(friedman_chi2=float(fr.statistic),df=len(pols)-1,P=float(fr.pvalue),n_units=len(hrs),unit=unit,n_policies=len(pols))
if __name__=='__main__':
    for scen in sys.argv[1:]:
        T,fr=policy_table(agg.load(scen)); json.dump(T.to_dict('records'),open(f'results/stats_{scen}.json','w'),indent=1,default=float)   # full float precision for small P values
        json.dump(fr,open(f'results/friedman_{scen}.json','w'),indent=1)
        pd.set_option('display.width',250); print(scen,fr); print(T[[c for c in ['policy','E_req_J','C_req_mg','SLO_att','Q_mean','saving_E_vs_this','saving_E_CI','P_E_holm','rb_E','SLO_diff_pp'] if c in T]].round(4).to_string())
