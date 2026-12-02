# Table 4: comparison with state-of-the-art methods on the same traces, energy model and SLOs (reproduced = modelled/simulated here;
# "reported" = value in the original paper's own setting, not comparable in absolute terms).
import json, pandas as pd, numpy as np
S5=lambda s: pd.DataFrame(json.load(open(f'results/stats_{s}.json'))).set_index('policy')
S6=lambda s: pd.DataFrame(json.load(open(f'results/stats_{s}.json'))).set_index('policy')
m5,m6=S5('main'),S6('main'); l4=S6('load4'); l2=S6('load2'); d40=S6('def40')
def f(v,ci,d=1): return f"{100*v:.{d}f} [{100*ci[0]:.{d}f}, {100*ci[1]:.{d}f}]"
def row(name,ref,knobs,T,p,reported,src='baseline (this study)'):
    r=T.loc[p]; return {'Method':name,'Ref.':ref,'Decision knobs':knobs,'Source of numbers':src,'Energy per request, J':f"{r.E_req_J:,.0f}",
        'SLO met, %':f"{100*r.SLO_att:.2f}",'Proposed energy saving, % [95% CI]':f(r.saving_E_vs_this,r.saving_E_CI) if 'saving_E_vs_this' in r and not pd.isna(r.saving_E_vs_this) else '—',
        'P (Holm)':f"{r.P_E_holm:.1e}" if 'P_E_holm' in r and not pd.isna(r.P_E_holm) else '—','Reported in original paper':reported}
rows=[row('Proposed (this study)','—','model size, precision, batch cap, tier, deferral',m6,'P_proposed','—','this study'),
 row('DynamoLLM-adapted','[18]','class-level configuration with load re-planning',m6,'R1_DynamoLLM','53% energy, 38% operational carbon (own cluster setting)','reproduced (adapted)'),
 row('A3C-R2N2-adapted','[24]','learned edge–cloud scheduling',m6,'R2_A3C_R2N2','14.4% energy vs. state of the art (own setting)','reproduced (adapted)'),
 row('DQN offloading (generic)','—','learned placement (8 arms)',m5,'B2_DQN','—'),
 row('LinUCB contextual bandit','—','learned placement (8 arms)',m5,'B2_LinUCB','—'),
 row('NSGA-II routing table','—','offline multi-objective table',m5,'B2_NSGA2_table','—'),
 row('Energy-greedy','—','per-request min energy, no SLO check',m5,'B1_energy_greedy','—'),
 row('Latency-greedy','—','per-request min latency',m5,'B0_latency_greedy','—')]
# CICS (deferral) compared on carbon at diurnal amplitude 0.40
r=d40.loc['R3_CICS']; rows.append({'Method':'CICS-adapted (deferral) + proposed','Ref.':'[59]','Decision knobs':'day-ahead carbon-aware capacity curve','Source of numbers':'reproduced (amplitude 0.40)',
 'Energy per request, J':f"{r.E_req_J:,.0f}",'SLO met, %':f"{100*r.SLO_att:.2f}",'Proposed energy saving, % [95% CI]':'carbon: '+f(r.saving_C_vs_this,r.saving_C_CI)+' (proposed without deferral vs CICS)','P (Holm)':f"{r.P_C_holm:.1e}",'Reported in original paper':'qualitative (no single figure in abstract)'})
rows.append({'Method':'SLO-aware GPU DVFS','Ref.':'[5]','Decision knobs':'GPU frequency per iteration','Source of numbers':'reported only','Energy per request, J':'—','SLO met, %':'—',
 'Proposed energy saving, % [95% CI]':'not comparable (hardware knob; complementary)','P (Holm)':'—','Reported in original paper':'>22.8% and up to 45.5% energy (potential)'})
T=pd.DataFrame(rows); T.to_csv('results/Table4.csv',index=False)
ex=pd.DataFrame([{'Load':L,'Method':p,'E_req_J':S.loc[p,'E_req_J'],'SLO':S.loc[p,'SLO_att'],'saving':S.loc[p].get('saving_E_vs_this',np.nan)} for L,S in (('x1',m6),('x2',l2),('x4',l4)) for p in S.index])
ex.to_csv('results/TableS2b_reproduced_by_load.csv',index=False); print(T.to_string()); print(ex.round(4).to_string())
