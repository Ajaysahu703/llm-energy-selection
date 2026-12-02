# S5 tables: Table 2 (datasets/splits), Table 3 (main results + ablation), Supplementary tables (sweeps, seeds, predictor, overhead).
import sys, json, glob; sys.path.insert(0,'code')
import numpy as np, pandas as pd, agg
R='results/'; S=lambda s: pd.DataFrame(json.load(open(R+f'stats_{s}.json')))
from s5_06_figs import SHORT
# --- decision overhead (measured CPU time) and its modelled energy (D4 CPU power)
P_cpu=json.load(open('results/power_model_params.json'))['cpu_model_D4']['P_cpu_W']
ov=pd.DataFrame([json.load(open(f)) for f in glob.glob(R+'runs/main/*_overhead.json')])
us={c:1e6*ov[c].mean() for c in ov.columns if not c.endswith('fallback')}
T3=S('main').set_index('policy'); eP=T3.loc['P_proposed','E_req_J']
summ={'P_us_mean':us['P_proposed'],'P_us_sd':1e6*ov['P_proposed'].std(),'P_overhead_J_per_req':P_cpu*us['P_proposed']/1e6,
      'P_overhead_share_%':100*P_cpu*us['P_proposed']/1e6/eP,'P_cpu_W':P_cpu,'fallback_rate_P':float(ov['P_proposed_fallback'].mean()),'all_us':us,
      'label':'measured CPU time on 1 vCPU of the workspace; energy modelled with the D4-validated CPU power (LoA 0.44-2.29)'}
json.dump(summ,open(R+'overhead_summary.json','w'),indent=1)
# --- Table 2
prov=pd.read_csv('provenance/data_provenance_log.csv'); cnt=json.load(open('results/s4_trace_cleaning_counts.json'))
cs=json.load(open(R+'cross_setup.json')) if glob.glob(R+'cross_setup.json') else {}
T2=pd.DataFrame([
 ['D1 Azure LLM inference 2024 (conv + code)','release dataset-llm-2024','CC-BY-4.0',f"{cnt['d1_2024_conv']['kept']+cnt['d1_2024_code']['kept']:,}",'Main workload','Tune days 0–3 (12–15 May); test days 4–6 (16–18 May); ×1 load = 2% Bernoulli sample; ×0.5–×4 nested','Measured tokens'],
 ['D1 Azure LLM inference 2023 (conv + code)','commit 77ed9f0','CC-BY-4.0',f"{cnt['d1_2023_conv']['kept']+cnt['d1_2023_code']['kept']:,}",'Cross-year transfer',f"Test only (≈1 h, 16 Nov 2023), thinned to the ×1 rate (p = {cs.get('thin_2023',float('nan')):.2f})",'Measured tokens'],
 ['D2 BurstGPT','BurstGPT_1.csv (main)','CC-BY-4.0',f"{cnt['d2_burstgpt']['kept']:,} ({cnt['d2_burstgpt']['zero_tokens']:,} failed rows removed)",'Cross-trace transfer','Test days 47–60; cluster sized on days 0–46','Measured tokens'],
 ['D3 ML.ENERGY leaderboard','commit 2bdd007 (data 16 Feb 2026)','None stated (not redistributed)','101 dense H100 configurations, 9 models','Energy-model calibration','Leave-one-model-out','Reported'],
 ['D4 Energy-Languages','commit 1356528','None stated (not redistributed)','244 language × benchmark means (27 languages)','CPU-model validation','Leave-one-language-out','Reported'],
 ['D5 Our World in Data energy','master, 2025 values','CC-BY-4.0','India 670.1, USA 384.4, France 41.4 gCO₂e kWh⁻¹','Carbon intensity','Diurnal scenarios a = 0–0.40 (modelled)','Reported (yearly) / modelled (hourly)'],
 ['D6 EdgeSimPy','1.1.0 (commit d4611f4)','GPL-3.0','Server power models','Simulator','Not used in the main harness (see Methods)','—']],
 columns=['Source','Version','Licence','Records','Role','Split / use','Energy label'])
T2.to_csv(R+'Table2.csv',index=False)
# --- Table 3: main + ablation
def fmt(v,ci,d=0): return f"{v:,.{d}f} [{ci[0]:,.{d}f}, {ci[1]:,.{d}f}]"
rows=[]
order=['B0_always_cloud_L','B0_always_edge_S','B0_round_robin','B0_latency_greedy','B1_prompt_threshold','B1_energy_greedy','B1_carbon_greedy','B1_greedy_fixed_deferral','B2_NSGA2_table','B2_LinUCB','B2_DQN','P_proposed','P_proposed_deferral']
for p in order:
    if p not in T3.index: continue
    r=T3.loc[p]; row={'Policy':SHORT[p],'Energy per request, J':fmt(r.E_req_J,r.E_req_CI),'Carbon per request, mgCO₂e':fmt(r.C_req_mg,r.C_req_CI,1),
        'SCI, mgCO₂e per 1,000 tokens':f"{r.SCI_mg_per_1k_tok:,.0f}",'SLO met, %':f"{100*r.SLO_att:.2f}",'Quality proxy':f"{r.Q_mean:.3f}"}
    if p!='P_proposed' and not pd.isna(r.get('saving_E_vs_this')):
        row['Proposed saving, energy %']=fmt(100*r.saving_E_vs_this,[100*x for x in r.saving_E_CI],1); row['P (Holm)']=f"{r.P_E_holm:.2e}"; row['r_rb']=f"{r.rb_E:.2f}"
    rows.append(row)
A=S('ablation').set_index('policy'); full=A.loc['P_proposed']
from s5_06_figs import fig10
for p in A.index:
    if p=='P_proposed': continue
    r=A.loc[p]; rows.append({'Policy':'Ablation: '+p.replace('P_abl_','').replace('P_','').replace('_',' '),'Energy per request, J':fmt(r.E_req_J,r.E_req_CI),
        'Carbon per request, mgCO₂e':fmt(r.C_req_mg,r.C_req_CI,1),'SCI, mgCO₂e per 1,000 tokens':f"{r.SCI_mg_per_1k_tok:,.0f}",'SLO met, %':f"{100*r.SLO_att:.2f}",'Quality proxy':f"{r.Q_mean:.3f}",
        'Proposed saving, energy %':fmt(100*r.saving_E_vs_this,[100*x for x in r.saving_E_CI],1),'P (Holm)':f"{r.P_E_holm:.2e}",'r_rb':f"{r.rb_E:.2f}"})
pd.DataFrame(rows).to_csv(R+'Table3.csv',index=False)
# --- Supplementary: sweep summary
sw=[]
for sc in ['main','shift','load0.5','load2','load4','shift_load4','qmin0.75','qmin0.95','amp0','amp0.10','amp0.40','pareto','cross_year','cross_trace']:
    try: t=S(sc)
    except Exception: continue
    t['scenario']=sc; sw.append(t[['scenario','policy','n_req','E_req_J','C_req_mg','SCI_mg_per_1k_tok','SLO_att','Q_mean']+[c for c in ['saving_E_vs_this','P_E_holm'] if c in t]])
pd.concat(sw).to_csv(R+'TableS_sweeps.csv',index=False)
# --- Supplementary: per-seed variability (main)
d=agg.load('main'); g=d.groupby(['policy','seed']).agg(E=('E','sum'),n=('n','sum'),slo=('slo','sum')).reset_index(); g['E_req']=g.E/g.n; g['SLO']=g.slo/g.n
g.groupby('policy').agg(E_mean=('E_req','mean'),E_sd=('E_req','std'),SLO_mean=('SLO','mean'),SLO_sd=('SLO','std')).to_csv(R+'TableS_seed_variability.csv')
print(json.dumps({k:v for k,v in summ.items() if k!='all_us'},indent=1)); print(pd.DataFrame(rows).to_string())
