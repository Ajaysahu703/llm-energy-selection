import sys, json, glob; sys.path.insert(0,'code')
import pandas as pd, numpy as np
import importlib.util
spec=importlib.util.spec_from_file_location('st','s5_05_stats.py'); st=importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
def load(s): return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'results/runs/{s}/s*_d*.parquet'))])
for scen in sys.argv[1:]:
    ref='P_proposed'; df=load(scen)
    T,fr=st.policy_table(df,ref)
    json.dump(T.to_dict('records'),open(f'results/stats_{scen}.json','w'),indent=1,default=float); json.dump(fr,open(f'results/friedman_{scen}.json','w'),indent=1)
    pd.set_option('display.width',250); print(scen,fr)
    print(T[[c for c in ['policy','n_req','E_req_J','C_req_mg','Cop_req_mg','SLO_att','saving_E_vs_this','saving_E_CI','saving_C_vs_this','saving_C_CI','P_E_holm','P_C_holm','rb_E'] if c in T]].round(4).to_string())
