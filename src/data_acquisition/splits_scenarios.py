# S4 step 3: temporal / cross-year / cross-trace splits, load & burst scenarios, carbon scenarios (D5).
import pandas as pd, numpy as np, json
S={}
# --- splits (decision-time leakage guard: predictor + multipliers fitted on 'tune' only) ---
S['splits']={
 'temporal_2024':{'trace':'d1_2024_conv (+code)','tune_days':[0,1,2,3],'test_days':[4,5,6],
                  'note':'2024-05-12 (Sun) .. 05-18 (Sat), UTC; tune Sun-Wed, test Thu-Sat'},
 'cross_year':{'train':'d1_2024 tune days','test':'d1_2023 conv+code (~1 h, 2023-11-16)','note':'transfer across trace years (test precedes train in calendar time; labelled as transfer, not forecast)'},
 'cross_trace':{'train':'d1_2024 tune days','test':'d2_burstgpt days 47-60 (last 14 days)','retrain_variant':'d2 days 0-46 tune'},
}
# --- load scenarios: Bernoulli thinning (keeps burst shape) then rate scaling by time compression ---
S['load']={'base_thinning':'p chosen so that mean offered load at x1.0 = 60% of SLO-safe capacity (set in harness)',
           'multipliers':[0.5,1.0,2.0,4.0],'burst':'D2 native bursts + x4 compressed 10-min windows of D1 peak hour'}
# --- carbon scenarios: D5 2025 yearly means (reported by OWID) + labelled diurnal modulation ---
o=pd.read_csv('data/raw/D5_owid/owid-energy-data.csv',usecols=['country','year','carbon_intensity_elec'])
reg={}
for c,lab in [('India','high (IN)'),('United States','medium (US)'),('France','low (FR)')]:
    r=o[(o.country==c)&o.carbon_intensity_elec.notna()].sort_values('year').iloc[-1]
    reg[c]={'label':lab,'year':int(r.year),'I_mean_g_per_kWh':float(r.carbon_intensity_elec),'provenance':'reported (OWID energy-data, D5)'}
S['carbon']={'regions':reg,
 'diurnal':{'form':'I(t)=I_mean*(1+a*cos(2*pi*(h-h_peak)/24)) + AR(1) noise (rho=0.9, sd=0.03*I_mean)',
            'amplitudes_a':[0.0,0.10,0.25,0.40],'h_peak':19,'provenance':'modelled scenario (hourly data unreachable; see substitution_log)'},
 'placement':{'edge':'local grid','fog':'local grid','cloud':'local grid (S-same) or low-carbon region FR (S-shift)'},
 'forecast':'deferral uses a day-ahead forecast = scenario mean profile + independent noise (sd 5%), never the realised series'}
json.dump(S,open('results/s4_splits_scenarios.json','w'),indent=1)
print(json.dumps(reg,indent=0))
