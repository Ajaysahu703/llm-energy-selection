# Supplementary: calibration of the output-length predictor (tune days 0-3 -> test days 4-6), per seed.
import sys; sys.path.insert(0,'code')
import numpy as np, pandas as pd, exp as X
rows=[]
for s in range(5):
    m=X.predictor(s)
    for day in (4,5,6):
        d=X.predict(X.stream(s,[day]),m)
        for k in ('conv','code'):
            q=d[d.kind==k]; rows.append(dict(seed=s,day=day,kind=k,n=len(q),coverage_q90=float((q.n_out<=q.q90).mean()),coverage_q50=float((q.n_out<=q.q50).mean()),
                MAE_q50=float((q.n_out-q.q50).abs().mean()),pinball_q50=float(np.mean(np.maximum(0.5*(q.n_out-q.q50),-0.5*(q.n_out-q.q50)))),
                pinball_naive=float(np.mean(np.maximum(0.5*(q.n_out-m['const']['q50']),-0.5*(q.n_out-m['const']['q50']))))))
r=pd.DataFrame(rows); r.to_csv('results/TableS_predictor.csv',index=False)
print(r.groupby('kind')[['coverage_q90','coverage_q50','MAE_q50','pinball_q50','pinball_naive']].agg(['mean','min','max']).round(3).T)
