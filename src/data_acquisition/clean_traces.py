# S4 step 2: clean traces -> parquet (t_s: seconds since trace start, n_in, n_out, day) + cleaning counts.
import pandas as pd, numpy as np, json, sys
R='data/raw'; out={}
def clean(df,name,t0=None):
    n0=len(df); df=df.dropna()                                   # missing values
    bad=(df.n_in<=0)|(df.n_out<=0)                               # failed / empty requests
    df=df[~bad]; df=df.sort_values('t_s').reset_index(drop=True)
    out[name]=dict(raw=n0,missing=int(n0-len(df)-bad.sum()),zero_tokens=int(bad.sum()),kept=len(df),
                   days=int(df.day.nunique()),n_in_median=float(df.n_in.median()),n_out_median=float(df.n_out.median()),
                   n_in_p99=float(df.n_in.quantile(.99)),n_out_p99=float(df.n_out.quantile(.99)))
    df.to_parquet(f'data/proc/{name}.parquet',index=False); print(name,out[name],flush=True)
def azure(path,name,chunk=4_000_000):
    parts=[]
    for c in pd.read_csv(path,chunksize=chunk,dtype={'ContextTokens':'int32','GeneratedTokens':'int32'}):
        ts=pd.to_datetime(c.TIMESTAMP,utc=True,format='mixed')
        parts.append(pd.DataFrame({'ts':ts,'n_in':c.ContextTokens.values,'n_out':c.GeneratedTokens.values}))
    df=pd.concat(parts); t0=df.ts.min()
    df['t_s']=(df.ts-t0).dt.total_seconds(); df['day']=(df.ts.dt.floor('D')-t0.floor('D')).dt.days.astype('int8')
    df['hour']=df.ts.dt.hour.astype('int8'); df=df.drop(columns='ts'); clean(df,name)
for k,p in [('d1_2023_conv','D1_azure/data/AzureLLMInferenceTrace_conv.csv'),('d1_2023_code','D1_azure/data/AzureLLMInferenceTrace_code.csv'),
            ('d1_2024_conv','D1_azure_2024/AzureLLMInferenceTrace_conv_1week.csv'),('d1_2024_code','D1_azure_2024/AzureLLMInferenceTrace_code_1week.csv')]:
    azure(f'{R}/{p}',k)
b=pd.read_csv(f'{R}/D2_burstgpt/BurstGPT_1.csv')                  # Timestamp = seconds from trace start
b=pd.DataFrame({'t_s':b.Timestamp.astype(float),'n_in':b['Request tokens'],'n_out':b['Response tokens'],
                'model':b.Model,'log_type':b['Log Type']})
b['day']=(b.t_s//86400).astype('int16'); b['hour']=((b.t_s%86400)//3600).astype('int8'); clean(b,'d2_burstgpt')
json.dump(out,open('results/s4_trace_cleaning_counts.json','w'),indent=1)
