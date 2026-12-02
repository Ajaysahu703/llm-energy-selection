# Extract text-LLM configurations from ML.ENERGY leaderboard data (D3) into one table (analysed in place; not redistributed).
import json, glob, pandas as pd, sys
rows=[]
for f in sorted(glob.glob('data/raw/D3_mlenergy/public/data/models/*.json')):
    d=json.load(open(f))
    if d.get('task') not in ('lm-arena-chat','gpqa','sourcegraph-fim'): continue
    for c in d['configurations']:
        par=c.get('parallelization',{})
        rows.append(dict(model_id=d['model_id'],task=d['task'],arch=d.get('architecture'),total_b=d.get('total_params_billions'),
            active_b=d.get('activated_params_billions'),precision=d.get('weight_precision'),gpu=c.get('gpu_model'),num_gpus=c.get('num_gpus'),
            max_num_seqs=c.get('max_num_seqs'),avg_batch=c.get('avg_batch_size'),avg_out=c.get('avg_output_len'),
            power_w=c.get('avg_power_watts'),e_req_j=c.get('energy_per_request_joules'),e_tok_j=c.get('energy_per_token_joules'),
            itl_med_ms=c.get('median_itl_ms'),itl_p90_ms=c.get('p90_itl_ms'),itl_p95_ms=c.get('p95_itl_ms'),itl_p99_ms=c.get('p99_itl_ms'),
            thr_tok_s=c.get('output_throughput_tokens_per_sec'),tp=par.get('tensor_parallel'),ep=par.get('expert_parallel')))
df=pd.DataFrame(rows); df.to_csv('data/proc/d3_llm_configs.csv',index=False)
print(df.shape); print(df.groupby(['gpu','task']).size()); print(df[['precision']].value_counts())
print(df.describe().T[['min','50%','max']].round(3))
