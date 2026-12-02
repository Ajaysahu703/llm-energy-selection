# S4 step 6: CPU micro-benchmark (MECHANISM CHECK ONLY, not LLM-scale evidence).
# Tiny GPT-style decoder (random weights; timing does not depend on training) with KV cache.
# Measured: CPU-seconds (time.process_time) per prefill token and per decode step vs batch, FP32 vs INT8 dynamic quantisation.
import torch, torch.nn as nn, time, json, numpy as np, platform
torch.manual_seed(0); torch.set_num_threads(1)
D,H,Lyr,V=512,8,6,8192                                   # ~25 M parameters
class Blk(nn.Module):
    def __init__(s): super().__init__(); s.ln1=nn.LayerNorm(D); s.qkv=nn.Linear(D,3*D); s.o=nn.Linear(D,D); s.ln2=nn.LayerNorm(D); s.f1=nn.Linear(D,4*D); s.f2=nn.Linear(4*D,D)
    def forward(s,x,kv):
        B,T,_=x.shape; q,k,v=s.qkv(s.ln1(x)).split(D,2)
        sh=lambda t:t.view(B,T,H,D//H).transpose(1,2); q,k,v=sh(q),sh(k),sh(v)
        if kv is not None: k=torch.cat([kv[0],k],2); v=torch.cat([kv[1],v],2)
        a=nn.functional.scaled_dot_product_attention(q,k,v,is_causal=kv is None)
        x=x+s.o(a.transpose(1,2).reshape(B,T,D)); return x+s.f2(torch.relu(s.f1(s.ln2(x)))),(k,v)
class GPT(nn.Module):
    def __init__(s): super().__init__(); s.e=nn.Embedding(V,D); s.b=nn.ModuleList(Blk() for _ in range(Lyr)); s.h=nn.Linear(D,V)
    def forward(s,idx,cache=None):
        x=s.e(idx); new=[]
        for i,b in enumerate(s.b): x,c=b(x,None if cache is None else cache[i]); new.append(c)
        return s.h(x[:,-1]),new
def run(m,B,n_in=128,n_out=32,reps=5):
    pre,dec=[],[]
    with torch.inference_mode():
        for r in range(reps+1):
            idx=torch.randint(0,V,(B,n_in)); t=time.process_time(); lo,c=m(idx); tp=time.process_time()-t
            nxt=lo.argmax(-1,keepdim=True); t=time.process_time()
            for _ in range(n_out): lo,c=m(nxt,c); nxt=lo.argmax(-1,keepdim=True)
            td=time.process_time()-t
            if r: pre.append(tp/(B*n_in)); dec.append(td/n_out)          # first rep = warm-up
    return dict(prefill_cpu_s_per_tok=float(np.median(pre)),decode_cpu_s_per_step=float(np.median(dec)),
                decode_cpu_s_per_tok=float(np.median(dec))/B,decode_iqr=[float(np.percentile(dec,25)),float(np.percentile(dec,75))])
m=GPT().eval(); mq=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8)
npar=sum(p.numel() for p in m.parameters())
res={'env':{'cpu':platform.processor() or platform.machine(),'torch':torch.__version__,'threads':1,'params':npar},'label':'measured CPU-seconds (no energy measured)','runs':[]}
for name,mod in [('fp32',m),('int8_dynamic',mq)]:
    for B in [1,4,8,16]:
        r=run(mod,B); r.update(precision=name,batch=B); res['runs'].append(r); print(name,B,{k:round(v,6) if isinstance(v,float) else v for k,v in r.items()},flush=True)
# token-budget effect: CPU time is linear in n_out (cap check)
with torch.inference_mode():
    tb=[]
    for cap in [16,32,64]:
        idx=torch.randint(0,V,(1,128)); t=time.process_time(); lo,c=m(idx); nxt=lo.argmax(-1,keepdim=True)
        for _ in range(cap): lo,c=m(nxt,c); nxt=lo.argmax(-1,keepdim=True)
        tb.append(dict(token_cap=cap,cpu_s=time.process_time()-t))
res['token_budget']=tb; print(tb)
json.dump(res,open('results/s4_cpu_microbench.json','w'),indent=1)
