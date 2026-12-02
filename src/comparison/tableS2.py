# Supplementary Table S2: comparable methods (all from the verified reference log; reported numbers only where verified at the source).
import pandas as pd
L=pd.read_csv('S1_reference_verification_log.csv').set_index('Cand#')
rows=[ # cand, method/technique (from title/abstract), relation, reproduced?, reported result (verified 26 Nov 2026) and where
 (18,'Energy-management framework: per request-type instance pools, re-configured with load (parallelism, frequency, instances)','Closest cluster-level analogue; class-level not per-request','Yes — R1 (adapted: class-level option choice, capacity-aware; no DVFS/TP)','53% energy, 38% operational carbon, 61% cost vs. baseline while meeting latency SLOs (abstract)'),
 (24,'A3C actor-critic with residual recurrent network for edge–cloud task scheduling','Learning-based edge–cloud scheduler','Yes — R2 (adapted: single synchronous worker, 8 arms, GRU host state)','14.4% energy, 7.74% response time, 31.9% SLA, 4.64% cost vs. state of the art (abstract)'),
 (59,'Day-ahead carbon-aware virtual capacity curves that delay flexible workloads','Temporal carbon shifting of delay-tolerant load','Yes — R3 (adapted: VCC by LP on the carbon forecast, FIFO release)','Qualitative in abstract (no single figure extracted)'),
 (5,'Iteration-level GPU DVFS under latency SLOs for LLM serving','Hardware-frequency knob (out of this study\'s scope); complementary','No — DVFS not in knob space','Potential >22.8% and up to 45.5% energy savings (abstract)'),
 (17,'Prefill/decode phase splitting across machines','Phase-aware serving; source of the Azure 2023 trace','No — hardware-pool design','Not extracted'),
 (14,'Active-inference offloading and resource allocation for LLM inference in cloud–edge computing','LLM-specific edge–cloud offloading','No — needs mobile channel model and task data not in the traces','Reported superior to mainstream DRL (abstract; no single figure)'),
 (15,'Edge–cloud collaborative LLM inference (EC-LLM)','Edge–cloud collaboration for LLMs','No','Not extracted'),
 (16,'Cloud–edge collaborative LLM inference using historical context','Edge–cloud collaboration for LLMs','No','Not extracted'),
 (23,'Distributed DRL for application placement in edge and fog','Learning-based placement','No (A3C-R2N2 reproduced as the DRL representative)','Not extracted'),
 (25,'AI-based energy-efficient task scheduling for cloud–fog (HunterPlus)','Learning-based scheduling','No','Not extracted'),
 (26,'DRL for energy- and time-optimised scheduling of precedence-constrained tasks','Learning-based scheduling','No','Not extracted'),
 (35,'Heterogeneous multi-agent DRL for low-carbon task offloading','Carbon-aware offloading','No','Not extracted'),
 (36,'Carbon-aware resource allocation and offloading in energy-harvesting edge–cloud systems','Carbon-aware offloading','No','Not extracted'),
 (38,'Elastic scaling of cloud workloads to follow carbon intensity (CarbonScaler)','Carbon-aware elasticity for batch jobs','No — targets elastic batch jobs','Not extracted'),
 (60,'Game-theoretic DRL to cut carbon and energy cost of AI inference in geo-distributed data centres','Spatial carbon shifting for inference','No — needs geo-distributed prices and data-transfer costs','Reported to outperform DRL and other optimisers (abstract; no single figure)'),
 (10,'Carbon-aware prompt caching for LLM serving','Carbon-aware LLM serving','No — needs prompt text for cache hits','Not extracted'),
 (9,'Cost-efficient LLM serving on heterogeneous spot GPUs (ShuntServe)','Heterogeneous-GPU serving','No','Not extracted'),
 (3,'Measurement of 28 quantised LLMs on an edge device (energy, accuracy, latency)','Quantisation evidence (edge)','No — measurement study','Not extracted'),
 (4,'Profiling and improving LLM inference energy','Configuration-level energy improvement','No — measurement study','Not extracted'),
]
out=[]
for i,(c,meth,rel,rep,res) in enumerate(rows,1):
    r=L.loc[c]; out.append({'S.No.':i,'Reference (log #)':f"{r.Authors} ({r.Year}) {r.Venue}",'DOI':r.DOI,'Method / technique':meth,'Relation to this study':rel,'Reproduced here':rep,'Reported result (verified at source, 26 Nov 2026)':res,'Index & quartile':r['Index & quartile']})
pd.DataFrame(out).to_csv('results/TableS2_comparable_methods.csv',index=False); print(len(out),'rows')
