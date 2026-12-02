# S4 step 0: SHA-256 manifest + Data Provenance Log (one row per dataset file used).
import hashlib, os, csv, glob
def sha(p):                                   # stream-hash so 1.1 GB files fit in RAM
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
R='data/raw'
files=[p for p in glob.glob(R+'/**/*',recursive=True) if os.path.isfile(p) and '/.git/' not in p]
with open('provenance/sha256_manifest.txt','w') as m:
    for p in sorted(files): m.write(f"{sha(p)}  {p}\n")
c=lambda f: open(f).read().split()[0]
ACC='2026-11-26'
spec=[ # (id, path or glob, source URL, version, licence, role)
 ('D1-2023-conv',R+'/D1_azure/data/AzureLLMInferenceTrace_conv.csv','https://github.com/Azure/AzurePublicDataset',c(R+'/D1_commit.txt'),'CC-BY-4.0','workload (production, 2023)'),
 ('D1-2023-code',R+'/D1_azure/data/AzureLLMInferenceTrace_code.csv','https://github.com/Azure/AzurePublicDataset',c(R+'/D1_commit.txt'),'CC-BY-4.0','workload (production, 2023)'),
 ('D1-2024-conv',R+'/D1_azure_2024/AzureLLMInferenceTrace_conv_1week.csv','https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024','release dataset-llm-2024','CC-BY-4.0','workload (production, 2024 week)'),
 ('D1-2024-code',R+'/D1_azure_2024/AzureLLMInferenceTrace_code_1week.csv','https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024','release dataset-llm-2024','CC-BY-4.0','workload (production, 2024 week)'),
 ('D2',R+'/D2_burstgpt/BurstGPT_1.csv','https://github.com/HPMLL/BurstGPT','main branch (raw file)','CC-BY-4.0','workload (bursty, cross-trace)'),
 ('D3',R+'/D3_mlenergy/public/data/models/*.json','https://github.com/ml-energy/leaderboard',c(R+'/D3_commit.txt'),'none stated - analyse in place, do not redistribute','reported energy per token (calibration)'),
 ('D4',R+'/D4_energylang/**/*.csv','https://github.com/greensoftwarelab/Energy-Languages',c(R+'/D4_commit.txt'),'none stated - analyse in place, do not redistribute','reported CPU energy (validation)'),
 ('D5',R+'/D5_owid/owid-energy-data.csv','https://github.com/owid/energy-data','master (raw file)','CC-BY-4.0','carbon intensity (yearly)'),
]
with open('provenance/data_provenance_log.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['id','path','n_files','bytes','sha256 (single file) / manifest ref','source_url','version_or_commit','licence','role','access_date'])
    for i,g,u,v,l,r in spec:
        fs=sorted(glob.glob(g,recursive=True)); b=sum(os.path.getsize(x) for x in fs)
        w.writerow([i,g,len(fs),b,sha(fs[0]) if len(fs)==1 else 'see sha256_manifest.txt',u,v,l,r,ACC])
    w.writerow(['D6','pip: edge_sim_py 1.1.0',1,'','n/a (package)','https://github.com/EdgeSimPy/EdgeSimPy','d4611f433d4402e8023afc962c079ea670d29529','GPL-3.0','simulator / server power models (linear, square, cubic)',ACC])
print(len(files),'files hashed')
