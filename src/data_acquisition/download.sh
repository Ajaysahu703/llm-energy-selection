#!/usr/bin/env bash
# Re-creates data/raw exactly as used in S4 (pinned commits). ML.ENERGY (D3) and Energy-Languages (D4) carry no licence: they are
# downloaded by this script and analysed in place, never redistributed.
set -e; mkdir -p data/raw && cd data/raw
git clone --filter=blob:none --no-checkout https://github.com/Azure/AzurePublicDataset.git D1_azure && (cd D1_azure && git checkout 77ed9f007086c68a9780a2091a1259523fef508d -- data/AzureLLMInferenceTrace_conv.csv data/AzureLLMInferenceTrace_code.csv LICENSE)
mkdir -p D1_azure_2024 && (cd D1_azure_2024 && for k in conv code; do curl -L -O https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_${k}_1week.csv; done)
mkdir -p D2_burstgpt && curl -L -o D2_burstgpt/BurstGPT_1.csv https://raw.githubusercontent.com/HPMLL/BurstGPT/main/data/BurstGPT_1.csv
git clone --filter=blob:none --no-checkout https://github.com/ml-energy/leaderboard.git D3_mlenergy && (cd D3_mlenergy && git sparse-checkout set --no-cone '/public/data/**' && git checkout 2bdd0070186956688e1f842dc28077980fe64013)
git clone https://github.com/greensoftwarelab/Energy-Languages.git D4_energylang && (cd D4_energylang && git checkout 1356528173d6bb07fb2512037c0ed8e2279ce440)
mkdir -p D5_owid && curl -L -o D5_owid/owid-energy-data.csv https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv
pip install git+https://github.com/EdgeSimPy/EdgeSimPy.git@d4611f433d4402e8023afc962c079ea670d29529
cd ../.. && sha256sum -c provenance/sha256_manifest.txt --quiet && echo "all hashes match"
