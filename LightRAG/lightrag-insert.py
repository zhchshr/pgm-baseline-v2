import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["TIKTOKEN_CACHE_DIR"] = "LightRAG/tiktoken_cache"
import json, csv, time
from lightrag import LightRAG
from pathlib import Path
from itertools import islice
import torch
torch.cuda.empty_cache()
# /home/ubuntu/anaconda3/envs/DGRAG1/bin/python /home/ubuntu/DRAG0630/lightrag-insert.py
# vllm serve /home/ubuntu/Qwen3-8B  --host 0.0.0.0   --port 8000   --tensor-parallel-size 1  --gpu-memory-utilization 0.90  --reasoning-parser qwen3  --default-chat-template-kwargs '{"enable_thinking": false}'  --served-model-name Qwen3-8B

# sudo ss -lntpe 'sport = :17890'
# kill 1294487
#export http_proxy=http://127.0.0.1:17890
#export https_proxy=http://127.0.0.1:17890
#ssh -p 8233 -N -T -R 127.0.0.1:17890:127.0.0.1:7897 ubuntu@10.15.191.168

with open("PGM/baseline/HyperGraphRAG/data/knowledge.json", "r", encoding="utf-8") as f:
    data = json.load(f)

working_dir = 'PGM/baseline/LightRAG/KG-v3/KG-qwen3.8-flash' #qwen3.8-flash mimo-v2.5
LLM_API_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_API_MODEL_NAME="qwen3.8-flash"
LLM_API_KEY="sk-"

THINKING_CONFIGS = {
    # OpenRouter / OpenAI / Anthropic 系
    "anthropic/claude-haiku-5.5":      {"reasoning": {"enabled": False}},
    "openai/gpt-6-luna":               {"reasoning": {"effort": "none"}},
    "google/gemini-3.5-flash-lite":    {"reasoning": {"effort": "minimal"}},

    # 智谱 GLM：只能用 reasoning_effort 控制深度，无法关闭
    "ZHIPU/GLM-5.3-Flash":             {"reasoning_effort": "low"},

    # 阿里云 Qwen：关闭思考用 enable_thinking
    "qwen3.8-flash":                   {"enable_thinking": False},

    # "其他模型": {"xxx": False},
}

rag = LightRAG(
    working_dir=working_dir,
    llm_api_base_url=LLM_API_BASE_URL,
    llm_api_model_name=LLM_API_MODEL_NAME,
    llm_api_key=LLM_API_KEY,
    thinking_config=THINKING_CONFIGS
)

for item in data:
    start = time.time()
    rag.insert(item['chunk'], doc_metadata=item['index'])
    end = time.time()
    
    with open(working_dir+'/time_insert.csv', 'a+', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([item['index'], end-start])
    print(f"{item['index']} done")