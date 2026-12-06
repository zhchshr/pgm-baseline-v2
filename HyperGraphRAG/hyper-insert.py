import csv
import json
import time
from pathlib import Path

from rag_config import create_rag


DATA_PATH = Path("PGM/baseline/HyperGraphRAG/data/knowledge.json")
LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_MODEL = "qwen3.8-flash"
LLM_API_KEY = "sk-443d0b887ae94786bb12f410989d0273"
WORKING_DIR = Path("PGM/baseline/HyperGraphRAG/KG-v4/KG-qwen3.8-flash")
EMBEDDING_MODEL_PATH = "/home/ubuntu/Qwen3-Embedding-0.6B"
TIME_PATH = WORKING_DIR / "time_insert.csv"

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

BATCH_SIZE = 8


def main():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    WORKING_DIR.mkdir(parents=True, exist_ok=True)

    rag = create_rag(
        enable_cache=True,
        working_dir=WORKING_DIR,
        llm_model=LLM_MODEL,
        llm_base_url=LLM_BASE_URL,
        llm_api_key=LLM_API_KEY,
        embedding_model_path=EMBEDDING_MODEL_PATH,
        embedding_max_length=1200,
        embedding_batch_size=16,
        thinking_configs=THINKING_CONFIGS, #关思考，随模型变化需要调整
    )

    with TIME_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        for start_pos in range(0, len(data), BATCH_SIZE):
            batch_items = data[start_pos:start_pos + BATCH_SIZE]

            batch_documents = [
                item["chunk"].strip()
                for item in batch_items
                if isinstance(item.get("chunk"), str)
                and item["chunk"].strip()
            ]

            batch_indices = [
                item["index"]
                for item in batch_items
                if isinstance(item.get("chunk"), str)
                and item["chunk"].strip()
            ]

            if not batch_documents:
                continue

            start_time = time.perf_counter()

            rag.insert(batch_documents)

            elapsed = time.perf_counter() - start_time

            writer.writerow([
                json.dumps(batch_indices, ensure_ascii=False),
                elapsed,
            ])
            file.flush()

            print(
                f"{batch_indices} done, "
                f"batch_size={len(batch_documents)}, "
                f"time={elapsed:.2f}s"
            )


if __name__ == "__main__":
    main()