import os
os.environ["CUDA_VISIBLE_DEVICES"] = "5,6"
os.environ["TIKTOKEN_CACHE_DIR"] = "LightRAG/tiktoken_cache"

import json
import time
from pathlib import Path
from hypergraphrag import QueryParam
from hypergraphrag.prompt import PROMPTS
from hypergraphrag.hypergraphrag import always_get_an_event_loop

from rag_config import create_rag

DATA_PATH = Path("PGM/baseline/HyperGraphRAG/data/knowledge.json")
LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_MODEL = "qwen3.8-flash"
LLM_API_KEY = "sk-443d0b887ae94786bb12f410989d0273"
WORKING_DIR = Path("PGM/baseline/HyperGraphRAG/KG-v4/KG-qwen3.8-flash")
EMBEDDING_MODEL_PATH = "/home/ubuntu/Qwen3-Embedding-0.6B"
TIME_PATH = WORKING_DIR / "time_insert.csv"
QUERY_PATH = Path("PGM/baseline/HyperGraphRAG/data/prompt_test.json")
RESULT_PATH = WORKING_DIR / "answer.json"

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

START_OFFSET = 0
TEST_NUM = None

RESPONSE_TYPE = "Multiple Paragraphs"


def generate_answer_from_context(
    rag,
    query: str,
    context: str,
    response_type: str,
) -> str:
    """
    直接使用已经检索到的 context 调用最终回答 LLM，
    避免再次执行 HyperGraphRAG 检索。
    """

    system_prompt = PROMPTS["rag_response"].format(
        context_data=context,
        response_type=response_type,
    )

    loop = always_get_an_event_loop()

    response = loop.run_until_complete(
        rag.llm_model_func(
            query,
            system_prompt=system_prompt,
            stream=False,
        )
    )

    if not isinstance(response, str):
        response = str(response)

    return response.strip()


def load_results() -> dict:
    if not RESULT_PATH.exists():
        return {}

    try:
        with RESULT_PATH.open("r", encoding="utf-8") as f:
            result = json.load(f)

        return result if isinstance(result, dict) else {}

    except json.JSONDecodeError:
        print(f"Warning: {RESULT_PATH} cannot be parsed. Start from empty results.")
        return {}


def save_results(results: dict) -> None:
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 先写临时文件，避免程序中断导致结果文件损坏
    temp_path = RESULT_PATH.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2,
        )

    temp_path.replace(RESULT_PATH)


def main():
    with QUERY_PATH.open("r", encoding="utf-8") as f:
        query_data = json.load(f)

    if TEST_NUM is None:
        selected_data = query_data[START_OFFSET:]
    else:
        selected_data = query_data[
            START_OFFSET:START_OFFSET + TEST_NUM
        ]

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
    results = load_results()

    query_param = QueryParam(
        mode="hybrid",
        top_k=10,
        response_type=RESPONSE_TYPE,
        only_need_context=True
    )

    for item in selected_data:
        query_index = item["index"]
        query = item["system"]+f"\nPatient's Clinic Note: "+item["user"]
        query = query.strip()

        result_key = str(query_index)
        """
        # 支持断点续跑
        if (
            result_key in results
            and results[result_key].get("status") == "success"
        ):
            print(f"{query_index} already exists, skip")
            continue
        """
        try:
            # ==================================================
            # 1. 检索阶段
            # ==================================================

            retrieval_start = time.perf_counter()

            context = rag.query(
                query,
                query_param,
            )

            retrieval_time = (
                time.perf_counter() - retrieval_start
            )

            if not isinstance(context, str) or not context.strip():
                raise RuntimeError(
                    "HyperGraphRAG returned empty retrieval context"
                )
            
            #print(context)

            # ==================================================
            # 2. 问答生成阶段
            # ==================================================

            answer_start = time.perf_counter()

            answer = generate_answer_from_context(
                rag=rag,
                query=query,
                context=context,
                response_type=RESPONSE_TYPE,
            )

            answer_time = (
                time.perf_counter() - answer_start
            )

            total_time = retrieval_time + answer_time

            # ==================================================
            # 3. 保存答案和时间
            # ==================================================

            results[result_key] = {
                "query": query,
                "answer": answer,
                "retrieval_time": retrieval_time,
                "answer_time": answer_time,
                "total_time": total_time,
                "status": "success",
            }

            save_results(results)

            print(
                f"{query_index} done | "
                f"retrieval={retrieval_time:.3f}s | "
                f"answer={answer_time:.3f}s | "
                f"total={total_time:.3f}s"
            )

        except Exception as exc:
            results[result_key] = {
                "query": query,
                "answer": None,
                "retrieval_time": None,
                "answer_time": None,
                "total_time": None,
                "status": "failed",
                "error": repr(exc),
            }

            save_results(results)

            print(f"{query_index} failed: {exc}")


if __name__ == "__main__":
    main()